#include "stratum/assets/virtual_texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace stratum::assets {

namespace {

constexpr std::array<uint8_t, 4> kStVtMagic{'S', 'T', 'V', 'T'};
constexpr uint32_t kStVtVersion = 1u;
constexpr size_t kStVtHeaderSize = 48u;
constexpr size_t kStVtTileEntrySize = 24u;

constexpr bool is_pow2_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu));
    }
}

uint32_t read_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t read_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8u));
    }
    return v;
}

uint32_t wrap_coord(int32_t c, uint32_t dim, VirtualTextureWrapMode wrap) noexcept {
    if (dim == 0u) return 0u;
    const int32_t d = static_cast<int32_t>(dim);
    if (wrap == VirtualTextureWrapMode::Repeat) {
        int32_t m = c % d;
        if (m < 0) m += d;
        return static_cast<uint32_t>(m);
    }
    return static_cast<uint32_t>(std::clamp(c, 0, d - 1));
}

TextureFormat vt_to_texture_format(VirtualTextureFormat fmt) noexcept {
    switch (fmt) {
        case VirtualTextureFormat::Rgba8Srgb:
        case VirtualTextureFormat::Rgba8Unorm:
            return TextureFormat::RGBA8;
        case VirtualTextureFormat::Bc1Srgb:
        case VirtualTextureFormat::Bc1Unorm:
            return TextureFormat::BC1;
        case VirtualTextureFormat::Bc3Srgb:
        case VirtualTextureFormat::Bc3Unorm:
            return TextureFormat::BC3;
        case VirtualTextureFormat::Bc5Unorm:
            return TextureFormat::BC5;
    }
    return TextureFormat::RGBA8;
}

uint8_t float_to_u8(float v) noexcept {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(std::lround(c * 255.0f));
}

float hash2_f(int32_t ix, int32_t iy, uint32_t seed) noexcept {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u +
                 static_cast<uint32_t>(iy) * 668265263u +
                 seed * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) / 16777215.0f;
}

float periodic_noise2(float u, float v, float period, uint32_t seed) noexcept {
    const float px = u * period;
    const float py = v * period;
    const float fx = std::floor(px);
    const float fy = std::floor(py);
    const int32_t p = std::max(1, static_cast<int32_t>(period));
    const int32_t ix0 = ((static_cast<int32_t>(fx) % p) + p) % p;
    const int32_t iy0 = ((static_cast<int32_t>(fy) % p) + p) % p;
    const int32_t ix1 = (ix0 + 1) % p;
    const int32_t iy1 = (iy0 + 1) % p;
    const float tx = px - fx;
    const float ty = py - fy;
    const float ux = tx * tx * (3.0f - 2.0f * tx);
    const float uy = ty * ty * (3.0f - 2.0f * ty);

    const float a = hash2_f(ix0, iy0, seed);
    const float b = hash2_f(ix1, iy0, seed);
    const float c = hash2_f(ix0, iy1, seed);
    const float d = hash2_f(ix1, iy1, seed);
    const float ab = a + (b - a) * ux;
    const float cd = c + (d - c) * ux;
    return ab + (cd - ab) * uy;
}

std::array<uint8_t, 4> eval_procedural_texel(ProceduralVtPattern pattern,
                                             float u,
                                             float v,
                                             uint32_t mip,
                                             uint32_t virtual_width,
                                             uint32_t seed) noexcept {
    const float detail_fade = std::clamp(1.0f - static_cast<float>(mip) * 0.14f, 0.15f, 1.0f);
    const float micro_fade = (mip <= 2u) ? (1.0f - static_cast<float>(mip) * 0.35f) : 0.0f;

    if (pattern == ProceduralVtPattern::PrecisionSeamGrid) {
        // Smooth, periodic analytic field + mip-sensitive high-frequency micro-grid
        constexpr float kTwoPi = 6.28318530718f;
        const float su = 0.5f + 0.5f * std::sin(u * kTwoPi * 2.0f);
        const float sv = 0.5f + 0.5f * std::cos(v * kTwoPi * 2.0f);
        float r = 0.22f + 0.58f * su;
        float g = 0.22f + 0.58f * sv;
        float b = 0.26f + 0.44f * (0.5f + 0.5f * std::sin((u + v) * kTwoPi * 3.0f));

        // High-frequency crisp checker/lines only present in finest mips (mip 0..2) so
        // mip streaming visibly sharpens surface detail while staying smooth across tile seams!
        if (micro_fade > 0.0f) {
            const float freq = static_cast<float>(std::max(virtual_width / 64u, 32u));
            const float gx = std::sin(u * kTwoPi * freq);
            const float gy = std::sin(v * kTwoPi * freq);
            const float micro = 0.14f * micro_fade * (gx * gy);
            r += micro;
            g += micro * 0.85f;
            b -= micro * 0.5f;
        }
        return {float_to_u8(r), float_to_u8(g), float_to_u8(b), 255u};
    }

    if (pattern == ProceduralVtPattern::TerrainBiomeDetail) {
        // Layered 8K geological rock, lichen/moss veins, stone flagstones & fine pebbles
        const float macro = periodic_noise2(u, v, 8.0f, seed + 11u);
        const float meso = periodic_noise2(u, v, 32.0f, seed + 29u);
        const float fine = periodic_noise2(u, v, 128.0f, seed + 53u);
        const float micro = (micro_fade > 0.0f) ? periodic_noise2(u, v, 512.0f, seed + 97u) : 0.5f;

        // Subtle curved stone path / strata rings
        const float strata = 0.5f + 0.5f * std::sin((u * 12.0f + macro * 2.5f) * 6.2831853f);
        const float moss_mask = std::clamp((macro * 0.65f + meso * 0.35f - 0.46f) * 3.8f, 0.0f, 1.0f);

        // Warm sandstone/basalt base
        float r = 0.36f + 0.18f * strata + 0.12f * (meso - 0.5f);
        float g = 0.33f + 0.15f * strata + 0.10f * (meso - 0.5f);
        float b = 0.28f + 0.10f * strata + 0.08f * (meso - 0.5f);

        // Blend verdant alpine moss patches
        r = r * (1.0f - moss_mask) + (0.19f + 0.08f * fine) * moss_mask;
        g = g * (1.0f - moss_mask) + (0.34f + 0.12f * fine) * moss_mask;
        b = b * (1.0f - moss_mask) + (0.16f + 0.06f * fine) * moss_mask;

        // Crisp high-frequency rock grain & pebbles at fine mips
        const float grain = ((fine - 0.5f) * 0.14f * detail_fade) +
                            ((micro - 0.5f) * 0.18f * micro_fade);
        r += grain;
        g += grain * 0.96f;
        b += grain * 0.90f;
        return {float_to_u8(r), float_to_u8(g), float_to_u8(b), 255u};
    }

    // Default: CitadelStoneRunes (8K Architectural Masonry + Bronze Medallions + Engraved Runes)
    constexpr float kTwoPi = 6.28318530718f;
    // Macro 16x16 coursed ashlar stone blocks with half-brick stagger on odd rows
    const float rows = 16.0f;
    const float cols = 16.0f;
    const float vy = v * rows;
    const int32_t row_i = ((static_cast<int32_t>(std::floor(vy)) % 16) + 16) % 16;
    const float stagger = (row_i & 1) ? 0.5f : 0.0f;
    const float vx = u * cols + stagger;
    const int32_t col_i = ((static_cast<int32_t>(std::floor(vx)) % 16) + 16) % 16;
    const float fx = vx - std::floor(vx);
    const float fy = vy - std::floor(vy);

    // Per-block tint variation
    const float block_h = hash2_f(col_i, row_i, seed + 7u);
    const float block_warm = hash2_f(col_i + 31, row_i + 17, seed + 19u);

    // Mortar grooves + crisp chiseled bevel
    const float edge_x = std::min(fx, 1.0f - fx);
    const float edge_y = std::min(fy, 1.0f - fy);
    const float edge = std::min(edge_x, edge_y);
    const float mortar = (edge < 0.032f) ? 1.0f : std::clamp((0.055f - edge) / 0.023f, 0.0f, 1.0f);
    const float bevel = std::clamp((edge - 0.032f) / 0.045f, 0.0f, 1.0f);

    // Multi-octave periodic stone grain (macro -> meso -> fine -> 8K micro)
    const float n_macro = periodic_noise2(u, v, 16.0f, seed + 101u);
    const float n_meso = periodic_noise2(u, v, 64.0f, seed + 211u);
    const float n_fine = periodic_noise2(u, v, 256.0f, seed + 307u);
    const float n_micro = (micro_fade > 0.0f) ? periodic_noise2(u, v, 1024.0f, seed + 409u) : 0.5f;

    // Warm limestone / weathered citadel ashlar stone
    float r = 0.44f + 0.14f * block_h + 0.06f * block_warm;
    float g = 0.42f + 0.12f * block_h + 0.04f * block_warm;
    float b = 0.38f + 0.10f * block_h;

    // Chisel grain & micro-pitting
    const float stone_var = (n_macro - 0.5f) * 0.10f +
                            (n_meso - 0.5f) * 0.12f * detail_fade +
                            (n_fine - 0.5f) * 0.13f * detail_fade +
                            (n_micro - 0.5f) * 0.16f * micro_fade;
    r += stone_var;
    g += stone_var * 0.96f;
    b += stone_var * 0.92f;

    // Darken mortar seams and highlight top-left bevel
    const float bevel_lit = (fx < 0.08f || fy < 0.08f) ? (1.0f - bevel) * 0.09f : -(1.0f - bevel) * 0.07f;
    r += bevel_lit * detail_fade;
    g += bevel_lit * detail_fade;
    b += bevel_lit * detail_fade;
    r = r * (1.0f - mortar * 0.72f) + 0.12f * mortar * 0.72f;
    g = g * (1.0f - mortar * 0.72f) + 0.11f * mortar * 0.72f;
    b = b * (1.0f - mortar * 0.72f) + 0.10f * mortar * 0.72f;

    // Ornate geometric bronze inlay & luminous cyan/gold Citadel runes in every 4x4 courtyard tile!
    const float cx = (fx - 0.5f) * 2.0f;
    const float cy = (fy - 0.5f) * 2.0f;
    const float rad = std::sqrt(cx * cx + cy * cy);
    const float ang = std::atan2(cy, cx);

    const bool medallion_block = ((col_i & 3) == 1 && (row_i & 3) == 1) ||
                                 ((col_i & 3) == 3 && (row_i & 3) == 3);
    if (medallion_block) {
        // Concentric bronze ring + 8-fold compass inlay
        const float outer_ring = std::abs(rad - 0.68f);
        const float inner_ring = std::abs(rad - 0.42f);
        const float star_wave = std::abs(rad - (0.55f + 0.09f * std::cos(ang * 8.0f)));
        if (outer_ring < 0.045f || inner_ring < 0.032f) {
            // Burnished gold-bronze inlay
            const float shine = 0.85f + 0.25f * n_fine;
            r = 0.76f * shine;
            g = 0.56f * shine;
            b = 0.22f * shine;
        } else if (star_wave < 0.026f * (0.65f + 0.35f * detail_fade)) {
            // Luminous engraved cyan-teal rune strokes (crisp high-res focal detail!)
            const float pulse = 0.88f + 0.12f * std::sin(ang * 16.0f);
            r = 0.16f * pulse;
            g = 0.78f * pulse;
            b = 0.92f * pulse;
        }
        // Fine engraved radial ticks visible sharply at mip 0/1
        if (micro_fade > 0.0f && rad > 0.45f && rad < 0.64f) {
            const float ticks = std::abs(std::sin(ang * 24.0f));
            if (ticks > 0.96f) {
                r = r * (1.0f - 0.65f * micro_fade) + 0.92f * 0.65f * micro_fade;
                g = g * (1.0f - 0.65f * micro_fade) + 0.78f * 0.65f * micro_fade;
                b = b * (1.0f - 0.65f * micro_fade) + 0.36f * 0.65f * micro_fade;
            }
        }
    } else if (((col_i + row_i) & 3) == 0) {
        // Subtle recessed geometric border frame on alternating flagstones
        const float frame_d = std::abs(std::max(std::abs(cx), std::abs(cy)) - 0.72f);
        if (frame_d < 0.035f) {
            r *= 0.76f;
            g *= 0.75f;
            b *= 0.73f;
        }
        // Fine carved diamond motif at center
        const float diamond = std::abs((std::abs(cx) + std::abs(cy)) - 0.34f);
        if (diamond < 0.022f && detail_fade > 0.3f) {
            r = r * 0.45f + 0.58f * 0.55f;
            g = g * 0.45f + 0.45f * 0.55f;
            b = b * 0.45f + 0.24f * 0.55f;
        }
    }

    // Subtle macro courtyard tile shading for spatial readability
    const float macro_wave = 0.96f + 0.04f * std::sin(u * kTwoPi * 2.0f) * std::cos(v * kTwoPi * 2.0f);
    return {
        float_to_u8(r * macro_wave),
        float_to_u8(g * macro_wave),
        float_to_u8(b * macro_wave),
        255u
    };
}

} // namespace

uint32_t vt_compute_mip_levels(uint32_t virtual_width, uint32_t virtual_height) noexcept {
    if (virtual_width == 0u || virtual_height == 0u) {
        return 0u;
    }
    uint32_t tx = std::max(1u, virtual_width / kVtTileSize);
    uint32_t ty = std::max(1u, virtual_height / kVtTileSize);
    uint32_t mips = 1u;
    while ((tx > 1u || ty > 1u) && mips < kVtMaxMipLevels) {
        tx = std::max(1u, tx >> 1u);
        ty = std::max(1u, ty >> 1u);
        ++mips;
    }
    return mips;
}

uint32_t vt_tiles_at_mip(uint32_t virtual_dim, uint32_t mip) noexcept {
    if (virtual_dim == 0u) return 0u;
    const uint32_t base_tiles = std::max(1u, virtual_dim / kVtTileSize);
    if (mip >= 31u) return 1u;
    return std::max(1u, base_tiles >> mip);
}

uint32_t vt_tile_byte_size(VirtualTextureFormat fmt) noexcept {
    return static_cast<uint32_t>(
        compute_mip_byte_size(kVtPhysicalTileSize, kVtPhysicalTileSize, vt_to_texture_format(fmt)));
}

bool vt_format_is_srgb(VirtualTextureFormat fmt) noexcept {
    return fmt == VirtualTextureFormat::Rgba8Srgb ||
           fmt == VirtualTextureFormat::Bc1Srgb ||
           fmt == VirtualTextureFormat::Bc3Srgb;
}

bool vt_format_is_bc(VirtualTextureFormat fmt) noexcept {
    return fmt != VirtualTextureFormat::Rgba8Srgb &&
           fmt != VirtualTextureFormat::Rgba8Unorm;
}

bool VirtualTextureAsset::is_valid() const noexcept {
    if (virtual_width < kVtTileSize || virtual_height < kVtTileSize ||
        virtual_width > kVtMaxVirtualDim || virtual_height > kVtMaxVirtualDim ||
        tile_size != kVtTileSize || gutter != kVtGutter || mip_levels == 0u) {
        return false;
    }
    if (!is_pow2_u32(virtual_width) || !is_pow2_u32(virtual_height) ||
        (virtual_width % kVtTileSize) != 0u || (virtual_height % kVtTileSize) != 0u) {
        return false;
    }
    if (tiles.empty() || payload.empty()) {
        return false;
    }
    for (const VtTileEntry& e : tiles) {
        if (e.mip >= mip_levels || e.data_size == 0u ||
            e.data_offset > payload.size() ||
            e.data_size > payload.size() - e.data_offset) {
            return false;
        }
    }
    return true;
}

const VtTileEntry* VirtualTextureAsset::find_tile(uint32_t mip,
                                                  uint32_t tile_x,
                                                  uint32_t tile_y) const noexcept {
    if (mip >= mip_levels) {
        return nullptr;
    }
    // Tiles are stored in strict (mip, tile_y, tile_x) order, so compute direct index O(1)!
    size_t idx = 0u;
    for (uint32_t m = 0u; m < mip; ++m) {
        idx += static_cast<size_t>(vt_tiles_at_mip(virtual_width, m)) *
               static_cast<size_t>(vt_tiles_at_mip(virtual_height, m));
    }
    const uint32_t tx_count = vt_tiles_at_mip(virtual_width, mip);
    const uint32_t ty_count = vt_tiles_at_mip(virtual_height, mip);
    if (tile_x >= tx_count || tile_y >= ty_count) {
        return nullptr;
    }
    idx += static_cast<size_t>(tile_y) * static_cast<size_t>(tx_count) + static_cast<size_t>(tile_x);
    if (idx < tiles.size()) {
        const VtTileEntry& e = tiles[idx];
        if (e.mip == mip && e.tile_x == tile_x && e.tile_y == tile_y) {
            return &e;
        }
    }
    // Fallback linear scan if non-canonical order
    for (const VtTileEntry& e : tiles) {
        if (e.mip == mip && e.tile_x == tile_x && e.tile_y == tile_y) {
            return &e;
        }
    }
    return nullptr;
}

Result<VirtualTextureAsset> cook_virtual_texture_from_rgba8(
    const TextureData& src,
    VirtualTextureFormat format,
    VirtualTextureWrapMode wrap_mode) {
    if (src.width == 0u || src.height == 0u ||
        src.rgba8.size() < static_cast<size_t>(src.width) * src.height * 4u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "cook_virtual_texture_from_rgba8 requires valid RGBA8 TextureData"));
    }
    if (src.width < kVtTileSize || src.height < kVtTileSize ||
        src.width > kVtMaxVirtualDim || src.height > kVtMaxVirtualDim ||
        !is_pow2_u32(src.width) || !is_pow2_u32(src.height) ||
        (src.width % kVtTileSize) != 0u || (src.height % kVtTileSize) != 0u) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("Virtual texture dimensions ({}x{}) must be powers of two in [{}..{}]",
                        src.width, src.height, kVtTileSize, kVtMaxVirtualDim)));
    }

    auto mips_res = generate_mipchain_rgba8(src, format == VirtualTextureFormat::Bc5Unorm);
    if (!mips_res) {
        return std::unexpected(mips_res.error());
    }
    const auto& mip_chain = *mips_res;

    VirtualTextureAsset out{};
    out.virtual_width = src.width;
    out.virtual_height = src.height;
    out.tile_size = kVtTileSize;
    out.gutter = kVtGutter;
    out.mip_levels = vt_compute_mip_levels(src.width, src.height);
    out.format = format;
    out.wrap_mode = wrap_mode;

    std::vector<uint8_t> tile_rgba8(kVtPhysicalTileRgba8Bytes);

    for (uint32_t m = 0u; m < out.mip_levels; ++m) {
        const TextureData& mip_img = mip_chain[std::min<size_t>(m, mip_chain.size() - 1u)];
        const uint32_t tx_count = vt_tiles_at_mip(out.virtual_width, m);
        const uint32_t ty_count = vt_tiles_at_mip(out.virtual_height, m);

        for (uint32_t ty = 0u; ty < ty_count; ++ty) {
            for (uint32_t tx = 0u; tx < tx_count; ++tx) {
                const int32_t base_x = static_cast<int32_t>(tx * kVtTileSize) - static_cast<int32_t>(kVtGutter);
                const int32_t base_y = static_cast<int32_t>(ty * kVtTileSize) - static_cast<int32_t>(kVtGutter);

                for (uint32_t py = 0u; py < kVtPhysicalTileSize; ++py) {
                    const uint32_t sy = wrap_coord(base_y + static_cast<int32_t>(py), mip_img.height, wrap_mode);
                    for (uint32_t px = 0u; px < kVtPhysicalTileSize; ++px) {
                        const uint32_t sx = wrap_coord(base_x + static_cast<int32_t>(px), mip_img.width, wrap_mode);
                        const size_t src_off = (static_cast<size_t>(sy) * mip_img.width + sx) * 4u;
                        const size_t dst_off = (static_cast<size_t>(py) * kVtPhysicalTileSize + px) * 4u;
                        std::memcpy(tile_rgba8.data() + dst_off, mip_img.rgba8.data() + src_off, 4u);
                    }
                }

                std::vector<uint8_t> encoded;
                const uint8_t* bytes_ptr = tile_rgba8.data();
                size_t bytes_len = tile_rgba8.size();

                if (format == VirtualTextureFormat::Bc1Srgb || format == VirtualTextureFormat::Bc1Unorm) {
                    encoded = encode_bc1_mip(tile_rgba8, kVtPhysicalTileSize, kVtPhysicalTileSize);
                    bytes_ptr = encoded.data();
                    bytes_len = encoded.size();
                } else if (format == VirtualTextureFormat::Bc3Srgb || format == VirtualTextureFormat::Bc3Unorm) {
                    encoded = encode_bc3_mip(tile_rgba8, kVtPhysicalTileSize, kVtPhysicalTileSize);
                    bytes_ptr = encoded.data();
                    bytes_len = encoded.size();
                } else if (format == VirtualTextureFormat::Bc5Unorm) {
                    encoded = encode_bc5_mip(tile_rgba8, kVtPhysicalTileSize, kVtPhysicalTileSize);
                    bytes_ptr = encoded.data();
                    bytes_len = encoded.size();
                }

                VtTileEntry entry{};
                entry.mip = m;
                entry.tile_x = tx;
                entry.tile_y = ty;
                entry.data_offset = out.payload.size();
                entry.data_size = static_cast<uint32_t>(bytes_len);
                out.tiles.push_back(entry);
                out.payload.insert(out.payload.end(), bytes_ptr, bytes_ptr + bytes_len);
            }
        }
    }

    out.payload_checksum = core::hash_bytes(out.payload.data(), out.payload.size());
    return out;
}

Result<std::vector<uint8_t>> decode_vt_tile_rgba8(
    const VirtualTextureAsset& asset,
    uint32_t mip,
    uint32_t tile_x,
    uint32_t tile_y) {
    const VtTileEntry* entry = asset.find_tile(mip, tile_x, tile_y);
    if (!entry) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            std::format("Virtual texture tile (mip={}, x={}, y={}) not found", mip, tile_x, tile_y)));
    }
    const std::span<const uint8_t> slice(asset.payload.data() + entry->data_offset, entry->data_size);
    if (!vt_format_is_bc(asset.format)) {
        if (slice.size() != kVtPhysicalTileRgba8Bytes) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Unexpected RGBA8 virtual tile byte size"));
        }
        return std::vector<uint8_t>(slice.begin(), slice.end());
    }
    return decode_bc_mip(slice, kVtPhysicalTileSize, kVtPhysicalTileSize,
                         vt_to_texture_format(asset.format),
                         asset.format == VirtualTextureFormat::Bc5Unorm);
}

Result<std::vector<uint8_t>> encode_stvt_bytes(const VirtualTextureAsset& asset) {
    if (!asset.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot encode invalid VirtualTextureAsset"));
    }
    const uint64_t checksum = core::hash_bytes(asset.payload.data(), asset.payload.size());

    std::vector<uint8_t> out;
    out.reserve(kStVtHeaderSize + asset.tiles.size() * kStVtTileEntrySize + asset.payload.size());

    out.insert(out.end(), kStVtMagic.begin(), kStVtMagic.end()); // 0..3
    append_u32(out, kStVtVersion);                               // 4..7
    append_u32(out, asset.virtual_width);                        // 8..11
    append_u32(out, asset.virtual_height);                       // 12..15
    append_u32(out, asset.tile_size);                            // 16..19
    append_u32(out, asset.gutter);                               // 20..23
    append_u32(out, asset.mip_levels);                           // 24..27
    const uint32_t fmt_wrap = static_cast<uint32_t>(asset.format) |
                              (static_cast<uint32_t>(asset.wrap_mode) << 8u);
    append_u32(out, fmt_wrap);                                   // 28..31
    append_u32(out, static_cast<uint32_t>(asset.tiles.size()));  // 32..35
    append_u32(out, 0u);                                         // 36..39 reserved
    append_u64(out, checksum);                                   // 40..47

    for (const VtTileEntry& e : asset.tiles) {
        append_u32(out, e.mip);
        append_u32(out, e.tile_x);
        append_u32(out, e.tile_y);
        append_u32(out, e.data_size);
        append_u64(out, e.data_offset);
    }

    out.insert(out.end(), asset.payload.begin(), asset.payload.end());
    return out;
}

Result<VirtualTextureAsset> decode_stvt_bytes(std::span<const uint8_t> bytes) {
    if (bytes.size() < kStVtHeaderSize) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated .stvt header"));
    }
    if (std::memcmp(bytes.data(), kStVtMagic.data(), kStVtMagic.size()) != 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stvt magic"));
    }
    const uint32_t version = read_u32(bytes.data() + 4u);
    if (version != kStVtVersion) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          std::format("Unsupported .stvt version {}", version)));
    }

    VirtualTextureAsset out{};
    out.virtual_width = read_u32(bytes.data() + 8u);
    out.virtual_height = read_u32(bytes.data() + 12u);
    out.tile_size = read_u32(bytes.data() + 16u);
    out.gutter = read_u32(bytes.data() + 20u);
    out.mip_levels = read_u32(bytes.data() + 24u);
    const uint32_t fmt_wrap = read_u32(bytes.data() + 28u);
    const uint32_t fmt_u = fmt_wrap & 0xFFu;
    const uint32_t wrap_u = (fmt_wrap >> 8u) & 0xFFu;
    if (fmt_u > static_cast<uint32_t>(VirtualTextureFormat::Bc5Unorm) ||
        wrap_u > static_cast<uint32_t>(VirtualTextureWrapMode::Clamp)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stvt format or wrap mode"));
    }
    out.format = static_cast<VirtualTextureFormat>(fmt_u);
    out.wrap_mode = static_cast<VirtualTextureWrapMode>(wrap_u);

    const uint32_t tile_count = read_u32(bytes.data() + 32u);
    out.payload_checksum = read_u64(bytes.data() + 40u);

    const size_t dir_bytes = static_cast<size_t>(tile_count) * kStVtTileEntrySize;
    if (tile_count == 0u || dir_bytes > bytes.size() - kStVtHeaderSize) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated .stvt tile directory"));
    }

    out.tiles.resize(tile_count);
    size_t cursor = kStVtHeaderSize;
    for (uint32_t i = 0u; i < tile_count; ++i) {
        VtTileEntry& e = out.tiles[i];
        e.mip = read_u32(bytes.data() + cursor);
        e.tile_x = read_u32(bytes.data() + cursor + 4u);
        e.tile_y = read_u32(bytes.data() + cursor + 8u);
        e.data_size = read_u32(bytes.data() + cursor + 12u);
        e.data_offset = read_u64(bytes.data() + cursor + 16u);
        cursor += kStVtTileEntrySize;
    }

    const size_t payload_size = bytes.size() - cursor;
    out.payload.assign(bytes.begin() + static_cast<ptrdiff_t>(cursor), bytes.end());

    const uint64_t actual_checksum = core::hash_bytes(out.payload.data(), payload_size);
    if (actual_checksum != out.payload_checksum) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Corrupt .stvt payload checksum mismatch"));
    }
    if (!out.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid .stvt metadata or tile bounds"));
    }
    return out;
}

Status save_stvt(const std::filesystem::path& path, const VirtualTextureAsset& asset) {
    auto bytes = encode_stvt_bytes(asset);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open .stvt for writing: " + path.string()));
    }
    ofs.write(reinterpret_cast<const char*>(bytes->data()),
              static_cast<std::streamsize>(bytes->size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to write .stvt file: " + path.string()));
    }
    return {};
}

Result<VirtualTextureAsset> load_stvt(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open .stvt file: " + path.string()));
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Empty .stvt file: " + path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to read .stvt file: " + path.string()));
    }
    return decode_stvt_bytes(buf);
}

void ProceduralVirtualTextureSource::generate_tile_rgba8(uint32_t mip,
                                                         uint32_t tile_x,
                                                         uint32_t tile_y,
                                                         std::vector<uint8_t>& out_rgba8) const {
    out_rgba8.resize(kVtPhysicalTileRgba8Bytes);
    const uint32_t tx_count = vt_tiles_at_mip(virtual_width, mip);
    const uint32_t ty_count = vt_tiles_at_mip(virtual_height, mip);
    const uint32_t mip_w = tx_count * kVtTileSize;
    const uint32_t mip_h = ty_count * kVtTileSize;
    const float inv_w = 1.0f / static_cast<float>(std::max(1u, mip_w));
    const float inv_h = 1.0f / static_cast<float>(std::max(1u, mip_h));

    const int32_t base_x = static_cast<int32_t>(tile_x * kVtTileSize) - static_cast<int32_t>(kVtGutter);
    const int32_t base_y = static_cast<int32_t>(tile_y * kVtTileSize) - static_cast<int32_t>(kVtGutter);

    for (uint32_t py = 0u; py < kVtPhysicalTileSize; ++py) {
        const uint32_t gy = wrap_coord(base_y + static_cast<int32_t>(py), mip_h, wrap_mode);
        const float v = (static_cast<float>(gy) + 0.5f) * inv_h;
        for (uint32_t px = 0u; px < kVtPhysicalTileSize; ++px) {
            const uint32_t gx = wrap_coord(base_x + static_cast<int32_t>(px), mip_w, wrap_mode);
            const float u = (static_cast<float>(gx) + 0.5f) * inv_w;
            const auto rgba = eval_procedural_texel(pattern, u, v, mip, virtual_width, seed);
            const size_t off = (static_cast<size_t>(py) * kVtPhysicalTileSize + px) * 4u;
            std::memcpy(out_rgba8.data() + off, rgba.data(), 4u);
        }
    }
}

// --- VirtualTexturePageCache ---

Status VirtualTexturePageCache::init(uint32_t atlas_tiles_x,
                                     uint32_t atlas_tiles_y,
                                     uint32_t bytes_per_physical_tile) {
    if (atlas_tiles_x == 0u || atlas_tiles_y == 0u ||
        atlas_tiles_x > 255u || atlas_tiles_y > 255u ||
        bytes_per_physical_tile == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid VirtualTexturePageCache atlas grid dimensions"));
    }
    reset();
    atlas_tiles_x_ = atlas_tiles_x;
    atlas_tiles_y_ = atlas_tiles_y;
    max_physical_tiles_ = atlas_tiles_x * atlas_tiles_y;
    bytes_per_tile_ = bytes_per_physical_tile;

    slots_.resize(max_physical_tiles_);
    for (uint32_t y = 0u; y < atlas_tiles_y_; ++y) {
        for (uint32_t x = 0u; x < atlas_tiles_x_; ++x) {
            PhysicalSlot& s = slots_[y * atlas_tiles_x_ + x];
            s.phys_x = static_cast<uint16_t>(x);
            s.phys_y = static_cast<uint16_t>(y);
        }
    }
    return {};
}

Status VirtualTexturePageCache::init_for_budget(uint64_t max_vram_bytes,
                                                uint32_t bytes_per_physical_tile) {
    if (bytes_per_physical_tile == 0u || max_vram_bytes < bytes_per_physical_tile) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "VirtualTexturePageCache budget too small for even 1 physical tile"));
    }
    const uint64_t max_tiles = max_vram_bytes / bytes_per_physical_tile;
    uint32_t side = static_cast<uint32_t>(std::floor(std::sqrt(static_cast<double>(max_tiles))));
    side = std::clamp(side, 1u, 255u);
    uint32_t tx = side;
    uint32_t ty = side;
    while (static_cast<uint64_t>(tx + 1u) * static_cast<uint64_t>(ty) <= max_tiles && tx < 255u) {
        ++tx;
    }
    return init(tx, ty, bytes_per_physical_tile);
}

void VirtualTexturePageCache::reset() noexcept {
    atlas_tiles_x_ = 0u;
    atlas_tiles_y_ = 0u;
    max_physical_tiles_ = 0u;
    slots_.clear();
    resident_map_.clear();
    textures_.clear();
    resident_count_ = 0u;
    pinned_count_ = 0u;
    uploaded_last_frame_ = 0u;
    evicted_last_frame_ = 0u;
    total_uploads_ = 0u;
    total_evictions_ = 0u;
    total_hits_ = 0u;
    total_misses_ = 0u;
}

bool VirtualTexturePageCache::is_valid_tile_for_slot(const VtTileId& id) const noexcept {
    auto it = textures_.find(id.vt_slot);
    if (it == textures_.end()) {
        return false;
    }
    const VtRegisteredTexture& reg = it->second;
    if (id.mip >= reg.mip_levels) {
        return false;
    }
    const uint32_t tx_max = vt_tiles_at_mip(reg.virtual_width, id.mip);
    const uint32_t ty_max = vt_tiles_at_mip(reg.virtual_height, id.mip);
    return id.tile_x < tx_max && id.tile_y < ty_max;
}

uint32_t VirtualTexturePageCache::find_victim_slot(uint64_t current_frame,
                                                   uint32_t incoming_weight) const noexcept {
    // 1. Prefer any unoccupied slot
    for (uint32_t i = 0u; i < max_physical_tiles_; ++i) {
        if (!slots_[i].occupied) {
            return i;
        }
    }
    // 2. Evict oldest unpinned stale slot (not visible on `current_frame`)
    uint32_t best = UINT32_MAX;
    uint64_t best_frame = std::numeric_limits<uint64_t>::max();
    uint32_t best_weight = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = 0u; i < max_physical_tiles_; ++i) {
        const PhysicalSlot& s = slots_[i];
        if (s.pinned || s.last_used_frame == current_frame) {
            continue;
        }
        if (s.last_used_frame < best_frame ||
            (s.last_used_frame == best_frame && s.last_weight < best_weight)) {
            best_frame = s.last_used_frame;
            best_weight = s.last_weight;
            best = i;
        }
    }
    if (best != UINT32_MAX) {
        return best;
    }
    // 3. Anti-thrashing hysteresis: only preempt an active current-frame slot if the incoming tile
    //    has strictly > 2x screen coverage weight (prevents oscillation while letting foreground tiles win!)
    uint32_t lowest_w = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = 0u; i < max_physical_tiles_; ++i) {
        const PhysicalSlot& s = slots_[i];
        if (s.pinned) {
            continue;
        }
        if (static_cast<uint64_t>(s.last_weight) * 2ULL < static_cast<uint64_t>(incoming_weight) &&
            s.last_weight < lowest_w) {
            lowest_w = s.last_weight;
            best = i;
        }
    }
    return best;
}

Result<VtTileUpload> VirtualTexturePageCache::register_virtual_texture(uint32_t vt_slot,
                                                                       uint32_t virtual_width,
                                                                       uint32_t virtual_height) {
    if (max_physical_tiles_ == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "VirtualTexturePageCache not initialized"));
    }
    if (vt_slot == 0u || vt_slot > kVtMaxSlots) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "vt_slot must be in [1..kVtMaxSlots]"));
    }
    if (virtual_width < kVtTileSize || virtual_height < kVtTileSize ||
        virtual_width > kVtMaxVirtualDim || virtual_height > kVtMaxVirtualDim ||
        !is_pow2_u32(virtual_width) || !is_pow2_u32(virtual_height) ||
        (virtual_width % kVtTileSize) != 0u || (virtual_height % kVtTileSize) != 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Virtual texture dimensions must be powers of two in [128..16384]"));
    }

    const uint32_t mips = vt_compute_mip_levels(virtual_width, virtual_height);
    VtRegisteredTexture reg{};
    reg.vt_slot = vt_slot;
    reg.virtual_width = virtual_width;
    reg.virtual_height = virtual_height;
    reg.mip_levels = mips;
    reg.tiles_x_mip0 = vt_tiles_at_mip(virtual_width, 0u);
    reg.tiles_y_mip0 = vt_tiles_at_mip(virtual_height, 0u);
    textures_[vt_slot] = reg;

    const VtTileId coarsest{vt_slot, 0u, 0u, static_cast<uint8_t>(mips - 1u)};
    if (auto it = resident_map_.find(coarsest); it != resident_map_.end()) {
        PhysicalSlot& s = slots_[it->second];
        if (!s.pinned) {
            s.pinned = true;
            ++pinned_count_;
        }
        return VtTileUpload{coarsest, s.phys_x, s.phys_y, false, {}};
    }

    const uint32_t slot_idx = find_victim_slot(UINT64_MAX, UINT32_MAX);
    if (slot_idx == UINT32_MAX) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory,
                                          "No unpinned physical tile slot available to pin coarsest VT mip"));
    }

    PhysicalSlot& s = slots_[slot_idx];
    VtTileUpload upload{};
    upload.tile = coarsest;
    upload.phys_x = s.phys_x;
    upload.phys_y = s.phys_y;

    if (s.occupied) {
        upload.evicted_previous = true;
        upload.evicted_tile = s.tile;
        resident_map_.erase(s.tile);
        ++total_evictions_;
    } else {
        ++resident_count_;
    }

    s.occupied = true;
    s.pinned = true;
    s.tile = coarsest;
    s.last_used_frame = 0u;
    resident_map_[coarsest] = slot_idx;
    ++pinned_count_;
    ++total_uploads_;
    return upload;
}

const VtRegisteredTexture* VirtualTexturePageCache::get_texture(uint32_t vt_slot) const noexcept {
    auto it = textures_.find(vt_slot);
    return (it != textures_.end()) ? &it->second : nullptr;
}

bool VirtualTexturePageCache::is_tile_resident(const VtTileId& id,
                                               uint16_t* out_phys_x,
                                               uint16_t* out_phys_y) const noexcept {
    auto it = resident_map_.find(id);
    if (it == resident_map_.end()) {
        return false;
    }
    const PhysicalSlot& s = slots_[it->second];
    if (out_phys_x) *out_phys_x = s.phys_x;
    if (out_phys_y) *out_phys_y = s.phys_y;
    return true;
}

std::vector<VtTileUpload> VirtualTexturePageCache::process_requests(
    std::span<const VtTileRequest> requests,
    uint64_t frame_index,
    uint32_t max_uploads_per_frame) {
    uploaded_last_frame_ = 0u;
    evicted_last_frame_ = 0u;

    std::vector<VtTileUpload> uploads;
    if (max_physical_tiles_ == 0u || requests.empty()) {
        return uploads;
    }

    // Pass 1: Touch all already-resident requested tiles first so they cannot be evicted this frame!
    std::vector<VtTileRequest> misses;
    misses.reserve(requests.size());
    for (const VtTileRequest& req : requests) {
        if (!is_valid_tile_for_slot(req.tile)) {
            continue;
        }
        auto it = resident_map_.find(req.tile);
        if (it != resident_map_.end()) {
            slots_[it->second].last_used_frame = frame_index;
            slots_[it->second].last_weight = std::max(req.weight, 1u);
            ++total_hits_;
        } else {
            misses.push_back(req);
            ++total_misses_;
        }
    }

    // Pass 2: Allocate/evict LRU slots for up to `max_uploads_per_frame` missing tiles
    uploads.reserve(std::min<size_t>(misses.size(), max_uploads_per_frame));
    for (const VtTileRequest& miss : misses) {
        if (uploads.size() >= max_uploads_per_frame) {
            break;
        }
        if (resident_map_.contains(miss.tile)) {
            continue;
        }
        const uint32_t victim = find_victim_slot(frame_index, std::max(miss.weight, 1u));
        if (victim == UINT32_MAX) {
            break;
        }

        PhysicalSlot& s = slots_[victim];
        VtTileUpload up{};
        up.tile = miss.tile;
        up.phys_x = s.phys_x;
        up.phys_y = s.phys_y;

        if (s.occupied) {
            up.evicted_previous = true;
            up.evicted_tile = s.tile;
            resident_map_.erase(s.tile);
            ++evicted_last_frame_;
            ++total_evictions_;
        } else {
            ++resident_count_;
        }

        s.occupied = true;
        s.pinned = false;
        s.tile = miss.tile;
        s.last_used_frame = frame_index;
        s.last_weight = std::max(miss.weight, 1u);
        resident_map_[miss.tile] = victim;

        ++uploaded_last_frame_;
        ++total_uploads_;
        uploads.push_back(up);
    }

    return uploads;
}

Result<std::vector<VtPageTableMip>> VirtualTexturePageCache::build_page_table_mips(uint32_t vt_slot) const {
    const VtRegisteredTexture* reg = get_texture(vt_slot);
    if (!reg) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          std::format("Virtual texture slot {} not registered", vt_slot)));
    }

    std::vector<VtPageTableMip> mips(reg->mip_levels);
    for (uint32_t m = 0u; m < reg->mip_levels; ++m) {
        mips[m].mip = m;
        mips[m].width = vt_tiles_at_mip(reg->virtual_width, m);
        mips[m].height = vt_tiles_at_mip(reg->virtual_height, m);
        mips[m].entries.resize(static_cast<size_t>(mips[m].width) * mips[m].height);
    }

    // Fill coarsest mip first (guaranteed pinned!)
    const uint32_t coarsest = reg->mip_levels - 1u;
    {
        uint16_t px = 0u;
        uint16_t py = 0u;
        const VtTileId cid{vt_slot, 0u, 0u, static_cast<uint8_t>(coarsest)};
        if (!is_tile_resident(cid, &px, &py)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Coarsest pinned tile missing from page cache"));
        }
        const VtPageTableEntry fallback = VtPageTableEntry::pack(px, py, coarsest);
        std::fill(mips[coarsest].entries.begin(), mips[coarsest].entries.end(), fallback);
    }

    // Cascade downward from coarsest-1 to mip 0 so EVERY unstreamed tile inherits
    // its finest resident ancestor mip in O(1)!
    for (int32_t m = static_cast<int32_t>(coarsest) - 1; m >= 0; --m) {
        const uint32_t um = static_cast<uint32_t>(m);
        const VtPageTableMip& parent = mips[um + 1u];
        VtPageTableMip& cur = mips[um];

        for (uint32_t y = 0u; y < cur.height; ++y) {
            const uint32_t py_parent = std::min(y >> 1u, parent.height - 1u);
            for (uint32_t x = 0u; x < cur.width; ++x) {
                const uint32_t px_parent = std::min(x >> 1u, parent.width - 1u);
                uint16_t phys_x = 0u;
                uint16_t phys_y = 0u;
                const VtTileId tid{vt_slot, static_cast<uint16_t>(x), static_cast<uint16_t>(y),
                                   static_cast<uint8_t>(um)};
                if (is_tile_resident(tid, &phys_x, &phys_y)) {
                    cur.entries[static_cast<size_t>(y) * cur.width + x] =
                        VtPageTableEntry::pack(phys_x, phys_y, um);
                } else {
                    cur.entries[static_cast<size_t>(y) * cur.width + x] =
                        parent.entries[static_cast<size_t>(py_parent) * parent.width + px_parent];
                }
            }
        }
    }

    return mips;
}

VtCacheStats VirtualTexturePageCache::stats() const noexcept {
    VtCacheStats st{};
    st.max_physical_tiles = max_physical_tiles_;
    st.atlas_tiles_x = atlas_tiles_x_;
    st.atlas_tiles_y = atlas_tiles_y_;
    st.resident_tiles = resident_count_;
    st.pinned_tiles = pinned_count_;
    st.uploaded_last_frame = uploaded_last_frame_;
    st.evicted_last_frame = evicted_last_frame_;
    st.total_uploads = total_uploads_;
    st.total_evictions = total_evictions_;
    st.total_cache_hits = total_hits_;
    st.total_cache_misses = total_misses_;
    st.physical_vram_bytes = static_cast<uint64_t>(max_physical_tiles_) * bytes_per_tile_;
    for (const auto& [slot, reg] : textures_) {
        (void)slot;
        st.virtual_footprint_bytes += static_cast<uint64_t>(reg.virtual_width) *
                                      static_cast<uint64_t>(reg.virtual_height) * 4ULL;
    }
    return st;
}

std::vector<VtTileRequest> decode_and_prioritize_weighted_feedback(
    std::span<const VtFeedbackBucket> buckets,
    const VirtualTexturePageCache& cache,
    bool include_parent_mips,
    uint32_t max_requests) {
    std::unordered_map<VtTileId, uint32_t, VtTileIdHash> counts;
    counts.reserve(std::min<size_t>(buckets.size(), 1024u));

    auto add_request = [&](const VtTileId& id, uint32_t w) {
        const VtRegisteredTexture* reg = cache.get_texture(id.vt_slot);
        if (!reg || id.mip >= reg->mip_levels) {
            return;
        }
        const uint32_t tx_max = vt_tiles_at_mip(reg->virtual_width, id.mip);
        const uint32_t ty_max = vt_tiles_at_mip(reg->virtual_height, id.mip);
        if (id.tile_x >= tx_max || id.tile_y >= ty_max) {
            return;
        }
        uint32_t& dst = counts[id];
        const uint64_t sum = static_cast<uint64_t>(dst) + static_cast<uint64_t>(w);
        dst = static_cast<uint32_t>(std::min<uint64_t>(sum, 0x3FFFFFFFULL));
    };

    for (const VtFeedbackBucket& b : buckets) {
        if (b.packed == 0u || b.hits == 0u) {
            continue;
        }
        VtTileId id{};
        if (!unpack_vt_feedback(b.packed, id)) {
            continue;
        }
        const uint32_t w = std::max(1u, b.hits) * 4u;
        add_request(id, w);
        if (include_parent_mips && !cache.is_tile_resident(id)) {
            const VtRegisteredTexture* reg = cache.get_texture(id.vt_slot);
            if (reg && id.mip + 1u < reg->mip_levels) {
                VtTileId parent = id;
                parent.mip = static_cast<uint8_t>(parent.mip + 1u);
                parent.tile_x = static_cast<uint16_t>(parent.tile_x >> 1u);
                parent.tile_y = static_cast<uint16_t>(parent.tile_y >> 1u);
                add_request(parent, std::max(1u, b.hits));
            }
        }
    }

    std::vector<VtTileRequest> out;
    out.reserve(counts.size());
    for (const auto& [tid, weight] : counts) {
        out.push_back(VtTileRequest{tid, weight});
    }

    // Sort strictly by descending screen-pixel coverage weight so large foreground tiles
    // always stay resident and never get evicted by tiny distant background slivers!
    std::sort(out.begin(), out.end(), [](const VtTileRequest& a, const VtTileRequest& b) {
        if (a.weight != b.weight) return a.weight > b.weight;
        if (a.tile.mip != b.tile.mip) return a.tile.mip > b.tile.mip;
        if (a.tile.vt_slot != b.tile.vt_slot) return a.tile.vt_slot < b.tile.vt_slot;
        if (a.tile.tile_y != b.tile.tile_y) return a.tile.tile_y < b.tile.tile_y;
        return a.tile.tile_x < b.tile.tile_x;
    });

    if (out.size() > max_requests) {
        out.resize(max_requests);
    }
    return out;
}

std::vector<VtTileRequest> decode_and_prioritize_feedback(
    std::span<const uint32_t> raw_feedback,
    const VirtualTexturePageCache& cache,
    bool include_parent_mips,
    uint32_t max_requests) {
    std::vector<VtFeedbackBucket> buckets;
    buckets.reserve(raw_feedback.size());
    for (uint32_t packed : raw_feedback) {
        if (packed != 0u) {
            buckets.push_back(VtFeedbackBucket{packed, 1u});
        }
    }
    return decode_and_prioritize_weighted_feedback(buckets, cache, include_parent_mips, max_requests);
}

std::array<uint8_t, 4> sample_vt_cpu_bilinear(
    const VtRegisteredTexture& reg,
    std::span<const VtPageTableMip> page_table_mips,
    std::span<const uint8_t> physical_atlas_rgba8,
    uint32_t atlas_tiles_x,
    uint32_t atlas_tiles_y,
    float u,
    float v,
    uint32_t requested_mip,
    VirtualTextureWrapMode wrap_mode) noexcept {
    if (page_table_mips.empty() || atlas_tiles_x == 0u || atlas_tiles_y == 0u) {
        return {0u, 0u, 0u, 255u};
    }

    const float wu = (wrap_mode == VirtualTextureWrapMode::Repeat)
        ? (u - std::floor(u))
        : std::clamp(u, 0.0f, 0.999999f);
    const float wv = (wrap_mode == VirtualTextureWrapMode::Repeat)
        ? (v - std::floor(v))
        : std::clamp(v, 0.0f, 0.999999f);

    const uint32_t qmip = std::min(requested_mip, static_cast<uint32_t>(page_table_mips.size() - 1u));
    const VtPageTableMip& pt = page_table_mips[qmip];
    const uint32_t qtx = std::min(static_cast<uint32_t>(wu * static_cast<float>(pt.width)), pt.width - 1u);
    const uint32_t qty = std::min(static_cast<uint32_t>(wv * static_cast<float>(pt.height)), pt.height - 1u);
    const VtPageTableEntry entry = pt.entries[static_cast<size_t>(qty) * pt.width + qtx];

    const uint32_t res_mip = entry.resident_mip;
    const uint32_t res_tx_cnt = vt_tiles_at_mip(reg.virtual_width, res_mip);
    const uint32_t res_ty_cnt = vt_tiles_at_mip(reg.virtual_height, res_mip);
    const uint32_t mip_shift = (res_mip >= qmip) ? (res_mip - qmip) : 0u;
    const uint32_t res_tx_idx = std::min(qtx >> mip_shift, res_tx_cnt - 1u);
    const uint32_t res_ty_idx = std::min(qty >> mip_shift, res_ty_cnt - 1u);

    // Derive intra-tile fraction relative to the resolved resident tile index so repeat-mode
    // fract(-eps) == 1.0 stays on the right/bottom edge (1.0) of the last tile instead of wrapping to 0.0.
    const float tile_u = wu * static_cast<float>(res_tx_cnt);
    const float tile_v = wv * static_cast<float>(res_ty_cnt);
    const float frac_u = std::clamp(tile_u - static_cast<float>(res_tx_idx), 0.0f, 1.0f);
    const float frac_v = std::clamp(tile_v - static_cast<float>(res_ty_idx), 0.0f, 1.0f);

    // Exact physical pixel coordinate inside [4.0, 132.0] of the 136x136 tile
    const float atlas_w = static_cast<float>(atlas_tiles_x * kVtPhysicalTileSize);
    const float atlas_h = static_cast<float>(atlas_tiles_y * kVtPhysicalTileSize);
    const float fx = static_cast<float>(entry.phys_x() * kVtPhysicalTileSize) +
                     static_cast<float>(kVtGutter) + frac_u * static_cast<float>(kVtTileSize) - 0.5f;
    const float fy = static_cast<float>(entry.phys_y() * kVtPhysicalTileSize) +
                     static_cast<float>(kVtGutter) + frac_v * static_cast<float>(kVtTileSize) - 0.5f;

    const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(atlas_w) - 1);
    const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(atlas_h) - 1);
    const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(atlas_w) - 1);
    const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(atlas_h) - 1);
    const float tx = fx - std::floor(fx);
    const float ty = fy - std::floor(fy);

    const uint32_t stride = atlas_tiles_x * kVtPhysicalTileSize;
    auto fetch = [&](int32_t x, int32_t y) -> std::array<float, 4> {
        const size_t off = (static_cast<size_t>(y) * stride + static_cast<size_t>(x)) * 4u;
        if (off + 4u > physical_atlas_rgba8.size()) return {0.0f, 0.0f, 0.0f, 255.0f};
        return {
            static_cast<float>(physical_atlas_rgba8[off + 0u]),
            static_cast<float>(physical_atlas_rgba8[off + 1u]),
            static_cast<float>(physical_atlas_rgba8[off + 2u]),
            static_cast<float>(physical_atlas_rgba8[off + 3u]),
        };
    };

    const auto c00 = fetch(x0, y0);
    const auto c10 = fetch(x1, y0);
    const auto c01 = fetch(x0, y1);
    const auto c11 = fetch(x1, y1);

    std::array<uint8_t, 4> out{};
    for (size_t c = 0u; c < 4u; ++c) {
        const float top = c00[c] + (c10[c] - c00[c]) * tx;
        const float bot = c01[c] + (c11[c] - c01[c]) * tx;
        const float val = top + (bot - top) * ty;
        out[c] = static_cast<uint8_t>(std::clamp<long>(std::lround(val), 0L, 255L));
    }
    return out;
}

} // namespace stratum::assets
