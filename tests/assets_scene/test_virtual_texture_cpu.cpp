#include "stratum/assets/virtual_texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

using namespace stratum::assets;

TextureData make_smooth_test_texture(uint32_t w, uint32_t h) {
    TextureData tex{};
    tex.width = w;
    tex.height = h;
    tex.srgb = true;
    tex.rgba8.resize(static_cast<size_t>(w) * h * 4u);
    constexpr float kTwoPi = 6.28318530718f;
    for (uint32_t y = 0u; y < h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        for (uint32_t x = 0u; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            tex.rgba8[off + 0u] = static_cast<uint8_t>(std::lround((0.5f + 0.45f * std::sin(u * kTwoPi)) * 255.0f));
            tex.rgba8[off + 1u] = static_cast<uint8_t>(std::lround((0.5f + 0.45f * std::cos(v * kTwoPi)) * 255.0f));
            tex.rgba8[off + 2u] = static_cast<uint8_t>(std::lround((0.5f + 0.40f * std::sin((u + v) * kTwoPi)) * 255.0f));
            tex.rgba8[off + 3u] = 255u;
        }
    }
    return tex;
}

void blit_tile_to_atlas(std::vector<uint8_t>& atlas,
                        uint32_t atlas_tiles_x,
                        uint32_t phys_x,
                        uint32_t phys_y,
                        std::span<const uint8_t> tile_rgba8) {
    const uint32_t atlas_w = atlas_tiles_x * kVtPhysicalTileSize;
    for (uint32_t y = 0u; y < kVtPhysicalTileSize; ++y) {
        const size_t dst = (static_cast<size_t>(phys_y * kVtPhysicalTileSize + y) * atlas_w +
                            static_cast<size_t>(phys_x * kVtPhysicalTileSize)) * 4u;
        const size_t src = static_cast<size_t>(y) * kVtPhysicalTileSize * 4u;
        std::memcpy(atlas.data() + dst, tile_rgba8.data() + src, kVtPhysicalTileSize * 4u);
    }
}

} // namespace

STRATUM_TEST(vt_stvt_cook_roundtrip_and_bc_formats) {
    const TextureData src = make_smooth_test_texture(256u, 256u);

    // 1. RGBA8 sRGB cook + binary roundtrip + file save/load + corruption rejection
    auto cooked_res = cook_virtual_texture_from_rgba8(
        src, VirtualTextureFormat::Rgba8Srgb, VirtualTextureWrapMode::Repeat);
    STRATUM_EXPECT_TRUE(cooked_res.has_value());
    const VirtualTextureAsset& vt = *cooked_res;
    STRATUM_EXPECT_EQ(vt.virtual_width, 256u);
    STRATUM_EXPECT_EQ(vt.virtual_height, 256u);
    STRATUM_EXPECT_EQ(vt.mip_levels, 2u); // mip0=2x2 (4 tiles), mip1=1x1 (1 tile)
    STRATUM_EXPECT_EQ(vt.tiles.size(), 5u);

    auto enc = encode_stvt_bytes(vt);
    STRATUM_EXPECT_TRUE(enc.has_value());
    auto dec = decode_stvt_bytes(*enc);
    STRATUM_EXPECT_TRUE(dec.has_value());
    STRATUM_EXPECT_EQ(dec->payload_checksum, vt.payload_checksum);
    STRATUM_EXPECT_EQ(dec->tiles.size(), vt.tiles.size());

    // Flip 1 bit in payload -> checksum MUST reject
    std::vector<uint8_t> corrupt = *enc;
    corrupt.back() ^= 0x55u;
    STRATUM_EXPECT_FALSE(decode_stvt_bytes(corrupt).has_value());

    // File save + load roundtrip in temp dir
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "stratum_test_rank28.stvt";
    STRATUM_EXPECT_TRUE(save_stvt(tmp_path, vt).has_value());
    auto loaded = load_stvt(tmp_path);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    STRATUM_EXPECT_TRUE(loaded.has_value());
    STRATUM_EXPECT_EQ(loaded->payload_checksum, vt.payload_checksum);

    // 2. Verify 4px gutter exact continuity between adjacent mip-0 tiles (0,0) right gutter vs (1,0) left interior!
    auto t00 = decode_vt_tile_rgba8(*loaded, 0u, 0u, 0u);
    auto t10 = decode_vt_tile_rgba8(*loaded, 0u, 1u, 0u);
    STRATUM_EXPECT_TRUE(t00.has_value() && t10.has_value());
    for (uint32_t y = 0u; y < kVtTileSize; ++y) {
        const uint32_t py = kVtGutter + y;
        for (uint32_t g = 0u; g < kVtGutter; ++g) {
            const size_t off_t00 = (static_cast<size_t>(py) * kVtPhysicalTileSize + (kVtGutter + kVtTileSize + g)) * 4u;
            const size_t off_t10 = (static_cast<size_t>(py) * kVtPhysicalTileSize + (kVtGutter + g)) * 4u;
            for (size_t c = 0u; c < 4u; ++c) {
                STRATUM_EXPECT_EQ((*t00)[off_t00 + c], (*t10)[off_t10 + c]);
            }
        }
    }

    // 3. BC1 / BC3 / BC5 cooking & tile decode
    for (VirtualTextureFormat fmt : {VirtualTextureFormat::Bc1Srgb,
                                     VirtualTextureFormat::Bc3Srgb,
                                     VirtualTextureFormat::Bc5Unorm}) {
        auto bc_res = cook_virtual_texture_from_rgba8(src, fmt, VirtualTextureWrapMode::Repeat);
        STRATUM_EXPECT_TRUE(bc_res.has_value());
        auto bc_enc = encode_stvt_bytes(*bc_res);
        STRATUM_EXPECT_TRUE(bc_enc.has_value());
        auto bc_dec = decode_stvt_bytes(*bc_enc);
        STRATUM_EXPECT_TRUE(bc_dec.has_value());
        auto tile_rgba = decode_vt_tile_rgba8(*bc_dec, 0u, 0u, 0u);
        STRATUM_EXPECT_TRUE(tile_rgba.has_value());
        STRATUM_EXPECT_EQ(tile_rgba->size(), kVtPhysicalTileRgba8Bytes);
    }

    // 4. Reject non-power-of-two multiples of 128 (e.g., 384x384 would truncate mip 1+ tile counts!)
    const TextureData npot = make_smooth_test_texture(384u, 384u);
    STRATUM_EXPECT_FALSE(cook_virtual_texture_from_rgba8(
        npot, VirtualTextureFormat::Rgba8Srgb, VirtualTextureWrapMode::Repeat).has_value());

    VirtualTextureAsset bogus_npot = vt;
    bogus_npot.virtual_width = 384u;
    bogus_npot.virtual_height = 384u;
    STRATUM_EXPECT_FALSE(bogus_npot.is_valid());

    VirtualTexturePageCache npot_cache;
    STRATUM_EXPECT_TRUE(npot_cache.init(4u, 4u).has_value());
    STRATUM_EXPECT_FALSE(npot_cache.register_virtual_texture(1u, 384u, 384u).has_value());
    STRATUM_EXPECT_FALSE(npot_cache.register_virtual_texture(1u, 512u, 384u).has_value());
    // Rectangular power-of-two dimensions remain valid!
    STRATUM_EXPECT_TRUE(npot_cache.register_virtual_texture(1u, 512u, 256u).has_value());
}

STRATUM_TEST(vt_8k_procedural_gutter_and_zero_seam_sampling) {
    ProceduralVirtualTextureSource src{};
    src.virtual_width = 8192u;
    src.virtual_height = 8192u;
    src.pattern = ProceduralVtPattern::PrecisionSeamGrid;
    STRATUM_EXPECT_EQ(src.mip_levels(), 7u); // 64x64 .. 1x1

    // Verify 4px gutter of tile (0,0) matches tile (1,0) and wrap-around tile (63,0) bit-for-bit!
    std::vector<uint8_t> t00, t10, t63;
    src.generate_tile_rgba8(0u, 0u, 0u, t00);
    src.generate_tile_rgba8(0u, 1u, 0u, t10);
    src.generate_tile_rgba8(0u, 63u, 0u, t63);

    for (uint32_t y = 0u; y < kVtTileSize; ++y) {
        const uint32_t py = kVtGutter + y;
        for (uint32_t g = 0u; g < kVtGutter; ++g) {
            // Right gutter of (0,0) == left interior of (1,0)
            const size_t r0 = (static_cast<size_t>(py) * kVtPhysicalTileSize + (kVtGutter + kVtTileSize + g)) * 4u;
            const size_t l1 = (static_cast<size_t>(py) * kVtPhysicalTileSize + (kVtGutter + g)) * 4u;
            // Left gutter of (0,0) == right interior of (63,0) (wrap repeat)
            const size_t l0 = (static_cast<size_t>(py) * kVtPhysicalTileSize + g) * 4u;
            const size_t r63 = (static_cast<size_t>(py) * kVtPhysicalTileSize + (kVtGutter + kVtTileSize - kVtGutter + g)) * 4u;
            for (size_t c = 0u; c < 4u; ++c) {
                STRATUM_EXPECT_EQ(t00[r0 + c], t10[l1 + c]);
                STRATUM_EXPECT_EQ(t00[l0 + c], t63[r63 + c]);
            }
        }
    }

    // Stream into a 16 MiB-budget cache (14x14 physical tiles = 13.83 MiB <= 16 MiB)
    VirtualTexturePageCache cache;
    STRATUM_EXPECT_TRUE(cache.init_for_budget(16ULL * 1024ULL * 1024ULL).has_value());
    const VtCacheStats init_st = cache.stats();
    STRATUM_EXPECT_TRUE(init_st.physical_vram_bytes <= 16ULL * 1024ULL * 1024ULL);
    STRATUM_EXPECT_TRUE(init_st.max_physical_tiles >= 196u);

    auto pin = cache.register_virtual_texture(1u, 8192u, 8192u);
    STRATUM_EXPECT_TRUE(pin.has_value());
    STRATUM_EXPECT_EQ(cache.stats().virtual_footprint_bytes, 256ULL * 1024ULL * 1024ULL);

    std::vector<uint8_t> atlas(
        static_cast<size_t>(cache.atlas_tiles_x()) * cache.atlas_tiles_y() * kVtPhysicalTileRgba8Bytes, 0u);
    std::vector<uint8_t> scratch;
    src.generate_tile_rgba8(pin->tile.mip, pin->tile.tile_x, pin->tile.tile_y, scratch);
    blit_tile_to_atlas(atlas, cache.atlas_tiles_x(), pin->phys_x, pin->phys_y, scratch);

    // Upload mip-0 neighbors (0,0), (1,0), (63,0), (0,63), (63,63) into non-adjacent physical slots
    std::vector<VtTileRequest> reqs = {
        VtTileRequest{VtTileId{1u, 0u, 0u, 0u}, 10u},
        VtTileRequest{VtTileId{1u, 1u, 0u, 0u}, 10u},
        VtTileRequest{VtTileId{1u, 63u, 0u, 0u}, 10u},
        VtTileRequest{VtTileId{1u, 0u, 63u, 0u}, 10u},
        VtTileRequest{VtTileId{1u, 63u, 63u, 0u}, 10u},
    };
    auto uploads = cache.process_requests(reqs, 1u, 16u);
    STRATUM_EXPECT_EQ(uploads.size(), 5u);
    for (const VtTileUpload& up : uploads) {
        src.generate_tile_rgba8(up.tile.mip, up.tile.tile_x, up.tile.tile_y, scratch);
        blit_tile_to_atlas(atlas, cache.atlas_tiles_x(), up.phys_x, up.phys_y, scratch);
    }

    auto pt_res = cache.build_page_table_mips(1u);
    STRATUM_EXPECT_TRUE(pt_res.has_value());
    const VtRegisteredTexture* reg = cache.get_texture(1u);
    STRATUM_EXPECT_TRUE(reg != nullptr);

    // Sample directly across the tile seam at u = 1/64 (between tile (0,0) and tile (1,0))!
    const float seam_u = 1.0f / 64.0f;
    const float eps = 0.25f / 8192.0f;
    const auto left_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), seam_u - eps, 0.005f, 0u);
    const auto right_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), seam_u + eps, 0.005f, 0u);

    int32_t max_diff = 0;
    for (size_t c = 0u; c < 3u; ++c) {
        max_diff = std::max(max_diff, std::abs(static_cast<int32_t>(left_px[c]) - static_cast<int32_t>(right_px[c])));
    }
    STRATUM_EXPECT_TRUE(max_diff <= 3);

    // Verify repeat-mode wrap seam continuity at u = -1e-9f vs +1e-9f and v = -1e-9f vs +1e-9f
    // (where IEEE-754 fract(-1e-9f) == 1.0f MUST map to right/bottom edge of tile 63, NOT left/top edge!)
    const auto neg_u_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), -1e-9f, 0.005f, 0u);
    const auto pos_u_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), +1e-9f, 0.005f, 0u);
    const auto neg_v_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), 0.005f, -1e-9f, 0u);
    const auto pos_v_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), 0.005f, +1e-9f, 0u);
    for (size_t c = 0u; c < 3u; ++c) {
        STRATUM_EXPECT_TRUE(std::abs(static_cast<int32_t>(neg_u_px[c]) - static_cast<int32_t>(pos_u_px[c])) <= 1);
        STRATUM_EXPECT_TRUE(std::abs(static_cast<int32_t>(neg_v_px[c]) - static_cast<int32_t>(pos_v_px[c])) <= 1);
    }

    // Also verify wrap-seam continuity when falling back to coarsest resident mip (mip 2 request -> mip 6 resident)
    const auto neg_fb_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), -1e-9f, 0.25f, 2u);
    const auto pos_fb_px = sample_vt_cpu_bilinear(
        *reg, *pt_res, atlas, cache.atlas_tiles_x(), cache.atlas_tiles_y(), +1e-9f, 0.25f, 2u);
    for (size_t c = 0u; c < 3u; ++c) {
        STRATUM_EXPECT_TRUE(std::abs(static_cast<int32_t>(neg_fb_px[c]) - static_cast<int32_t>(pos_fb_px[c])) <= 1);
    }
}

STRATUM_TEST(vt_lru_eviction_and_coarser_mip_fallback) {
    // Tight 2x2 cache = 4 physical tiles total (1 pinned coarsest mip + 3 dynamic LRU slots!)
    VirtualTexturePageCache cache;
    STRATUM_EXPECT_TRUE(cache.init(2u, 2u).has_value());
    auto pin = cache.register_virtual_texture(1u, 1024u, 1024u); // 4 mips: 8x8, 4x4, 2x2, 1x1
    STRATUM_EXPECT_TRUE(pin.has_value());
    STRATUM_EXPECT_EQ(pin->tile.mip, 3u);

    // Verify ALL unstreamed tiles at mip 0 fall back cleanly to coarsest mip 3 (pinned)
    auto pt0 = cache.build_page_table_mips(1u);
    STRATUM_EXPECT_TRUE(pt0.has_value());
    for (const VtPageTableEntry& e : (*pt0)[0].entries) {
        STRATUM_EXPECT_EQ(e.resident_mip, 3u);
        STRATUM_EXPECT_EQ(e.phys_x(), pin->phys_x);
        STRATUM_EXPECT_EQ(e.phys_y(), pin->phys_y);
    }

    // Frame 1: stream 3 tiles: mip 2 (0,0), mip 1 (0,0), mip 0 (0,0) -> fills all 3 dynamic slots
    std::vector<VtTileRequest> f1 = {
        VtTileRequest{VtTileId{1u, 0u, 0u, 2u}, 10u},
        VtTileRequest{VtTileId{1u, 0u, 0u, 1u}, 8u},
        VtTileRequest{VtTileId{1u, 0u, 0u, 0u}, 6u},
    };
    auto up1 = cache.process_requests(f1, 1u, 8u);
    STRATUM_EXPECT_EQ(up1.size(), 3u);
    STRATUM_EXPECT_EQ(cache.stats().resident_tiles, 4u);
    STRATUM_EXPECT_EQ(cache.stats().total_evictions, 0u);

    // Check hierarchical fallback at mip 0:
    // - (0,0) -> mip 0
    // - (1,0) -> ancestor mip 1 (0,0)
    // - (2,0) -> ancestor mip 2 (0,0)
    // - (7,7) -> ancestor mip 3 (0,0) (coarsest pinned)
    auto pt1 = cache.build_page_table_mips(1u);
    STRATUM_EXPECT_TRUE(pt1.has_value());
    STRATUM_EXPECT_EQ((*pt1)[0].entries[0u].resident_mip, 0u);
    STRATUM_EXPECT_EQ((*pt1)[0].entries[1u].resident_mip, 1u);
    STRATUM_EXPECT_EQ((*pt1)[0].entries[2u].resident_mip, 2u);
    STRATUM_EXPECT_EQ((*pt1)[0].entries[7u * 8u + 7u].resident_mip, 3u);

    // Frame 2: keep mip 2 (0,0) and mip 0 (0,0) hot, and request NEW tile mip 0 (7,7)
    // -> MUST evict LRU unpinned tile mip 1 (0,0), NEVER evicting pinned mip 3 (0,0)!
    std::vector<VtTileRequest> f2 = {
        VtTileRequest{VtTileId{1u, 0u, 0u, 2u}, 10u},
        VtTileRequest{VtTileId{1u, 0u, 0u, 0u}, 10u},
        VtTileRequest{VtTileId{1u, 7u, 7u, 0u}, 10u},
    };
    auto up2 = cache.process_requests(f2, 2u, 8u);
    STRATUM_EXPECT_EQ(up2.size(), 1u);
    STRATUM_EXPECT_TRUE(up2[0].evicted_previous);
    STRATUM_EXPECT_TRUE(up2[0].evicted_tile == (VtTileId{1u, 0u, 0u, 1u}));
    STRATUM_EXPECT_TRUE(cache.is_tile_resident(VtTileId{1u, 0u, 0u, 3u})); // pinned stays resident!
    STRATUM_EXPECT_TRUE(cache.is_tile_resident(VtTileId{1u, 7u, 7u, 0u}));
    STRATUM_EXPECT_EQ(cache.stats().resident_tiles, 4u);
    STRATUM_EXPECT_EQ(cache.stats().total_evictions, 1u);
}

STRATUM_TEST(vt_feedback_pack_unpack_and_prioritizer) {
    VirtualTexturePageCache cache;
    STRATUM_EXPECT_TRUE(cache.init(4u, 4u).has_value());
    STRATUM_EXPECT_TRUE(cache.register_virtual_texture(1u, 8192u, 8192u).has_value());

    const uint32_t p_a = pack_vt_feedback(1u, 42u, 17u, 0u);
    const uint32_t p_b = pack_vt_feedback(1u, 5u, 9u, 2u);
    const uint32_t p_oob = pack_vt_feedback(1u, 99u, 99u, 0u); // > 63 out of bounds

    VtTileId u_a{};
    STRATUM_EXPECT_TRUE(unpack_vt_feedback(p_a, u_a));
    STRATUM_EXPECT_EQ(u_a.vt_slot, 1u);
    STRATUM_EXPECT_EQ(u_a.tile_x, 42u);
    STRATUM_EXPECT_EQ(u_a.tile_y, 17u);
    STRATUM_EXPECT_EQ(u_a.mip, 0u);

    std::vector<uint32_t> raw = {0u, p_oob, p_a, p_a, p_a, p_b};
    auto prioritized = decode_and_prioritize_feedback(raw, cache, true, 64u);
    STRATUM_EXPECT_FALSE(prioritized.empty());
    // Must filter out 0 and out-of-bounds tile (99,99)
    for (const VtTileRequest& r : prioritized) {
        STRATUM_EXPECT_FALSE(r.tile.tile_x == 99u && r.tile.tile_y == 99u);
    }
    // Coarsest ancestor comes first, finest requested tile (42,17,mip0) is present
    bool found_a = false;
    for (const VtTileRequest& r : prioritized) {
        if (r.tile == u_a) {
            found_a = true;
            STRATUM_EXPECT_EQ(r.weight, 12u); // 3 hits * 4
        }
    }
    STRATUM_EXPECT_TRUE(found_a);
}

int main() {
    const int rc = stratum::test::run_all_tests();
    if (stratum::core::MemoryTracker::total_live_bytes() != 0u) {
        std::fprintf(stderr, "MemoryTracker leak detected: %llu live bytes\n",
                     static_cast<unsigned long long>(stratum::core::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
