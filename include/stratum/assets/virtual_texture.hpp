#pragma once

#include "stratum/assets/texture.hpp"
#include "stratum/core/error.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kVtTileSize = 128u;
inline constexpr uint32_t kVtGutter = 4u;
inline constexpr uint32_t kVtPhysicalTileSize = kVtTileSize + 2u * kVtGutter; // 136x136 (divisible by 4 for BC)
inline constexpr uint32_t kVtMaxVirtualDim = 16384u;
inline constexpr uint32_t kVtMaxMipLevels = 12u;
inline constexpr uint32_t kVtMaxSlots = 16u;
inline constexpr uint32_t kVtPhysicalTileRgba8Bytes =
    kVtPhysicalTileSize * kVtPhysicalTileSize * 4u; // 73,984 bytes (~72.25 KiB)

enum class VirtualTextureFormat : uint8_t {
    Rgba8Srgb = 0,
    Rgba8Unorm = 1,
    Bc1Srgb = 2,
    Bc1Unorm = 3,
    Bc3Srgb = 4,
    Bc3Unorm = 5,
    Bc5Unorm = 6,
};

enum class VirtualTextureWrapMode : uint8_t {
    Repeat = 0,
    Clamp = 1,
};

struct VtTileId {
    uint32_t vt_slot = 0u; // 1-based virtual texture slot (0 = invalid)
    uint16_t tile_x = 0u;
    uint16_t tile_y = 0u;
    uint8_t mip = 0u;

    constexpr bool operator==(const VtTileId&) const = default;
};

struct VtTileIdHash {
    size_t operator()(const VtTileId& id) const noexcept {
        uint64_t h = (static_cast<uint64_t>(id.vt_slot) << 40u) |
                     (static_cast<uint64_t>(id.mip) << 32u) |
                     (static_cast<uint64_t>(id.tile_y) << 16u) |
                     static_cast<uint64_t>(id.tile_x);
        h ^= (h >> 33u);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33u);
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= (h >> 33u);
        return static_cast<size_t>(h);
    }
};

// Bit-packed GPU feedback entry:
//   bit 31:      valid (1)
//   bits 26..30: vt_slot (1..31)
//   bits 22..25: mip (0..15)
//   bits 11..21: tile_y (0..2047)
//   bits 0..10:  tile_x (0..2047)
[[nodiscard]] constexpr uint32_t pack_vt_feedback(uint32_t vt_slot,
                                                  uint32_t tile_x,
                                                  uint32_t tile_y,
                                                  uint32_t mip) noexcept {
    if (vt_slot == 0u || vt_slot > 31u || mip > 15u || tile_x > 2047u || tile_y > 2047u) {
        return 0u;
    }
    return (1u << 31u) |
           ((vt_slot & 0x1Fu) << 26u) |
           ((mip & 0xFu) << 22u) |
           ((tile_y & 0x7FFu) << 11u) |
           (tile_x & 0x7FFu);
}

[[nodiscard]] constexpr bool unpack_vt_feedback(uint32_t packed, VtTileId& out) noexcept {
    if ((packed & (1u << 31u)) == 0u) {
        return false;
    }
    const uint32_t slot = (packed >> 26u) & 0x1Fu;
    if (slot == 0u) {
        return false;
    }
    out.vt_slot = slot;
    out.mip = static_cast<uint8_t>((packed >> 22u) & 0xFu);
    out.tile_y = static_cast<uint16_t>((packed >> 11u) & 0x7FFu);
    out.tile_x = static_cast<uint16_t>(packed & 0x7FFu);
    return true;
}

[[nodiscard]] uint32_t vt_compute_mip_levels(uint32_t virtual_width, uint32_t virtual_height) noexcept;
[[nodiscard]] uint32_t vt_tiles_at_mip(uint32_t virtual_dim, uint32_t mip) noexcept;
[[nodiscard]] uint32_t vt_tile_byte_size(VirtualTextureFormat fmt) noexcept;
[[nodiscard]] bool vt_format_is_srgb(VirtualTextureFormat fmt) noexcept;
[[nodiscard]] bool vt_format_is_bc(VirtualTextureFormat fmt) noexcept;

struct VtTileEntry {
    uint32_t mip = 0u;
    uint32_t tile_x = 0u;
    uint32_t tile_y = 0u;
    uint64_t data_offset = 0u;
    uint32_t data_size = 0u;
};

struct VirtualTextureAsset {
    uint32_t virtual_width = 0u;
    uint32_t virtual_height = 0u;
    uint32_t tile_size = kVtTileSize;
    uint32_t gutter = kVtGutter;
    uint32_t mip_levels = 0u;
    VirtualTextureFormat format = VirtualTextureFormat::Rgba8Srgb;
    VirtualTextureWrapMode wrap_mode = VirtualTextureWrapMode::Repeat;
    uint64_t payload_checksum = 0u;
    std::vector<VtTileEntry> tiles;
    std::vector<uint8_t> payload;

    [[nodiscard]] bool is_valid() const noexcept;
    [[nodiscard]] const VtTileEntry* find_tile(uint32_t mip, uint32_t tile_x, uint32_t tile_y) const noexcept;
};

// Cooks an RGBA8 source texture into a tiled mipmapped `.stvt` asset with 4px gutter continuity
// and optional BC1/BC3/BC5 block compression per 136x136 physical tile.
[[nodiscard]] Result<VirtualTextureAsset> cook_virtual_texture_from_rgba8(
    const TextureData& src,
    VirtualTextureFormat format = VirtualTextureFormat::Rgba8Srgb,
    VirtualTextureWrapMode wrap_mode = VirtualTextureWrapMode::Repeat);

// Decodes a single 136x136 physical tile from a VirtualTextureAsset into RGBA8 (73,984 bytes).
[[nodiscard]] Result<std::vector<uint8_t>> decode_vt_tile_rgba8(
    const VirtualTextureAsset& asset,
    uint32_t mip,
    uint32_t tile_x,
    uint32_t tile_y);

// Binary `.stvt` container codec with FNV-1a checksum validation.
[[nodiscard]] Result<std::vector<uint8_t>> encode_stvt_bytes(const VirtualTextureAsset& asset);
[[nodiscard]] Result<VirtualTextureAsset> decode_stvt_bytes(std::span<const uint8_t> bytes);
[[nodiscard]] Status save_stvt(const std::filesystem::path& path, const VirtualTextureAsset& asset);
[[nodiscard]] Result<VirtualTextureAsset> load_stvt(const std::filesystem::path& path);

// Analytic O(1)-memory procedural tile source supporting 8K (8192x8192) and 16K (16384x16384)
// virtual textures without ever materializing 256+ MiB in host RAM.
enum class ProceduralVtPattern : uint8_t {
    CitadelStoneRunes = 0, // Rich 8K architectural stone masonry + bronze filigree + engraved glowing runes
    TerrainBiomeDetail = 1, // High-res 8K geological rock strata, moss veins, pebbles & trail stonework
    PrecisionSeamGrid = 2,  // Smooth analytic gradient + fine mip-sensitive detail for seam/mip verification
};

struct ProceduralVirtualTextureSource {
    uint32_t virtual_width = 8192u;
    uint32_t virtual_height = 8192u;
    ProceduralVtPattern pattern = ProceduralVtPattern::CitadelStoneRunes;
    VirtualTextureWrapMode wrap_mode = VirtualTextureWrapMode::Repeat;
    uint32_t seed = 0x57A70028u;

    [[nodiscard]] uint32_t mip_levels() const noexcept {
        return vt_compute_mip_levels(virtual_width, virtual_height);
    }

    // Generates exact 136x136x4 RGBA8 bytes (73,984 bytes) for tile (tile_x, tile_y) at `mip`,
    // including exact 4px gutter pixels matching adjacent tiles with zero seam discontinuity.
    void generate_tile_rgba8(uint32_t mip,
                             uint32_t tile_x,
                             uint32_t tile_y,
                             std::vector<uint8_t>& out_rgba8) const;
};

struct VtTileRequest {
    VtTileId tile{};
    uint32_t weight = 1u;
};

struct VtTileUpload {
    VtTileId tile{};
    uint16_t phys_x = 0u;
    uint16_t phys_y = 0u;
    bool evicted_previous = false;
    VtTileId evicted_tile{};
};

struct VtRegisteredTexture {
    uint32_t vt_slot = 0u;
    uint32_t virtual_width = 0u;
    uint32_t virtual_height = 0u;
    uint32_t mip_levels = 0u;
    uint32_t tiles_x_mip0 = 0u;
    uint32_t tiles_y_mip0 = 0u;
};

struct VtCacheStats {
    uint32_t max_physical_tiles = 0u;
    uint32_t atlas_tiles_x = 0u;
    uint32_t atlas_tiles_y = 0u;
    uint32_t resident_tiles = 0u;
    uint32_t pinned_tiles = 0u;
    uint32_t uploaded_last_frame = 0u;
    uint32_t evicted_last_frame = 0u;
    uint64_t total_uploads = 0u;
    uint64_t total_evictions = 0u;
    uint64_t total_cache_hits = 0u;
    uint64_t total_cache_misses = 0u;
    uint64_t physical_vram_bytes = 0u;
    uint64_t virtual_footprint_bytes = 0u;
};

// Packed R16G16_UINT page-table entry:
//   r = (phys_x & 0xFF) | ((phys_y & 0xFF) << 8)
//   g = resident_mip
struct VtPageTableEntry {
    uint16_t phys_xy_packed = 0u;
    uint16_t resident_mip = 0u;

    [[nodiscard]] constexpr uint32_t phys_x() const noexcept { return phys_xy_packed & 0xFFu; }
    [[nodiscard]] constexpr uint32_t phys_y() const noexcept { return (phys_xy_packed >> 8u) & 0xFFu; }
    [[nodiscard]] static constexpr VtPageTableEntry pack(uint32_t px, uint32_t py, uint32_t mip) noexcept {
        return VtPageTableEntry{
            static_cast<uint16_t>((px & 0xFFu) | ((py & 0xFFu) << 8u)),
            static_cast<uint16_t>(mip & 0xFFFFu)
        };
    }
};
static_assert(sizeof(VtPageTableEntry) == 4u);

struct VtPageTableMip {
    uint32_t mip = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::vector<VtPageTableEntry> entries; // width * height R16G16_UINT entries
};

// Strict-budget LRU physical page cache for Virtual Texturing.
// Guarantees physical tile count NEVER exceeds `max_physical_tiles` (e.g., 196 tiles = 13.83 MiB <= 16 MiB)
// and pins the coarsest 1x1 mip tile of every registered virtual texture so fallback indirection
// is always valid and surfaces never render black.
class VirtualTexturePageCache {
public:
    VirtualTexturePageCache() = default;

    // Initializes cache with exact atlas grid dimensions (total tiles = atlas_tiles_x * atlas_tiles_y).
    [[nodiscard]] Status init(uint32_t atlas_tiles_x,
                              uint32_t atlas_tiles_y,
                              uint32_t bytes_per_physical_tile = kVtPhysicalTileRgba8Bytes);

    // Convenience helper computing largest square/near-square grid fitting inside `max_vram_bytes`.
    [[nodiscard]] Status init_for_budget(uint64_t max_vram_bytes,
                                         uint32_t bytes_per_physical_tile = kVtPhysicalTileRgba8Bytes);

    void reset() noexcept;

    // Registers a virtual texture in slot [1..kVtMaxSlots], pinning its coarsest 1x1 mip tile
    // and returning the initial upload record for that pinned coarsest tile.
    [[nodiscard]] Result<VtTileUpload> register_virtual_texture(uint32_t vt_slot,
                                                                uint32_t virtual_width,
                                                                uint32_t virtual_height);

    [[nodiscard]] const VtRegisteredTexture* get_texture(uint32_t vt_slot) const noexcept;
    [[nodiscard]] bool is_tile_resident(const VtTileId& id, uint16_t* out_phys_x = nullptr,
                                        uint16_t* out_phys_y = nullptr) const noexcept;

    // Processes prioritized tile requests for `frame_index`, touching resident hits, evicting LRU
    // unpinned tiles when full, and returning at most `max_uploads_per_frame` tiles to upload.
    [[nodiscard]] std::vector<VtTileUpload> process_requests(std::span<const VtTileRequest> requests,
                                                             uint64_t frame_index,
                                                             uint32_t max_uploads_per_frame = 16u);

    // Builds the full mipmapped R16G16_UINT indirection page table for `vt_slot`, cascading
    // coarsest-to-finest so every non-resident tile maps to its finest resident ancestor mip.
    [[nodiscard]] Result<std::vector<VtPageTableMip>> build_page_table_mips(uint32_t vt_slot) const;

    [[nodiscard]] VtCacheStats stats() const noexcept;
    [[nodiscard]] uint32_t atlas_tiles_x() const noexcept { return atlas_tiles_x_; }
    [[nodiscard]] uint32_t atlas_tiles_y() const noexcept { return atlas_tiles_y_; }
    [[nodiscard]] uint32_t max_physical_tiles() const noexcept { return max_physical_tiles_; }

private:
    struct PhysicalSlot {
        uint16_t phys_x = 0u;
        uint16_t phys_y = 0u;
        bool occupied = false;
        bool pinned = false;
        VtTileId tile{};
        uint64_t last_used_frame = 0u;
        uint32_t last_weight = 0u;
    };

    [[nodiscard]] uint32_t find_victim_slot(uint64_t current_frame, uint32_t incoming_weight) const noexcept;
    [[nodiscard]] bool is_valid_tile_for_slot(const VtTileId& id) const noexcept;

    uint32_t atlas_tiles_x_ = 0u;
    uint32_t atlas_tiles_y_ = 0u;
    uint32_t max_physical_tiles_ = 0u;
    uint32_t bytes_per_tile_ = kVtPhysicalTileRgba8Bytes;
    std::vector<PhysicalSlot> slots_;
    std::unordered_map<VtTileId, uint32_t, VtTileIdHash> resident_map_;
    std::unordered_map<uint32_t, VtRegisteredTexture> textures_;

    uint32_t resident_count_ = 0u;
    uint32_t pinned_count_ = 0u;
    uint32_t uploaded_last_frame_ = 0u;
    uint32_t evicted_last_frame_ = 0u;
    uint64_t total_uploads_ = 0u;
    uint64_t total_evictions_ = 0u;
    uint64_t total_hits_ = 0u;
    uint64_t total_misses_ = 0u;
};

struct VtFeedbackBucket {
    uint32_t packed = 0u;
    uint32_t hits = 0u;
};
static_assert(sizeof(VtFeedbackBucket) == 8u);

// Decodes raw packed feedback uint32s from GPU feedback resolve, filters valid tile coordinates
// against `cache`, optionally adds parent-mip ancestors for smooth streaming, and sorts
// deterministically by descending screen-coverage weight.
[[nodiscard]] std::vector<VtTileRequest> decode_and_prioritize_feedback(
    std::span<const uint32_t> raw_feedback,
    const VirtualTexturePageCache& cache,
    bool include_parent_mips = true,
    uint32_t max_requests = 256u);

// Decodes screen-coverage weighted `{packed_tile, hit_count}` hash buckets directly from
// `vt_feedback_resolve.comp` so foreground tiles covering large screen areas always take priority.
[[nodiscard]] std::vector<VtTileRequest> decode_and_prioritize_weighted_feedback(
    std::span<const VtFeedbackBucket> buckets,
    const VirtualTexturePageCache& cache,
    bool include_parent_mips = true,
    uint32_t max_requests = 256u);

// Reference CPU sampler matching the GPU shader math exactly (indirection lookup + 4px gutter UV),
// used by unit tests to prove zero tile seam artifacts and exact coarser-mip fallback behavior.
[[nodiscard]] std::array<uint8_t, 4> sample_vt_cpu_bilinear(
    const VtRegisteredTexture& reg,
    std::span<const VtPageTableMip> page_table_mips,
    std::span<const uint8_t> physical_atlas_rgba8,
    uint32_t atlas_tiles_x,
    uint32_t atlas_tiles_y,
    float u,
    float v,
    uint32_t requested_mip,
    VirtualTextureWrapMode wrap_mode = VirtualTextureWrapMode::Repeat) noexcept;

} // namespace stratum::assets
