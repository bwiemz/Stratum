#pragma once

#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::assets {

[[nodiscard]] size_t compute_mip_byte_size(uint32_t width, uint32_t height, TextureFormat fmt) noexcept;
[[nodiscard]] size_t compute_mipchain_byte_size(uint32_t width,
                                                uint32_t height,
                                                uint32_t mip_levels,
                                                TextureFormat fmt) noexcept;

[[nodiscard]] TextureFormat compression_to_texture_format(TextureCompression comp) noexcept;
[[nodiscard]] TextureCompression texture_format_to_compression(TextureFormat fmt) noexcept;

// Applies optional vertical flip and max_size downscale (preserves aspect ratio).
[[nodiscard]] Result<TextureData> preprocess_texture(const TextureData& src,
                                                     const TextureImportSettings& settings);

// Generates a complete RGBA8 mipchain [mip0..mipN-1] using sRGB-aware filtering or
// unit-normal renormalization for normal maps.
[[nodiscard]] Result<std::vector<TextureData>> generate_mipchain_rgba8(const TextureData& base,
                                                                       bool is_normal_map = false);

// Single-mip BC1 (DXT1, 8B/4x4), BC3 (DXT5, 16B/4x4), and BC5 (RGTC2, 16B/4x4) encoders
[[nodiscard]] std::vector<uint8_t> encode_bc1_mip(std::span<const uint8_t> rgba8,
                                                  uint32_t width,
                                                  uint32_t height);
[[nodiscard]] std::vector<uint8_t> encode_bc3_mip(std::span<const uint8_t> rgba8,
                                                  uint32_t width,
                                                  uint32_t height);
[[nodiscard]] std::vector<uint8_t> encode_bc5_mip(std::span<const uint8_t> rgba8,
                                                  uint32_t width,
                                                  uint32_t height);

// Single-mip BC1/BC3/BC5 exact CPU decoders -> RGBA8 (width * height * 4 bytes).
// For BC5, if `reconstruct_normal_z` is true, B = reconstructed unit-normal Z; else B = 0 (Vulkan RGTC2).
[[nodiscard]] Result<std::vector<uint8_t>> decode_bc_mip(std::span<const uint8_t> bc_bytes,
                                                         uint32_t width,
                                                         uint32_t height,
                                                         TextureFormat fmt,
                                                         bool reconstruct_normal_z = false);

// Full pipeline: preprocess -> optional mipchain -> optional BC1/BC3/BC5 compression -> TextureData. A block-compressed
// texture that already has the format, size and mips the settings ask for keeps its blocks; only its sRGB flag is set.
[[nodiscard]] Result<TextureData> compress_texture_mipchain(const TextureData& src,
                                                            const TextureImportSettings& settings);

// Automatic CPU-decompress fallback for GPUs lacking textureCompressionBC (returns RGBA8 TextureData,
// decompressing mip 0 into `rgba8` and all mips into `compressed_data` + `mips`).
[[nodiscard]] Result<TextureData> decompress_texture_to_rgba8(const TextureData& src,
                                                              bool reconstruct_normal_z = false);

// Quality metric helper (PSNR in dB across RGB or RGBA channels; returns 100.0 for exact match)
[[nodiscard]] double compute_rgba8_psnr_db(std::span<const uint8_t> ref_rgba8,
                                           std::span<const uint8_t> test_rgba8,
                                           uint32_t channel_count = 3u) noexcept;

} // namespace stratum::assets
