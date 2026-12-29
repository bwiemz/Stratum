#pragma once

#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kStTexMagic = 0x58545453u; // "STTX"
inline constexpr uint32_t kStTexVersion = 1u;
inline constexpr uint32_t kStTexVersionV2 = 2u;

enum class TextureFormat : uint8_t {
    RGBA8 = 0,
    BC1 = 1,
    BC3 = 2,
    BC5 = 3,
};

struct MipSlice {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t data_offset = 0;
    uint32_t data_size = 0;
};

struct StTexHeader {
    uint32_t magic = kStTexMagic;
    uint32_t version = kStTexVersion;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t flags = 0; // bit 0: srgb, bits 1..3: TextureFormat (v2), bit 4: has_mipchain_payload (v2)
};
static_assert(sizeof(StTexHeader) == 24);

struct TextureData {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    bool srgb = true;
    TextureFormat format = TextureFormat::RGBA8;
    std::vector<uint8_t> rgba8{};
    std::vector<uint8_t> compressed_data{};
    std::vector<MipSlice> mips{};

    [[nodiscard]] bool is_block_compressed() const noexcept {
        return format == TextureFormat::BC1 || format == TextureFormat::BC3 || format == TextureFormat::BC5;
    }

    [[nodiscard]] bool has_pixel_payload() const noexcept {
        return !rgba8.empty() || !compressed_data.empty();
    }

    [[nodiscard]] uint64_t cpu_byte_size() const noexcept {
        return static_cast<uint64_t>(rgba8.size()) +
               static_cast<uint64_t>(compressed_data.size()) +
               static_cast<uint64_t>(mips.size()) * sizeof(MipSlice);
    }
};

[[nodiscard]] uint32_t compute_mip_levels(uint32_t width, uint32_t height) noexcept;

[[nodiscard]] bool is_supported_procedural_texture_uri(std::string_view uri) noexcept;
[[nodiscard]] Result<TextureData> generate_procedural_texture(std::string_view uri);

[[nodiscard]] Status save_sttex(const std::filesystem::path& path, const TextureData& tex);
[[nodiscard]] Result<TextureData> load_sttex(const std::filesystem::path& path);
[[nodiscard]] Result<TextureData> parse_sttex(std::span<const uint8_t> bytes);

[[nodiscard]] Result<TextureData> parse_tga(std::span<const uint8_t> bytes, bool srgb = true);
[[nodiscard]] Result<TextureData> load_tga(const std::filesystem::path& path, bool srgb = true);

[[nodiscard]] Result<TextureData> parse_ppm(std::span<const uint8_t> bytes, bool srgb = true);
[[nodiscard]] Result<TextureData> load_ppm(const std::filesystem::path& path, bool srgb = true);

[[nodiscard]] Result<TextureData> parse_png(std::span<const uint8_t> bytes, bool srgb = true);
[[nodiscard]] Result<TextureData> load_png(const std::filesystem::path& path, bool srgb = true);

[[nodiscard]] Result<std::vector<uint8_t>> encode_png_rgb24(std::span<const uint8_t> rgb24,
                                                            uint32_t width,
                                                            uint32_t height);
[[nodiscard]] Result<std::vector<uint8_t>> encode_png_rgba8(std::span<const uint8_t> rgba8,
                                                            uint32_t width,
                                                            uint32_t height);
[[nodiscard]] Status save_png_rgb24(const std::filesystem::path& path,
                                    std::span<const uint8_t> rgb24,
                                    uint32_t width,
                                    uint32_t height);
[[nodiscard]] Status save_png(const std::filesystem::path& path, const TextureData& tex);

} // namespace stratum::assets
