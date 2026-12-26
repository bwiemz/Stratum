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

struct StTexHeader {
    uint32_t magic = kStTexMagic;
    uint32_t version = kStTexVersion;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t flags = 0; // bit 0: srgb
};
static_assert(sizeof(StTexHeader) == 24);

struct TextureData {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    bool srgb = true;
    std::vector<uint8_t> rgba8;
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

} // namespace stratum::assets
