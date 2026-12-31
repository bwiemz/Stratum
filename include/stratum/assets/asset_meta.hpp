#pragma once

#include "stratum/core/error.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::assets {

struct AssetUuid {
    uint64_t hi = 0;
    uint64_t lo = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return hi != 0 || lo != 0;
    }

    constexpr bool operator==(const AssetUuid&) const = default;
    constexpr auto operator<=>(const AssetUuid&) const = default;

    // Canonical lowercase RFC 4122 string: "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
    [[nodiscard]] std::string to_string() const;

    // Canonical asset URI: "asset://<uuid>"
    [[nodiscard]] std::string to_uri() const;

    // Deterministic non-zero 64-bit runtime ID derived from UUID (+ optional sRGB domain)
    [[nodiscard]] uint64_t to_runtime_id(bool srgb = false) const noexcept;

    [[nodiscard]] static AssetUuid generate_v4() noexcept;
    [[nodiscard]] static AssetUuid from_seed(uint64_t seed_hi, uint64_t seed_lo) noexcept;

    // Parses canonical 36-char UUID, 32-char hex UUID, or "asset://<uuid>"
    [[nodiscard]] static Result<AssetUuid> parse(std::string_view text);
};

enum class AssetType : uint8_t {
    Unknown = 0,
    Mesh = 1,
    Texture = 2,
    Skeleton = 3,
    Audio = 4,
    Script = 5,
    Scene = 6,
    Buffer = 7,
    Prefab = 8,
    Material = 9,
    AnimGraph = 10,
    BehaviorTree = 11,
    Sequence = 12,
    Custom = 13,
    Shader = 14,
    WorldPartition = 15,
    Vfx = 16,
    WorldLayer = 17,
};

enum class TextureCompression : uint8_t {
    None = 0,
    BC1 = 1,
    BC3 = 2,
    BC5 = 3,
};

struct TextureImportSettings {
    bool srgb = true;
    bool generate_mipmaps = true;
    bool flip_y = false;
    bool is_normal_map = false;
    TextureCompression compression = TextureCompression::None;
    uint32_t max_size = 0; // 0 = no resize limit

    constexpr bool operator==(const TextureImportSettings&) const = default;
    [[nodiscard]] uint64_t compute_hash() const noexcept;
};

struct MeshImportSettings {
    bool generate_meshlets = true;
    bool generate_lods = true;
    bool recompute_normals = false;
    float mesh_scale = 1.0f;

    constexpr bool operator==(const MeshImportSettings&) const = default;
    [[nodiscard]] uint64_t compute_hash() const noexcept;
};

struct AssetMeta {
    uint32_t meta_version = 1u;
    AssetUuid uuid{};
    std::string source_path;
    AssetType asset_type = AssetType::Unknown;
    uint64_t content_hash = 0;
    uint64_t settings_hash = 0;
    TextureImportSettings texture{};
    MeshImportSettings mesh{};
    std::vector<std::string> dependencies;
    // Optional origin tracking for imported source containers (e.g. .glb / .gltf -> .stscene / .stprefab)
    std::string import_source_path;
    uint64_t import_source_hash = 0;

    [[nodiscard]] uint64_t compute_settings_hash() const noexcept;
};

[[nodiscard]] std::string_view asset_type_to_string(AssetType type) noexcept;
[[nodiscard]] AssetType parse_asset_type(std::string_view text) noexcept;
[[nodiscard]] AssetType infer_asset_type_from_path(const std::filesystem::path& path) noexcept;

[[nodiscard]] std::string_view texture_compression_to_string(TextureCompression comp) noexcept;
[[nodiscard]] Result<TextureCompression> parse_texture_compression(std::string_view text);

[[nodiscard]] std::filesystem::path meta_path_for(const std::filesystem::path& asset_path);
[[nodiscard]] Result<uint64_t> hash_file_fnv1a(const std::filesystem::path& path);

[[nodiscard]] std::string serialize_asset_meta_json(const AssetMeta& meta);
[[nodiscard]] Result<AssetMeta> parse_asset_meta_json(std::string_view json_text);

[[nodiscard]] Status save_asset_meta(const std::filesystem::path& meta_path, const AssetMeta& meta);
[[nodiscard]] Result<AssetMeta> load_asset_meta(const std::filesystem::path& meta_path);

} // namespace stratum::assets

namespace std {

template <>
struct hash<stratum::assets::AssetUuid> {
    size_t operator()(const stratum::assets::AssetUuid& u) const noexcept {
        uint64_t h = u.hi ^ (u.lo + 0x9E3779B97F4A7C15ULL + (u.hi << 6) + (u.hi >> 2));
        return static_cast<size_t>(h);
    }
};

} // namespace std
