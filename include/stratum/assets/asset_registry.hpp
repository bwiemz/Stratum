#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/meshlet.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::assets {

class AssetRegistry {
public:
    AssetRegistry() = default;
    ~AssetRegistry();

    AssetRegistry(const AssetRegistry&) = delete;
    AssetRegistry& operator=(const AssetRegistry&) = delete;
    AssetRegistry(AssetRegistry&& other) noexcept;
    AssetRegistry& operator=(AssetRegistry&& other) noexcept;

    [[nodiscard]] static uint64_t compute_asset_id(std::string_view uri) noexcept;

    // Loads or returns a cached mesh for URI (`proc://...`, `file://...`, or path to `.obj`/`.gltf`/`.stmesh`).
    [[nodiscard]] Result<uint64_t> load_mesh(std::string_view uri,
                                             const std::filesystem::path& base_dir = {});

    // Registers an in-memory MeshData under the given URI (overwriting if already present).
    uint64_t register_mesh(std::string_view uri, MeshData mesh);

    [[nodiscard]] const MeshData* get_mesh(uint64_t id) const noexcept;
    [[nodiscard]] const std::string* get_uri(uint64_t id) const noexcept;
    [[nodiscard]] std::optional<uint64_t> find_id(
        std::string_view uri,
        const std::filesystem::path& base_dir = {}) const noexcept;
    [[nodiscard]] std::vector<uint64_t> all_mesh_ids() const;

    [[nodiscard]] size_t mesh_count() const noexcept { return entries_.size(); }
    [[nodiscard]] uint64_t tracked_bytes() const noexcept { return total_tracked_bytes_; }

    bool unload_mesh(uint64_t id) noexcept;

    // Texture assets (`tex://...`, `file://...`, or path to `.sttex`/`.png`/`.tga`/`.ppm`).
    [[nodiscard]] Result<uint64_t> load_texture(std::string_view uri,
                                                const std::filesystem::path& base_dir = {},
                                                bool srgb = true);
    uint64_t register_texture(std::string_view uri, TextureData texture);

    [[nodiscard]] const TextureData* get_texture(uint64_t id) const noexcept;
    [[nodiscard]] const std::string* get_texture_uri(uint64_t id) const noexcept;
    [[nodiscard]] std::optional<uint64_t> find_texture_id(
        std::string_view uri,
        const std::filesystem::path& base_dir = {},
        bool srgb = true) const noexcept;
    [[nodiscard]] std::vector<uint64_t> all_texture_ids() const;
    [[nodiscard]] size_t texture_count() const noexcept { return tex_entries_.size(); }
    bool unload_texture(uint64_t id) noexcept;

    void clear() noexcept;

private:
    struct AssetEntry {
        std::string uri;
        MeshData mesh;
        uint64_t tracked_bytes = 0;
    };

    struct TextureEntry {
        std::string uri;
        std::string cache_key;
        TextureData texture;
        uint64_t tracked_bytes = 0;
    };

    std::unordered_map<uint64_t, AssetEntry> entries_;
    std::unordered_map<std::string, uint64_t> uri_to_id_;
    std::unordered_map<uint64_t, TextureEntry> tex_entries_;
    std::unordered_map<std::string, uint64_t> tex_uri_to_id_;
    uint64_t total_tracked_bytes_ = 0;
};

} // namespace stratum::assets
