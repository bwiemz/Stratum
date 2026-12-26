#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cctype>

namespace stratum::assets {

namespace {

uint64_t compute_mesh_bytes(const MeshData& mesh) noexcept {
    return static_cast<uint64_t>(mesh.vertices.size()) * sizeof(PackedVertex) +
           static_cast<uint64_t>(mesh.indices.size()) * sizeof(uint32_t);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::filesystem::path resolve_uri_path(std::string_view uri,
                                       const std::filesystem::path& base_dir) {
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        return base_dir / p;
    }
    return p;
}

std::string canonicalize_asset_uri(std::string_view uri,
                                   const std::filesystem::path& base_dir,
                                   std::string_view virtual_prefix) {
    if (uri.starts_with(virtual_prefix)) {
        return std::string(uri);
    }
    if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
        const std::string_view prefix = uri.substr(0, scheme);
        if (prefix != "file") {
            return std::string(uri);
        }
    }
    const std::filesystem::path resolved = resolve_uri_path(uri, base_dir);
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(resolved, ec);
    if (!ec) {
        return canon.generic_string();
    }
    const std::filesystem::path abs_p = std::filesystem::absolute(resolved, ec);
    if (!ec) {
        return abs_p.lexically_normal().generic_string();
    }
    return resolved.lexically_normal().generic_string();
}

std::string make_texture_cache_key(std::string_view uri, bool srgb) {
    std::string key;
    key.reserve(uri.size() + 7);
    key.append(uri);
    key.push_back('\0');
    key.append(srgb ? "srgb" : "linear");
    return key;
}

} // namespace

AssetRegistry::~AssetRegistry() {
    clear();
}

AssetRegistry::AssetRegistry(AssetRegistry&& other) noexcept
    : entries_(std::move(other.entries_)),
      uri_to_id_(std::move(other.uri_to_id_)),
      tex_entries_(std::move(other.tex_entries_)),
      tex_uri_to_id_(std::move(other.tex_uri_to_id_)),
      total_tracked_bytes_(other.total_tracked_bytes_) {
    other.entries_.clear();
    other.uri_to_id_.clear();
    other.tex_entries_.clear();
    other.tex_uri_to_id_.clear();
    other.total_tracked_bytes_ = 0;
}

AssetRegistry& AssetRegistry::operator=(AssetRegistry&& other) noexcept {
    if (this != &other) {
        clear();
        entries_ = std::move(other.entries_);
        uri_to_id_ = std::move(other.uri_to_id_);
        tex_entries_ = std::move(other.tex_entries_);
        tex_uri_to_id_ = std::move(other.tex_uri_to_id_);
        total_tracked_bytes_ = other.total_tracked_bytes_;
        other.entries_.clear();
        other.uri_to_id_.clear();
        other.tex_entries_.clear();
        other.tex_uri_to_id_.clear();
        other.total_tracked_bytes_ = 0;
    }
    return *this;
}

uint64_t AssetRegistry::compute_asset_id(std::string_view uri) noexcept {
    const uint64_t h = fnv1a_64(uri);
    return h == 0 ? 1ULL : h;
}

Result<uint64_t> AssetRegistry::load_mesh(std::string_view uri,
                                          const std::filesystem::path& base_dir) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty mesh URI"));
    }

    if (!uri.starts_with("proc://")) {
        if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
            const std::string_view prefix = uri.substr(0, scheme);
            if (prefix != "file") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unsupported mesh URI scheme: " + std::string(prefix)));
            }
        }
    }

    const std::string canonical_uri = canonicalize_asset_uri(uri, base_dir, "proc://");
    if (auto it = uri_to_id_.find(canonical_uri); it != uri_to_id_.end()) {
        return it->second;
    }

    Result<MeshData> loaded = std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported mesh URI"));
    if (uri.starts_with("proc://")) {
        loaded = generate_procedural_mesh(uri);
    } else {
        const std::filesystem::path path = resolve_uri_path(uri, base_dir);
        const std::string ext = to_lower_ascii(path.extension().string());
        if (ext == ".stmesh") {
            loaded = load_stmesh(path);
        } else if (ext == ".obj") {
            loaded = load_obj(path);
        } else if (ext == ".gltf") {
            loaded = load_gltf(path);
        } else {
            return std::unexpected(make_error(ErrorCode::Unsupported,
                                              "Unsupported mesh file extension: " + path.string()));
        }
    }

    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    return register_mesh(canonical_uri, std::move(*loaded));
}

uint64_t AssetRegistry::register_mesh(std::string_view uri, MeshData mesh) {
    const uint64_t id = compute_asset_id(uri);
    if (auto it = entries_.find(id); it != entries_.end()) {
        MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
        total_tracked_bytes_ -= it->second.tracked_bytes;
        uri_to_id_.erase(it->second.uri);
        entries_.erase(it);
    }

    compute_mesh_bounds(mesh);
    const uint64_t bytes = compute_mesh_bytes(mesh);
    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
    total_tracked_bytes_ += bytes;

    std::string uri_str(uri);
    uri_to_id_[uri_str] = id;
    entries_.emplace(id, AssetEntry{std::move(uri_str), std::move(mesh), bytes});
    return id;
}

const MeshData* AssetRegistry::get_mesh(uint64_t id) const noexcept {
    auto it = entries_.find(id);
    return it != entries_.end() ? &it->second.mesh : nullptr;
}

const std::string* AssetRegistry::get_uri(uint64_t id) const noexcept {
    auto it = entries_.find(id);
    return it != entries_.end() ? &it->second.uri : nullptr;
}

std::optional<uint64_t> AssetRegistry::find_id(std::string_view uri,
                                               const std::filesystem::path& base_dir) const noexcept {
    if (base_dir.empty()) {
        if (auto it = uri_to_id_.find(std::string(uri)); it != uri_to_id_.end()) {
            return it->second;
        }
    }
    const std::string canonical_uri = canonicalize_asset_uri(uri, base_dir, "proc://");
    auto it = uri_to_id_.find(canonical_uri);
    if (it == uri_to_id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<uint64_t> AssetRegistry::all_mesh_ids() const {
    std::vector<uint64_t> ids;
    ids.reserve(entries_.size());
    for (const auto& [id, entry] : entries_) {
        (void)entry;
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool AssetRegistry::unload_mesh(uint64_t id) noexcept {
    auto it = entries_.find(id);
    if (it == entries_.end()) {
        return false;
    }
    MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
    total_tracked_bytes_ -= it->second.tracked_bytes;
    uri_to_id_.erase(it->second.uri);
    entries_.erase(it);
    return true;
}

Result<uint64_t> AssetRegistry::load_texture(std::string_view uri,
                                             const std::filesystem::path& base_dir,
                                             bool srgb) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty texture URI"));
    }

    if (!uri.starts_with("tex://")) {
        if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
            const std::string_view prefix = uri.substr(0, scheme);
            if (prefix != "file") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unsupported texture URI scheme: " + std::string(prefix)));
            }
        }
    }

    const std::string canonical_uri = canonicalize_asset_uri(uri, base_dir, "tex://");
    const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
    if (auto it = tex_uri_to_id_.find(cache_key); it != tex_uri_to_id_.end()) {
        return it->second;
    }

    Result<TextureData> loaded = std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported texture URI"));
    if (uri.starts_with("tex://")) {
        loaded = generate_procedural_texture(uri);
    } else {
        const std::filesystem::path path = resolve_uri_path(uri, base_dir);
        const std::string ext = to_lower_ascii(path.extension().string());
        if (ext == ".sttex") {
            loaded = load_sttex(path);
        } else if (ext == ".png") {
            loaded = load_png(path, srgb);
        } else if (ext == ".tga") {
            loaded = load_tga(path, srgb);
        } else if (ext == ".ppm") {
            loaded = load_ppm(path, srgb);
        } else {
            return std::unexpected(make_error(ErrorCode::Unsupported,
                                              "Unsupported texture file extension: " + path.string()));
        }
    }

    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    loaded->srgb = srgb;
    return register_texture(canonical_uri, std::move(*loaded));
}

uint64_t AssetRegistry::register_texture(std::string_view uri, TextureData texture) {
    std::string cache_key = make_texture_cache_key(uri, texture.srgb);
    const uint64_t id = compute_asset_id(cache_key);
    if (auto it = tex_entries_.find(id); it != tex_entries_.end()) {
        MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
        total_tracked_bytes_ -= it->second.tracked_bytes;
        tex_uri_to_id_.erase(it->second.cache_key);
        tex_entries_.erase(it);
    }

    if (texture.mip_levels == 0) {
        texture.mip_levels = compute_mip_levels(texture.width, texture.height);
    }
    const uint64_t bytes = static_cast<uint64_t>(texture.rgba8.size());
    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
    total_tracked_bytes_ += bytes;

    std::string uri_str(uri);
    tex_uri_to_id_[cache_key] = id;
    tex_entries_.emplace(
        id,
        TextureEntry{std::move(uri_str), std::move(cache_key), std::move(texture), bytes});
    return id;
}

const TextureData* AssetRegistry::get_texture(uint64_t id) const noexcept {
    auto it = tex_entries_.find(id);
    return it != tex_entries_.end() ? &it->second.texture : nullptr;
}

const std::string* AssetRegistry::get_texture_uri(uint64_t id) const noexcept {
    auto it = tex_entries_.find(id);
    return it != tex_entries_.end() ? &it->second.uri : nullptr;
}

std::optional<uint64_t> AssetRegistry::find_texture_id(
    std::string_view uri,
    const std::filesystem::path& base_dir,
    bool srgb) const noexcept {
    if (base_dir.empty()) {
        const std::string raw_key = make_texture_cache_key(uri, srgb);
        if (auto it = tex_uri_to_id_.find(raw_key); it != tex_uri_to_id_.end()) {
            return it->second;
        }
    }
    const std::string canonical_uri = canonicalize_asset_uri(uri, base_dir, "tex://");
    const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
    auto it = tex_uri_to_id_.find(cache_key);
    if (it == tex_uri_to_id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<uint64_t> AssetRegistry::all_texture_ids() const {
    std::vector<uint64_t> ids;
    ids.reserve(tex_entries_.size());
    for (const auto& [id, entry] : tex_entries_) {
        (void)entry;
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool AssetRegistry::unload_texture(uint64_t id) noexcept {
    auto it = tex_entries_.find(id);
    if (it == tex_entries_.end()) {
        return false;
    }
    MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
    total_tracked_bytes_ -= it->second.tracked_bytes;
    tex_uri_to_id_.erase(it->second.cache_key);
    tex_entries_.erase(it);
    return true;
}

void AssetRegistry::clear() noexcept {
    for (const auto& [id, entry] : entries_) {
        (void)id;
        MemoryTracker::record_free(MemoryTag::Assets, entry.tracked_bytes);
    }
    for (const auto& [id, entry] : tex_entries_) {
        (void)id;
        MemoryTracker::record_free(MemoryTag::Assets, entry.tracked_bytes);
    }
    total_tracked_bytes_ = 0;
    entries_.clear();
    uri_to_id_.clear();
    tex_entries_.clear();
    tex_uri_to_id_.clear();
}

} // namespace stratum::assets
