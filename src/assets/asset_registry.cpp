#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <utility>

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
    if (uri.starts_with("asset://")) {
        if (auto u = AssetUuid::parse(uri)) {
            return u->to_uri();
        }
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

Result<MeshData> load_mesh_from_disk(const std::filesystem::path& path, float mesh_scale = 1.0f) {
    const std::string ext = to_lower_ascii(path.extension().string());
    Result<MeshData> loaded = std::unexpected(
        make_error(ErrorCode::Unsupported, "Unsupported mesh file extension: " + path.string()));
    if (ext == ".stmesh") {
        loaded = load_stmesh(path);
    } else if (ext == ".obj") {
        loaded = load_obj(path);
    } else if (ext == ".gltf" || ext == ".glb") {
        loaded = load_gltf(path);
    }
    if (!loaded) {
        return loaded;
    }
    if (std::isfinite(mesh_scale) && mesh_scale > 0.0f && std::abs(mesh_scale - 1.0f) > 1e-6f) {
        for (PackedVertex& v : loaded->vertices) {
            v.pos[0] *= mesh_scale;
            v.pos[1] *= mesh_scale;
            v.pos[2] *= mesh_scale;
        }
    }
    compute_mesh_bounds(*loaded);
    return loaded;
}

Result<TextureData> load_texture_from_disk(const std::filesystem::path& path,
                                           bool srgb,
                                           const TextureImportSettings* meta_settings = nullptr) {
    const std::string ext = to_lower_ascii(path.extension().string());
    Result<TextureData> loaded = std::unexpected(
        make_error(ErrorCode::Unsupported, "Unsupported texture file extension: " + path.string()));
    if (ext == ".sttex") {
        loaded = load_sttex(path);
    } else if (ext == ".png") {
        loaded = load_png(path, srgb);
    } else if (ext == ".tga") {
        loaded = load_tga(path, srgb);
    } else if (ext == ".ppm") {
        loaded = load_ppm(path, srgb);
    }
    if (!loaded) {
        return loaded;
    }
    if (ext != ".sttex" && meta_settings &&
        (meta_settings->compression != TextureCompression::None ||
         meta_settings->flip_y || meta_settings->max_size > 0u)) {
        TextureImportSettings eff = *meta_settings;
        eff.srgb = (eff.compression == TextureCompression::BC5) ? false : srgb;
        loaded = compress_texture_mipchain(*loaded, eff);
        if (!loaded) {
            return loaded;
        }
    }
    loaded->srgb = (loaded->format == TextureFormat::BC5) ? false : srgb;
    if (loaded->mip_levels == 0) {
        loaded->mip_levels = compute_mip_levels(loaded->width, loaded->height);
    }
    return loaded;
}

} // namespace

struct AssetRegistry::AsyncState {
    struct CompletedJob {
        uint64_t request_id = 0;
        bool is_texture = false;
        std::string canonical_uri;
        std::string dedup_key;
        bool srgb = true;
        std::optional<Error> error;
        MeshData mesh{};
        TextureData texture{};
        uint64_t staged_bytes = 0;

        CompletedJob() = default;
        ~CompletedJob() noexcept {
            release_staged_tracking();
        }
        CompletedJob(const CompletedJob&) = delete;
        CompletedJob& operator=(const CompletedJob&) = delete;
        CompletedJob(CompletedJob&& other) noexcept
            : request_id(other.request_id),
              is_texture(other.is_texture),
              canonical_uri(std::move(other.canonical_uri)),
              dedup_key(std::move(other.dedup_key)),
              srgb(other.srgb),
              error(std::move(other.error)),
              mesh(std::move(other.mesh)),
              texture(std::move(other.texture)),
              staged_bytes(std::exchange(other.staged_bytes, 0ULL)) {}
        CompletedJob& operator=(CompletedJob&& other) noexcept {
            if (this != &other) {
                release_staged_tracking();
                request_id = other.request_id;
                is_texture = other.is_texture;
                canonical_uri = std::move(other.canonical_uri);
                dedup_key = std::move(other.dedup_key);
                srgb = other.srgb;
                error = std::move(other.error);
                mesh = std::move(other.mesh);
                texture = std::move(other.texture);
                staged_bytes = std::exchange(other.staged_bytes, 0ULL);
            }
            return *this;
        }

        void release_staged_tracking() noexcept {
            if (staged_bytes > 0) {
                MemoryTracker::record_free(MemoryTag::Assets, staged_bytes);
                staged_bytes = 0;
            }
        }
    };

    struct RequestRecord {
        AsyncLoadState state = AsyncLoadState::Pending;
        uint64_t asset_id = 0;
        std::optional<Error> error;
    };

    std::mutex mutex;
    std::condition_variable cv;
    uint64_t next_request_id = 1;
    uint32_t in_flight_workers = 0;
    std::atomic<bool> cancelled{false};

    std::unordered_map<uint64_t, RequestRecord> requests;
    std::unordered_map<std::string, uint64_t> in_flight_keys;
    std::vector<core::JobHandle> job_handles;
    std::vector<CompletedJob> completed_queue;
};

AssetRegistry::AssetRegistry() : async_(std::make_shared<AsyncState>()) {}

AssetRegistry::~AssetRegistry() {
    clear();
}

AssetRegistry::AssetRegistry(AssetRegistry&& other) noexcept
    : asset_db_(std::exchange(other.asset_db_, nullptr)),
      entries_(std::move(other.entries_)),
      uri_to_id_(std::move(other.uri_to_id_)),
      tex_entries_(std::move(other.tex_entries_)),
      tex_uri_to_id_(std::move(other.tex_uri_to_id_)),
      total_tracked_bytes_(std::exchange(other.total_tracked_bytes_, 0ULL)),
      async_(std::move(other.async_)) {
    other.async_ = std::make_shared<AsyncState>();
}

AssetRegistry& AssetRegistry::operator=(AssetRegistry&& other) noexcept {
    if (this != &other) {
        clear();
        asset_db_ = std::exchange(other.asset_db_, nullptr);
        entries_ = std::move(other.entries_);
        uri_to_id_ = std::move(other.uri_to_id_);
        tex_entries_ = std::move(other.tex_entries_);
        tex_uri_to_id_ = std::move(other.tex_uri_to_id_);
        total_tracked_bytes_ = std::exchange(other.total_tracked_bytes_, 0ULL);
        async_ = std::move(other.async_);
        other.async_ = std::make_shared<AsyncState>();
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

    const bool is_asset_uuid = uri.starts_with("asset://");
    if (!uri.starts_with("proc://") && !is_asset_uuid) {
        if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
            const std::string_view prefix = uri.substr(0, scheme);
            if (prefix != "file") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unsupported mesh URI scheme: " + std::string(prefix)));
            }
        }
    }

    std::string canonical_uri;
    std::filesystem::path resolved_path;
    float mesh_scale = 1.0f;

    if (is_asset_uuid) {
        auto u = AssetUuid::parse(uri);
        if (!u) {
            return std::unexpected(u.error());
        }
        canonical_uri = u->to_uri();
        if (auto it = uri_to_id_.find(canonical_uri); it != uri_to_id_.end()) {
            return it->second;
        }
        if (!asset_db_) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Cannot resolve asset:// URI without AssetDatabase: " + canonical_uri));
        }
        const AssetRecord* rec = asset_db_->find_by_uuid(*u);
        if (!rec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Asset UUID not found in AssetDatabase: " + canonical_uri));
        }
        resolved_path = rec->abs_path;
        mesh_scale = rec->meta.mesh.mesh_scale;
    } else {
        canonical_uri = canonicalize_asset_uri(uri, base_dir, "proc://");
        if (auto it = uri_to_id_.find(canonical_uri); it != uri_to_id_.end()) {
            return it->second;
        }
        if (!uri.starts_with("proc://")) {
            resolved_path = resolve_uri_path(uri, base_dir);
            if (asset_db_) {
                if (const AssetRecord* rec = asset_db_->find_by_path(resolved_path)) {
                    mesh_scale = rec->meta.mesh.mesh_scale;
                }
            }
        }
    }

    Result<MeshData> loaded = uri.starts_with("proc://")
        ? generate_procedural_mesh(uri)
        : load_mesh_from_disk(resolved_path, mesh_scale);

    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    return register_mesh(canonical_uri, std::move(*loaded));
}

Result<uint64_t> AssetRegistry::reload_mesh(std::string_view uri,
                                            const std::filesystem::path& base_dir) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty mesh URI"));
    }
    if (uri.starts_with("proc://")) {
        return load_mesh(uri, base_dir);
    }

    const bool is_asset_uuid = uri.starts_with("asset://");
    if (!is_asset_uuid) {
        if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
            if (uri.substr(0, scheme) != "file") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unsupported mesh URI scheme: " + std::string(uri)));
            }
        }
    }

    std::string canonical_uri;
    std::filesystem::path resolved_path;
    float mesh_scale = 1.0f;

    if (is_asset_uuid) {
        auto u = AssetUuid::parse(uri);
        if (!u) return std::unexpected(u.error());
        canonical_uri = u->to_uri();
        if (!asset_db_) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Cannot resolve asset:// URI without AssetDatabase: " + canonical_uri));
        }
        const AssetRecord* rec = asset_db_->find_by_uuid(*u);
        if (!rec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Asset UUID not found in AssetDatabase: " + canonical_uri));
        }
        resolved_path = rec->abs_path;
        mesh_scale = rec->meta.mesh.mesh_scale;
    } else {
        canonical_uri = canonicalize_asset_uri(uri, base_dir, "proc://");
        resolved_path = resolve_uri_path(uri, base_dir);
        if (asset_db_) {
            if (const AssetRecord* rec = asset_db_->find_by_path(resolved_path)) {
                mesh_scale = rec->meta.mesh.mesh_scale;
            }
        }
    }

    auto loaded = load_mesh_from_disk(resolved_path, mesh_scale);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    return register_mesh(canonical_uri, std::move(*loaded));
}

uint64_t AssetRegistry::register_mesh(std::string_view uri, MeshData mesh) {
    const uint64_t id = compute_asset_id(uri);
    uint32_t prev_refs = 0;
    if (auto it = entries_.find(id); it != entries_.end()) {
        prev_refs = it->second.ref_count;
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
    entries_.emplace(id, AssetEntry{std::move(uri_str), std::move(mesh), bytes, prev_refs});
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

void AssetRegistry::retain_mesh(uint64_t id) noexcept {
    if (auto it = entries_.find(id); it != entries_.end()) {
        ++it->second.ref_count;
    }
}

void AssetRegistry::release_mesh(uint64_t id) noexcept {
    if (auto it = entries_.find(id); it != entries_.end() && it->second.ref_count > 0) {
        --it->second.ref_count;
    }
}

uint32_t AssetRegistry::mesh_ref_count(uint64_t id) const noexcept {
    auto it = entries_.find(id);
    return it != entries_.end() ? it->second.ref_count : 0u;
}

Result<uint64_t> AssetRegistry::load_texture(std::string_view uri,
                                             const std::filesystem::path& base_dir,
                                             bool srgb) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty texture URI"));
    }

    const bool is_asset_uuid = uri.starts_with("asset://");
    if (!uri.starts_with("tex://") && !is_asset_uuid) {
        if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
            const std::string_view prefix = uri.substr(0, scheme);
            if (prefix != "file") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unsupported texture URI scheme: " + std::string(prefix)));
            }
        }
    }

    std::string canonical_uri;
    std::filesystem::path resolved_path;
    std::optional<TextureImportSettings> meta_tex_settings;

    if (is_asset_uuid) {
        auto u = AssetUuid::parse(uri);
        if (!u) {
            return std::unexpected(u.error());
        }
        canonical_uri = u->to_uri();
        const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
        if (auto it = tex_uri_to_id_.find(cache_key); it != tex_uri_to_id_.end()) {
            return it->second;
        }
        if (!asset_db_) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Cannot resolve asset:// URI without AssetDatabase: " + canonical_uri));
        }
        const AssetRecord* rec = asset_db_->find_by_uuid(*u);
        if (!rec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Asset UUID not found in AssetDatabase: " + canonical_uri));
        }
        resolved_path = rec->abs_path;
        if (rec->type == AssetType::Texture) {
            meta_tex_settings = rec->meta.texture;
        }
    } else {
        canonical_uri = canonicalize_asset_uri(uri, base_dir, "tex://");
        const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
        if (auto it = tex_uri_to_id_.find(cache_key); it != tex_uri_to_id_.end()) {
            return it->second;
        }
        if (!uri.starts_with("tex://")) {
            resolved_path = resolve_uri_path(uri, base_dir);
            if (asset_db_) {
                if (const AssetRecord* rec = asset_db_->find_by_path(resolved_path);
                    rec && rec->type == AssetType::Texture) {
                    meta_tex_settings = rec->meta.texture;
                }
            }
        }
    }

    Result<TextureData> loaded = uri.starts_with("tex://")
        ? generate_procedural_texture(uri)
        : load_texture_from_disk(resolved_path, srgb,
                                 meta_tex_settings ? &(*meta_tex_settings) : nullptr);

    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    loaded->srgb = (loaded->format == TextureFormat::BC5) ? false : srgb;
    const uint64_t id = register_texture(canonical_uri, std::move(*loaded));
    // If BC5 forced linear while caller requested srgb=true, also alias caller's cache key
    const std::string requested_key = make_texture_cache_key(canonical_uri, srgb);
    tex_uri_to_id_[requested_key] = id;
    return id;
}

Result<uint64_t> AssetRegistry::reload_texture(std::string_view uri,
                                               const std::filesystem::path& base_dir,
                                               bool srgb) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty texture URI"));
    }
    if (uri.starts_with("tex://")) {
        return load_texture(uri, base_dir, srgb);
    }

    const bool is_asset_uuid = uri.starts_with("asset://");
    if (!is_asset_uuid) {
        if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
            if (uri.substr(0, scheme) != "file") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unsupported texture URI scheme: " + std::string(uri)));
            }
        }
    }

    std::string canonical_uri;
    std::filesystem::path resolved_path;
    std::optional<TextureImportSettings> meta_tex_settings;

    if (is_asset_uuid) {
        auto u = AssetUuid::parse(uri);
        if (!u) return std::unexpected(u.error());
        canonical_uri = u->to_uri();
        if (!asset_db_) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Cannot resolve asset:// URI without AssetDatabase: " + canonical_uri));
        }
        const AssetRecord* rec = asset_db_->find_by_uuid(*u);
        if (!rec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Asset UUID not found in AssetDatabase: " + canonical_uri));
        }
        resolved_path = rec->abs_path;
        if (rec->type == AssetType::Texture) {
            meta_tex_settings = rec->meta.texture;
        }
    } else {
        canonical_uri = canonicalize_asset_uri(uri, base_dir, "tex://");
        resolved_path = resolve_uri_path(uri, base_dir);
        if (asset_db_) {
            if (const AssetRecord* rec = asset_db_->find_by_path(resolved_path);
                rec && rec->type == AssetType::Texture) {
                meta_tex_settings = rec->meta.texture;
            }
        }
    }

    auto loaded = load_texture_from_disk(resolved_path, srgb,
                                         meta_tex_settings ? &(*meta_tex_settings) : nullptr);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    loaded->srgb = (loaded->format == TextureFormat::BC5) ? false : srgb;
    const uint64_t id = register_texture(canonical_uri, std::move(*loaded));
    const std::string requested_key = make_texture_cache_key(canonical_uri, srgb);
    tex_uri_to_id_[requested_key] = id;
    return id;
}

uint64_t AssetRegistry::register_texture(std::string_view uri, TextureData texture) {
    if (texture.format == TextureFormat::BC5) {
        texture.srgb = false;
    }
    std::string cache_key = make_texture_cache_key(uri, texture.srgb);
    const uint64_t id = compute_asset_id(cache_key);
    uint32_t prev_refs = 0;
    if (auto it = tex_entries_.find(id); it != tex_entries_.end()) {
        prev_refs = it->second.ref_count;
        MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
        total_tracked_bytes_ -= it->second.tracked_bytes;
        tex_uri_to_id_.erase(it->second.cache_key);
        tex_entries_.erase(it);
    }

    if (texture.mip_levels == 0) {
        texture.mip_levels = compute_mip_levels(texture.width, texture.height);
    }
    const uint64_t bytes = texture.cpu_byte_size();
    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
    total_tracked_bytes_ += bytes;

    std::string uri_str(uri);
    tex_uri_to_id_[cache_key] = id;
    tex_entries_.emplace(
        id,
        TextureEntry{std::move(uri_str), std::move(cache_key), std::move(texture), bytes, prev_refs});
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
    for (auto uit = tex_uri_to_id_.begin(); uit != tex_uri_to_id_.end();) {
        if (uit->second == id) {
            uit = tex_uri_to_id_.erase(uit);
        } else {
            ++uit;
        }
    }
    tex_entries_.erase(it);
    return true;
}

void AssetRegistry::retain_texture(uint64_t id) noexcept {
    if (auto it = tex_entries_.find(id); it != tex_entries_.end()) {
        ++it->second.ref_count;
    }
}

void AssetRegistry::release_texture(uint64_t id) noexcept {
    if (auto it = tex_entries_.find(id); it != tex_entries_.end() && it->second.ref_count > 0) {
        --it->second.ref_count;
    }
}

uint32_t AssetRegistry::texture_ref_count(uint64_t id) const noexcept {
    auto it = tex_entries_.find(id);
    return it != tex_entries_.end() ? it->second.ref_count : 0u;
}

// --- Async Loading ---

AsyncLoadHandle AssetRegistry::load_mesh_async(core::JobSystem& jobs,
                                               std::string_view uri,
                                               const std::filesystem::path& base_dir) {
    if (!async_) {
        async_ = std::make_shared<AsyncState>();
    }

    auto make_immediate = [&](Result<uint64_t> res) -> AsyncLoadHandle {
        std::lock_guard lock(async_->mutex);
        const uint64_t req_id = async_->next_request_id++;
        AsyncState::RequestRecord rr{};
        if (res) {
            rr.state = AsyncLoadState::Ready;
            rr.asset_id = *res;
        } else {
            rr.state = AsyncLoadState::Failed;
            rr.error = res.error();
        }
        async_->requests.emplace(req_id, std::move(rr));
        return AsyncLoadHandle{req_id, false};
    };

    if (uri.empty()) {
        return make_immediate(std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty mesh URI")));
    }

    const bool is_proc = uri.starts_with("proc://");
    const bool is_uuid = uri.starts_with("asset://");
    std::string canonical_uri;
    std::filesystem::path disk_path;
    float mesh_scale = 1.0f;

    if (is_uuid) {
        auto u = AssetUuid::parse(uri);
        if (!u) return make_immediate(std::unexpected(u.error()));
        canonical_uri = u->to_uri();
        if (auto it = uri_to_id_.find(canonical_uri); it != uri_to_id_.end()) {
            return make_immediate(it->second);
        }
        if (!asset_db_) {
            return make_immediate(std::unexpected(make_error(
                ErrorCode::NotFound, "Cannot resolve asset:// URI without AssetDatabase: " + canonical_uri)));
        }
        const AssetRecord* rec = asset_db_->find_by_uuid(*u);
        if (!rec) {
            return make_immediate(std::unexpected(make_error(
                ErrorCode::NotFound, "Asset UUID not found: " + canonical_uri)));
        }
        disk_path = rec->abs_path;
        mesh_scale = rec->meta.mesh.mesh_scale;
    } else {
        if (!is_proc) {
            if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
                const std::string_view prefix = uri.substr(0, scheme);
                if (prefix != "file") {
                    return make_immediate(std::unexpected(make_error(
                        ErrorCode::InvalidArgument, "Unsupported mesh URI scheme: " + std::string(prefix))));
                }
            }
        }
        canonical_uri = canonicalize_asset_uri(uri, base_dir, "proc://");
        if (auto it = uri_to_id_.find(canonical_uri); it != uri_to_id_.end()) {
            return make_immediate(it->second);
        }
        if (!is_proc) {
            disk_path = resolve_uri_path(uri, base_dir);
            if (asset_db_) {
                if (const AssetRecord* rec = asset_db_->find_by_path(disk_path)) {
                    mesh_scale = rec->meta.mesh.mesh_scale;
                }
            }
        }
    }

    const std::string dedup_key = "M:" + canonical_uri;
    uint64_t req_id = 0;
    {
        std::lock_guard lock(async_->mutex);
        if (auto it = async_->in_flight_keys.find(dedup_key); it != async_->in_flight_keys.end()) {
            return AsyncLoadHandle{it->second, false};
        }
        req_id = async_->next_request_id++;
        async_->requests.emplace(req_id, AsyncState::RequestRecord{AsyncLoadState::Pending, 0, std::nullopt});
        async_->in_flight_keys.emplace(dedup_key, req_id);
        ++async_->in_flight_workers;
    }

    std::shared_ptr<AsyncState> state = async_;
    std::string uri_copy(uri);
    core::JobHandle jh = jobs.dispatch(
        [state, req_id, is_proc, uri_copy = std::move(uri_copy),
         canonical_uri = std::move(canonical_uri), dedup_key,
         disk_path = std::move(disk_path), mesh_scale]() mutable {
            AsyncState::CompletedJob job{};
            job.request_id = req_id;
            job.is_texture = false;
            job.canonical_uri = std::move(canonical_uri);
            job.dedup_key = std::move(dedup_key);

            if (!state->cancelled.load(std::memory_order_acquire)) {
                auto loaded = is_proc
                    ? generate_procedural_mesh(uri_copy)
                    : load_mesh_from_disk(disk_path, mesh_scale);
                if (!loaded) {
                    job.error = loaded.error();
                } else {
                    compute_mesh_bounds(*loaded);
                    const uint64_t bytes = compute_mesh_bytes(*loaded);
                    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
                    job.mesh = std::move(*loaded);
                    job.staged_bytes = bytes;
                }
            }

            {
                std::lock_guard lock(state->mutex);
                if (!state->cancelled.load(std::memory_order_acquire)) {
                    state->completed_queue.push_back(std::move(job));
                } else {
                    job.release_staged_tracking();
                    job.mesh = MeshData{};
                }
                if (state->in_flight_workers > 0) {
                    --state->in_flight_workers;
                }
            }
            state->cv.notify_all();
        });

    {
        std::lock_guard lock(async_->mutex);
        async_->job_handles.push_back(std::move(jh));
    }
    return AsyncLoadHandle{req_id, false};
}

AsyncLoadHandle AssetRegistry::load_texture_async(core::JobSystem& jobs,
                                                  std::string_view uri,
                                                  const std::filesystem::path& base_dir,
                                                  bool srgb) {
    if (!async_) {
        async_ = std::make_shared<AsyncState>();
    }

    auto make_immediate = [&](Result<uint64_t> res) -> AsyncLoadHandle {
        std::lock_guard lock(async_->mutex);
        const uint64_t req_id = async_->next_request_id++;
        AsyncState::RequestRecord rr{};
        if (res) {
            rr.state = AsyncLoadState::Ready;
            rr.asset_id = *res;
        } else {
            rr.state = AsyncLoadState::Failed;
            rr.error = res.error();
        }
        async_->requests.emplace(req_id, std::move(rr));
        return AsyncLoadHandle{req_id, true};
    };

    if (uri.empty()) {
        return make_immediate(std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty texture URI")));
    }

    const bool is_proc = uri.starts_with("tex://");
    const bool is_uuid = uri.starts_with("asset://");
    std::string canonical_uri;
    std::filesystem::path disk_path;
    std::optional<TextureImportSettings> meta_tex_settings;

    if (is_uuid) {
        auto u = AssetUuid::parse(uri);
        if (!u) return make_immediate(std::unexpected(u.error()));
        canonical_uri = u->to_uri();
        const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
        if (auto it = tex_uri_to_id_.find(cache_key); it != tex_uri_to_id_.end()) {
            return make_immediate(it->second);
        }
        if (!asset_db_) {
            return make_immediate(std::unexpected(make_error(
                ErrorCode::NotFound, "Cannot resolve asset:// URI without AssetDatabase: " + canonical_uri)));
        }
        const AssetRecord* rec = asset_db_->find_by_uuid(*u);
        if (!rec) {
            return make_immediate(std::unexpected(make_error(
                ErrorCode::NotFound, "Asset UUID not found: " + canonical_uri)));
        }
        disk_path = rec->abs_path;
        if (rec->type == AssetType::Texture) {
            meta_tex_settings = rec->meta.texture;
        }
    } else {
        if (!is_proc) {
            if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
                const std::string_view prefix = uri.substr(0, scheme);
                if (prefix != "file") {
                    return make_immediate(std::unexpected(make_error(
                        ErrorCode::InvalidArgument, "Unsupported texture URI scheme: " + std::string(prefix))));
                }
            }
        }
        canonical_uri = canonicalize_asset_uri(uri, base_dir, "tex://");
        const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
        if (auto it = tex_uri_to_id_.find(cache_key); it != tex_uri_to_id_.end()) {
            return make_immediate(it->second);
        }
        if (!is_proc) {
            disk_path = resolve_uri_path(uri, base_dir);
            if (asset_db_) {
                if (const AssetRecord* rec = asset_db_->find_by_path(disk_path);
                    rec && rec->type == AssetType::Texture) {
                    meta_tex_settings = rec->meta.texture;
                }
            }
        }
    }

    const std::string dedup_key = "T:" + make_texture_cache_key(canonical_uri, srgb);
    uint64_t req_id = 0;
    {
        std::lock_guard lock(async_->mutex);
        if (auto it = async_->in_flight_keys.find(dedup_key); it != async_->in_flight_keys.end()) {
            return AsyncLoadHandle{it->second, true};
        }
        req_id = async_->next_request_id++;
        async_->requests.emplace(req_id, AsyncState::RequestRecord{AsyncLoadState::Pending, 0, std::nullopt});
        async_->in_flight_keys.emplace(dedup_key, req_id);
        ++async_->in_flight_workers;
    }

    std::shared_ptr<AsyncState> state = async_;
    std::string uri_copy(uri);
    core::JobHandle jh = jobs.dispatch(
        [state, req_id, is_proc, srgb, uri_copy = std::move(uri_copy),
         canonical_uri = std::move(canonical_uri), dedup_key,
         disk_path = std::move(disk_path), meta_tex_settings]() mutable {
            AsyncState::CompletedJob job{};
            job.request_id = req_id;
            job.is_texture = true;
            job.canonical_uri = std::move(canonical_uri);
            job.dedup_key = std::move(dedup_key);
            job.srgb = srgb;

            if (!state->cancelled.load(std::memory_order_acquire)) {
                auto loaded = is_proc
                    ? generate_procedural_texture(uri_copy)
                    : load_texture_from_disk(disk_path, srgb,
                                             meta_tex_settings ? &(*meta_tex_settings) : nullptr);
                if (!loaded) {
                    job.error = loaded.error();
                } else {
                    loaded->srgb = (loaded->format == TextureFormat::BC5) ? false : srgb;
                    if (loaded->mip_levels == 0) {
                        loaded->mip_levels = compute_mip_levels(loaded->width, loaded->height);
                    }
                    const uint64_t bytes = loaded->cpu_byte_size();
                    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
                    job.texture = std::move(*loaded);
                    job.staged_bytes = bytes;
                }
            }

            {
                std::lock_guard lock(state->mutex);
                if (!state->cancelled.load(std::memory_order_acquire)) {
                    state->completed_queue.push_back(std::move(job));
                } else {
                    job.release_staged_tracking();
                    job.texture = TextureData{};
                }
                if (state->in_flight_workers > 0) {
                    --state->in_flight_workers;
                }
            }
            state->cv.notify_all();
        });

    {
        std::lock_guard lock(async_->mutex);
        async_->job_handles.push_back(std::move(jh));
    }
    return AsyncLoadHandle{req_id, true};
}

uint32_t AssetRegistry::pump_async_loads() {
    if (!async_) {
        return 0;
    }

    std::vector<AsyncState::CompletedJob> batch;
    {
        std::lock_guard lock(async_->mutex);
        batch.swap(async_->completed_queue);
        // Prune finished JobHandles
        std::erase_if(async_->job_handles, [](const core::JobHandle& h) { return h.is_complete(); });
    }

    uint32_t committed = 0;
    for (AsyncState::CompletedJob& job : batch) {
        AsyncState::RequestRecord rec{};
        if (job.error) {
            rec.state = AsyncLoadState::Failed;
            rec.error = *job.error;
            job.release_staged_tracking();
        } else if (!job.is_texture) {
            const uint64_t id = compute_asset_id(job.canonical_uri);
            uint32_t prev_refs = 0;
            if (auto it = entries_.find(id); it != entries_.end()) {
                prev_refs = it->second.ref_count;
                MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
                total_tracked_bytes_ -= it->second.tracked_bytes;
                uri_to_id_.erase(it->second.uri);
                entries_.erase(it);
            }
            const uint64_t bytes = std::exchange(job.staged_bytes, 0ULL);
            total_tracked_bytes_ += bytes;
            uri_to_id_[job.canonical_uri] = id;
            entries_.emplace(id, AssetEntry{job.canonical_uri, std::move(job.mesh), bytes, prev_refs});
            rec.state = AsyncLoadState::Ready;
            rec.asset_id = id;
        } else {
            const bool eff_srgb = (job.texture.format == TextureFormat::BC5) ? false : job.srgb;
            job.texture.srgb = eff_srgb;
            std::string cache_key = make_texture_cache_key(job.canonical_uri, eff_srgb);
            const uint64_t id = compute_asset_id(cache_key);
            uint32_t prev_refs = 0;
            if (auto it = tex_entries_.find(id); it != tex_entries_.end()) {
                prev_refs = it->second.ref_count;
                MemoryTracker::record_free(MemoryTag::Assets, it->second.tracked_bytes);
                total_tracked_bytes_ -= it->second.tracked_bytes;
                tex_uri_to_id_.erase(it->second.cache_key);
                tex_entries_.erase(it);
            }
            const uint64_t bytes = std::exchange(job.staged_bytes, 0ULL);
            total_tracked_bytes_ += bytes;
            tex_uri_to_id_[cache_key] = id;
            tex_uri_to_id_[make_texture_cache_key(job.canonical_uri, job.srgb)] = id;
            tex_entries_.emplace(
                id,
                TextureEntry{job.canonical_uri, std::move(cache_key), std::move(job.texture), bytes, prev_refs});
            rec.state = AsyncLoadState::Ready;
            rec.asset_id = id;
        }

        {
            std::lock_guard lock(async_->mutex);
            async_->in_flight_keys.erase(job.dedup_key);
            async_->requests.insert_or_assign(job.request_id, std::move(rec));
        }
        ++committed;
    }

    return committed;
}

void AssetRegistry::wait_async_loads(core::JobSystem& jobs) {
    if (!async_) {
        return;
    }

    std::vector<core::JobHandle> handles;
    {
        std::lock_guard lock(async_->mutex);
        handles.swap(async_->job_handles);
    }
    for (const core::JobHandle& h : handles) {
        jobs.wait(h);
    }

    {
        std::unique_lock lock(async_->mutex);
        async_->cv.wait(lock, [&]() { return async_->in_flight_workers == 0; });
    }
    (void)pump_async_loads();
}

AsyncLoadState AssetRegistry::async_state(AsyncLoadHandle handle) const noexcept {
    if (!async_ || !handle.is_valid()) {
        return AsyncLoadState::NotFound;
    }
    std::lock_guard lock(async_->mutex);
    auto it = async_->requests.find(handle.request_id);
    return it != async_->requests.end() ? it->second.state : AsyncLoadState::NotFound;
}

Result<uint64_t> AssetRegistry::async_result(AsyncLoadHandle handle) const {
    if (!async_ || !handle.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid AsyncLoadHandle"));
    }
    std::lock_guard lock(async_->mutex);
    auto it = async_->requests.find(handle.request_id);
    if (it == async_->requests.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "AsyncLoadHandle not found"));
    }
    if (it->second.state == AsyncLoadState::Pending) {
        return std::unexpected(make_error(ErrorCode::Internal, "Async load still pending"));
    }
    if (it->second.state == AsyncLoadState::Failed) {
        return std::unexpected(it->second.error
            ? *it->second.error
            : make_error(ErrorCode::Internal, "Async load failed"));
    }
    return it->second.asset_id;
}

size_t AssetRegistry::pending_async_count() const noexcept {
    if (!async_) {
        return 0;
    }
    std::lock_guard lock(async_->mutex);
    return async_->in_flight_workers + async_->completed_queue.size();
}

void AssetRegistry::drain_async_state() noexcept {
    if (!async_) {
        return;
    }
    async_->cancelled.store(true, std::memory_order_release);
    {
        std::unique_lock lock(async_->mutex);
        async_->cv.wait(lock, [&]() { return async_->in_flight_workers == 0; });
        async_->completed_queue.clear();
        async_->job_handles.clear();
        async_->in_flight_keys.clear();
        async_->requests.clear();
    }
    async_->cancelled.store(false, std::memory_order_release);
}

// --- Unused Asset Eviction ---

EvictionReport AssetRegistry::evict_unused(
    const std::unordered_set<uint64_t>& keep_mesh_ids,
    const std::unordered_set<uint64_t>& keep_texture_ids) noexcept {
    EvictionReport report{};

    for (auto it = entries_.begin(); it != entries_.end();) {
        const uint64_t id = it->first;
        if (it->second.ref_count == 0 && !keep_mesh_ids.contains(id)) {
            const uint64_t freed = it->second.tracked_bytes;
            MemoryTracker::record_free(MemoryTag::Assets, freed);
            total_tracked_bytes_ -= freed;
            uri_to_id_.erase(it->second.uri);
            it = entries_.erase(it);
            ++report.evicted_meshes;
            report.freed_bytes += freed;
        } else {
            ++it;
        }
    }

    for (auto it = tex_entries_.begin(); it != tex_entries_.end();) {
        const uint64_t id = it->first;
        if (it->second.ref_count == 0 && !keep_texture_ids.contains(id)) {
            const uint64_t freed = it->second.tracked_bytes;
            MemoryTracker::record_free(MemoryTag::Assets, freed);
            total_tracked_bytes_ -= freed;
            for (auto uit = tex_uri_to_id_.begin(); uit != tex_uri_to_id_.end();) {
                if (uit->second == id) {
                    uit = tex_uri_to_id_.erase(uit);
                } else {
                    ++uit;
                }
            }
            it = tex_entries_.erase(it);
            ++report.evicted_textures;
            report.freed_bytes += freed;
        } else {
            ++it;
        }
    }

    return report;
}

void AssetRegistry::clear() noexcept {
    drain_async_state();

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
