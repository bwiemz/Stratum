#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>

namespace stratum::assets {

namespace {

uint64_t compute_mesh_bytes(const MeshData& mesh) noexcept {
    return static_cast<uint64_t>(mesh.vertices.size()) * sizeof(PackedVertex) +
           static_cast<uint64_t>(mesh.indices.size()) * sizeof(uint32_t);
}

uint64_t estimate_mesh_gpu_bytes(const MeshData& mesh) noexcept {
    return compute_mesh_bytes(mesh);
}

uint64_t estimate_texture_gpu_bytes(const TextureData& texture) noexcept {
    if (texture.is_block_compressed()) {
        return static_cast<uint64_t>(texture.compressed_data.size());
    }
    if (!texture.compressed_data.empty() && !texture.mips.empty()) {
        return static_cast<uint64_t>(texture.compressed_data.size());
    }
    if (texture.width == 0u || texture.height == 0u) {
        return texture.cpu_byte_size();
    }
    const uint32_t mips = std::max(1u, texture.mip_levels);
    uint64_t total = 0ULL;
    uint32_t mw = texture.width;
    uint32_t mh = texture.height;
    for (uint32_t m = 0u; m < mips; ++m) {
        total += static_cast<uint64_t>(mw) * static_cast<uint64_t>(mh) * 4ULL;
        mw = std::max(1u, mw / 2u);
        mh = std::max(1u, mh / 2u);
    }
    return std::max(total, texture.cpu_byte_size());
}

bool is_restreamable_uri(std::string_view uri, AssetKind kind) noexcept {
    if (uri.empty()) return false;
    if (kind == AssetKind::Mesh && uri.starts_with("proc://")) return true;
    if (kind == AssetKind::Texture && uri.starts_with("tex://")) return true;
    if (uri.starts_with("asset://")) return true;
    if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
        if (uri.substr(0, scheme) != "file") {
            return false;
        }
    }
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::error_code ec;
    return std::filesystem::exists(std::filesystem::path(raw), ec) && !ec;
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
        uint64_t planned_asset_id = 0;
        bool is_texture = false;
        std::string canonical_uri;
        std::string dedup_key;
        std::filesystem::path base_dir;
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
              planned_asset_id(other.planned_asset_id),
              is_texture(other.is_texture),
              canonical_uri(std::move(other.canonical_uri)),
              dedup_key(std::move(other.dedup_key)),
              base_dir(std::move(other.base_dir)),
              srgb(other.srgb),
              error(std::move(other.error)),
              mesh(std::move(other.mesh)),
              texture(std::move(other.texture)),
              staged_bytes(std::exchange(other.staged_bytes, 0ULL)) {}
        CompletedJob& operator=(CompletedJob&& other) noexcept {
            if (this != &other) {
                release_staged_tracking();
                request_id = other.request_id;
                planned_asset_id = other.planned_asset_id;
                is_texture = other.is_texture;
                canonical_uri = std::move(other.canonical_uri);
                dedup_key = std::move(other.dedup_key);
                base_dir = std::move(other.base_dir);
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

    struct PendingDispatch {
        uint64_t request_id = 0;
        uint64_t planned_asset_id = 0;
        bool is_texture = false;
        bool is_proc = false;
        bool srgb = true;
        float mesh_scale = 1.0f;
        std::string uri;
        std::string canonical_uri;
        std::string dedup_key;
        std::filesystem::path base_dir;
        std::filesystem::path disk_path;
        std::optional<TextureImportSettings> meta_tex_settings;
        core::JobSystem* jobs = nullptr;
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
    std::deque<PendingDispatch> pending_dispatches;
    std::vector<core::JobHandle> job_handles;
    std::vector<CompletedJob> completed_queue;
};

AssetRegistry::AssetRegistry()
    : residency_(std::make_shared<AssetResidencyManager>()),
      async_(std::make_shared<AsyncState>()) {}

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
      residency_(std::move(other.residency_)),
      async_(std::move(other.async_)) {
    other.residency_ = std::make_shared<AssetResidencyManager>();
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
        residency_ = std::move(other.residency_);
        async_ = std::move(other.async_);
        other.residency_ = std::make_shared<AssetResidencyManager>();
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

    AssetSourceDesc src{};
    src.kind = AssetKind::Mesh;
    src.uri = canonical_uri;
    src.base_dir = base_dir;
    src.srgb = true;
    src.restreamable = true;
    return register_mesh_internal(canonical_uri, std::move(*loaded), &src);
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
    AssetSourceDesc src{};
    src.kind = AssetKind::Mesh;
    src.uri = canonical_uri;
    src.base_dir = base_dir;
    src.srgb = true;
    src.restreamable = true;
    return register_mesh_internal(canonical_uri, std::move(*loaded), &src);
}

uint64_t AssetRegistry::register_mesh_internal(std::string_view uri,
                                               MeshData mesh,
                                               const AssetSourceDesc* source) {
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
    const uint64_t gpu_bytes = estimate_mesh_gpu_bytes(mesh);
    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
    total_tracked_bytes_ += bytes;

    std::string uri_str(uri);
    uri_to_id_[uri_str] = id;
    entries_.emplace(id, AssetEntry{uri_str, std::move(mesh), bytes, prev_refs});

    if (residency_) {
        if (source != nullptr) {
            residency_->on_resident(id, AssetKind::Mesh, bytes, gpu_bytes, source);
        } else {
            AssetSourceDesc inferred{};
            inferred.kind = AssetKind::Mesh;
            inferred.uri = uri_str;
            inferred.srgb = true;
            inferred.restreamable = is_restreamable_uri(uri_str, AssetKind::Mesh);
            residency_->on_resident(id, AssetKind::Mesh, bytes, gpu_bytes, &inferred);
        }
    }
    return id;
}

uint64_t AssetRegistry::register_mesh(std::string_view uri, MeshData mesh) {
    return register_mesh_internal(uri, std::move(mesh), nullptr);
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
    if (residency_) {
        residency_->on_unloaded(id, AssetKind::Mesh);
    }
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
    AssetSourceDesc src{};
    src.kind = AssetKind::Texture;
    src.uri = canonical_uri;
    src.base_dir = base_dir;
    src.srgb = loaded->srgb;
    src.restreamable = true;
    const uint64_t id = register_texture_internal(canonical_uri, std::move(*loaded), &src);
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
    AssetSourceDesc src{};
    src.kind = AssetKind::Texture;
    src.uri = canonical_uri;
    src.base_dir = base_dir;
    src.srgb = loaded->srgb;
    src.restreamable = true;
    const uint64_t id = register_texture_internal(canonical_uri, std::move(*loaded), &src);
    const std::string requested_key = make_texture_cache_key(canonical_uri, srgb);
    tex_uri_to_id_[requested_key] = id;
    return id;
}

uint64_t AssetRegistry::register_texture_internal(std::string_view uri,
                                                  TextureData texture,
                                                  const AssetSourceDesc* source) {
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
    const uint64_t gpu_bytes = estimate_texture_gpu_bytes(texture);
    const bool eff_srgb = texture.srgb;
    MemoryTracker::record_alloc(MemoryTag::Assets, bytes);
    total_tracked_bytes_ += bytes;

    std::string uri_str(uri);
    tex_uri_to_id_[cache_key] = id;
    tex_entries_.emplace(
        id,
        TextureEntry{uri_str, std::move(cache_key), std::move(texture), bytes, prev_refs});

    if (residency_) {
        if (source != nullptr) {
            residency_->on_resident(id, AssetKind::Texture, bytes, gpu_bytes, source);
        } else {
            AssetSourceDesc inferred{};
            inferred.kind = AssetKind::Texture;
            inferred.uri = uri_str;
            inferred.srgb = eff_srgb;
            inferred.restreamable = is_restreamable_uri(uri_str, AssetKind::Texture);
            residency_->on_resident(id, AssetKind::Texture, bytes, gpu_bytes, &inferred);
        }
    }
    return id;
}

uint64_t AssetRegistry::register_texture(std::string_view uri, TextureData texture) {
    return register_texture_internal(uri, std::move(texture), nullptr);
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
    if (residency_) {
        residency_->on_unloaded(id, AssetKind::Texture);
    }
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
    const uint64_t planned_id = compute_asset_id(canonical_uri);
    uint64_t req_id = 0;
    {
        std::lock_guard lock(async_->mutex);
        if (auto it = async_->in_flight_keys.find(dedup_key); it != async_->in_flight_keys.end()) {
            return AsyncLoadHandle{it->second, false};
        }
        req_id = async_->next_request_id++;
        async_->requests.emplace(req_id, AsyncState::RequestRecord{AsyncLoadState::Pending, 0, std::nullopt});
        async_->in_flight_keys.emplace(dedup_key, req_id);

        AsyncState::PendingDispatch pd{};
        pd.request_id = req_id;
        pd.planned_asset_id = planned_id;
        pd.is_texture = false;
        pd.is_proc = is_proc;
        pd.srgb = true;
        pd.mesh_scale = mesh_scale;
        pd.uri = std::string(uri);
        pd.canonical_uri = canonical_uri;
        pd.dedup_key = dedup_key;
        pd.base_dir = base_dir;
        pd.disk_path = std::move(disk_path);
        pd.jobs = &jobs;
        async_->pending_dispatches.push_back(std::move(pd));
    }

    if (residency_) {
        AssetSourceDesc src{};
        src.kind = AssetKind::Mesh;
        src.uri = canonical_uri;
        src.base_dir = base_dir;
        src.srgb = true;
        src.restreamable = true;
        residency_->on_queued(planned_id, AssetKind::Mesh, &src);
    }

    dispatch_queued_async_loads(&jobs);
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

    const std::string cache_key = make_texture_cache_key(canonical_uri, srgb);
    const std::string dedup_key = "T:" + cache_key;
    const uint64_t planned_id = compute_asset_id(cache_key);
    uint64_t req_id = 0;
    {
        std::lock_guard lock(async_->mutex);
        if (auto it = async_->in_flight_keys.find(dedup_key); it != async_->in_flight_keys.end()) {
            return AsyncLoadHandle{it->second, true};
        }
        req_id = async_->next_request_id++;
        async_->requests.emplace(req_id, AsyncState::RequestRecord{AsyncLoadState::Pending, 0, std::nullopt});
        async_->in_flight_keys.emplace(dedup_key, req_id);

        AsyncState::PendingDispatch pd{};
        pd.request_id = req_id;
        pd.planned_asset_id = planned_id;
        pd.is_texture = true;
        pd.is_proc = is_proc;
        pd.srgb = srgb;
        pd.uri = std::string(uri);
        pd.canonical_uri = canonical_uri;
        pd.dedup_key = dedup_key;
        pd.base_dir = base_dir;
        pd.disk_path = std::move(disk_path);
        pd.meta_tex_settings = meta_tex_settings;
        pd.jobs = &jobs;
        async_->pending_dispatches.push_back(std::move(pd));
    }

    if (residency_) {
        AssetSourceDesc src{};
        src.kind = AssetKind::Texture;
        src.uri = canonical_uri;
        src.base_dir = base_dir;
        src.srgb = srgb;
        src.restreamable = true;
        residency_->on_queued(planned_id, AssetKind::Texture, &src);
    }

    dispatch_queued_async_loads(&jobs);
    return AsyncLoadHandle{req_id, true};
}

void AssetRegistry::dispatch_queued_async_loads(core::JobSystem* fallback_jobs) {
    if (!async_) {
        return;
    }
    const uint32_t max_in_flight = residency_ ? residency_->budget().max_async_loads_in_flight : 0u;
    std::vector<AsyncState::PendingDispatch> to_launch;

    {
        std::lock_guard lock(async_->mutex);
        if (async_->cancelled.load(std::memory_order_acquire)) {
            return;
        }
        while (!async_->pending_dispatches.empty()) {
            const size_t active_uncommitted =
                static_cast<size_t>(async_->in_flight_workers) + async_->completed_queue.size();
            if (max_in_flight > 0u && active_uncommitted >= static_cast<size_t>(max_in_flight)) {
                break;
            }
            AsyncState::PendingDispatch pd = std::move(async_->pending_dispatches.front());
            async_->pending_dispatches.pop_front();
            if (pd.jobs == nullptr) {
                pd.jobs = fallback_jobs;
            }
            if (pd.jobs == nullptr) {
                async_->pending_dispatches.push_front(std::move(pd));
                break;
            }
            ++async_->in_flight_workers;
            to_launch.push_back(std::move(pd));
        }
    }

    std::shared_ptr<AsyncState> state = async_;
    for (AsyncState::PendingDispatch& pd : to_launch) {
        if (residency_) {
            residency_->on_streaming(
                pd.planned_asset_id,
                pd.is_texture ? AssetKind::Texture : AssetKind::Mesh);
        }
        core::JobSystem* target_jobs = pd.jobs;
        core::JobHandle jh{};
        if (!pd.is_texture) {
            jh = target_jobs->dispatch(
                [state,
                 req_id = pd.request_id,
                 planned_id = pd.planned_asset_id,
                 is_proc = pd.is_proc,
                 uri_cap = std::move(pd.uri),
                 canon_cap = std::move(pd.canonical_uri),
                 dedup_key = std::move(pd.dedup_key),
                 base_cap = std::move(pd.base_dir),
                 disk_cap = std::move(pd.disk_path),
                 mesh_scale = pd.mesh_scale]() mutable {
                    AsyncState::CompletedJob job{};
                    job.request_id = req_id;
                    job.planned_asset_id = planned_id;
                    job.is_texture = false;
                    job.canonical_uri = std::move(canon_cap);
                    job.dedup_key = std::move(dedup_key);
                    job.base_dir = std::move(base_cap);

                    if (!state->cancelled.load(std::memory_order_acquire)) {
                        auto loaded = is_proc
                            ? generate_procedural_mesh(uri_cap)
                            : load_mesh_from_disk(disk_cap, mesh_scale);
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
        } else {
            jh = target_jobs->dispatch(
                [state,
                 req_id = pd.request_id,
                 planned_id = pd.planned_asset_id,
                 is_proc = pd.is_proc,
                 srgb = pd.srgb,
                 uri_cap = std::move(pd.uri),
                 canon_cap = std::move(pd.canonical_uri),
                 dedup_key = std::move(pd.dedup_key),
                 base_cap = std::move(pd.base_dir),
                 disk_cap = std::move(pd.disk_path),
                 meta_tex_settings = std::move(pd.meta_tex_settings)]() mutable {
                    AsyncState::CompletedJob job{};
                    job.request_id = req_id;
                    job.planned_asset_id = planned_id;
                    job.is_texture = true;
                    job.canonical_uri = std::move(canon_cap);
                    job.dedup_key = std::move(dedup_key);
                    job.base_dir = std::move(base_cap);
                    job.srgb = srgb;

                    if (!state->cancelled.load(std::memory_order_acquire)) {
                        auto loaded = is_proc
                            ? generate_procedural_texture(uri_cap)
                            : load_texture_from_disk(disk_cap, srgb,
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
        }

        {
            std::lock_guard lock(async_->mutex);
            async_->job_handles.push_back(std::move(jh));
        }
    }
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
            if (residency_) {
                residency_->on_load_failed(
                    job.planned_asset_id,
                    job.is_texture ? AssetKind::Texture : AssetKind::Mesh);
            }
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
            const uint64_t gpu_bytes = estimate_mesh_gpu_bytes(job.mesh);
            total_tracked_bytes_ += bytes;
            uri_to_id_[job.canonical_uri] = id;
            entries_.emplace(id, AssetEntry{job.canonical_uri, std::move(job.mesh), bytes, prev_refs});
            if (residency_) {
                AssetSourceDesc src{};
                src.kind = AssetKind::Mesh;
                src.uri = job.canonical_uri;
                src.base_dir = job.base_dir;
                src.srgb = true;
                src.restreamable = true;
                residency_->on_resident(id, AssetKind::Mesh, bytes, gpu_bytes, &src);
            }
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
            const uint64_t gpu_bytes = estimate_texture_gpu_bytes(job.texture);
            total_tracked_bytes_ += bytes;
            tex_uri_to_id_[cache_key] = id;
            tex_uri_to_id_[make_texture_cache_key(job.canonical_uri, job.srgb)] = id;
            tex_entries_.emplace(
                id,
                TextureEntry{job.canonical_uri, std::move(cache_key), std::move(job.texture), bytes, prev_refs});
            if (residency_) {
                if (job.planned_asset_id != id) {
                    residency_->on_load_failed(job.planned_asset_id, AssetKind::Texture);
                }
                AssetSourceDesc src{};
                src.kind = AssetKind::Texture;
                src.uri = job.canonical_uri;
                src.base_dir = job.base_dir;
                src.srgb = eff_srgb;
                src.restreamable = true;
                residency_->on_resident(id, AssetKind::Texture, bytes, gpu_bytes, &src);
            }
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

    dispatch_queued_async_loads(nullptr);
    return committed;
}

void AssetRegistry::wait_async_loads(core::JobSystem& jobs) {
    if (!async_) {
        return;
    }

    while (true) {
        dispatch_queued_async_loads(&jobs);

        std::vector<core::JobHandle> handles;
        bool has_pending = false;
        {
            std::lock_guard lock(async_->mutex);
            handles.swap(async_->job_handles);
            has_pending = !handles.empty() || async_->in_flight_workers > 0u ||
                          !async_->pending_dispatches.empty() || !async_->completed_queue.empty();
        }
        if (!has_pending) {
            break;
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
    return async_->in_flight_workers + async_->pending_dispatches.size() + async_->completed_queue.size();
}

void AssetRegistry::drain_async_state() noexcept {
    if (!async_) {
        return;
    }
    async_->cancelled.store(true, std::memory_order_release);
    {
        std::unique_lock lock(async_->mutex);
        async_->pending_dispatches.clear();
        async_->cv.wait(lock, [&]() { return async_->in_flight_workers == 0; });
        async_->completed_queue.clear();
        async_->job_handles.clear();
        async_->in_flight_keys.clear();
        async_->requests.clear();
    }
    async_->cancelled.store(false, std::memory_order_release);
}

// --- Unused Asset Eviction & Rank 13 Residency Management ---

EvictionReport AssetRegistry::evict_unused(
    const std::unordered_set<uint64_t>& keep_mesh_ids,
    const std::unordered_set<uint64_t>& keep_texture_ids) noexcept {
    EvictionReport report{};
    const uint64_t frame = residency_ ? residency_->current_frame() : 0ULL;

    for (auto it = entries_.begin(); it != entries_.end();) {
        const uint64_t id = it->first;
        const bool pinned = residency_ && residency_->is_pinned(id, AssetKind::Mesh);
        if (it->second.ref_count == 0 && !pinned && !keep_mesh_ids.contains(id)) {
            const uint64_t freed = it->second.tracked_bytes;
            MemoryTracker::record_free(MemoryTag::Assets, freed);
            total_tracked_bytes_ -= freed;
            uri_to_id_.erase(it->second.uri);
            it = entries_.erase(it);
            if (residency_) {
                residency_->on_evicted(id, AssetKind::Mesh, frame);
            }
            ++report.evicted_meshes;
            report.freed_bytes += freed;
        } else {
            ++it;
        }
    }

    for (auto it = tex_entries_.begin(); it != tex_entries_.end();) {
        const uint64_t id = it->first;
        const bool pinned = residency_ && residency_->is_pinned(id, AssetKind::Texture);
        if (it->second.ref_count == 0 && !pinned && !keep_texture_ids.contains(id)) {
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
            if (residency_) {
                residency_->on_evicted(id, AssetKind::Texture, frame);
            }
            ++report.evicted_textures;
            report.freed_bytes += freed;
        } else {
            ++it;
        }
    }

    return report;
}

void AssetRegistry::set_residency_budget(const ResidencyBudgetConfig& config) noexcept {
    if (residency_) {
        residency_->set_budget(config);
    }
}

ResidencyBudgetConfig AssetRegistry::residency_budget() const noexcept {
    return residency_ ? residency_->budget() : ResidencyBudgetConfig{};
}

void AssetRegistry::set_residency_frame(uint64_t frame) noexcept {
    if (residency_) {
        residency_->set_current_frame(frame);
    }
}

void AssetRegistry::pin_asset(uint64_t id, std::optional<AssetKind> kind) {
    if (residency_) {
        residency_->pin(id, kind);
    }
}

void AssetRegistry::unpin_asset(uint64_t id, std::optional<AssetKind> kind) {
    if (residency_) {
        residency_->unpin(id, kind);
    }
}

bool AssetRegistry::is_asset_pinned(uint64_t id, std::optional<AssetKind> kind) const noexcept {
    return residency_ ? residency_->is_pinned(id, kind) : false;
}

void AssetRegistry::touch_asset(uint64_t id,
                                uint64_t frame,
                                float priority,
                                float distance,
                                bool visible,
                                std::optional<AssetKind> kind) {
    if (residency_) {
        residency_->touch(id, frame, priority, distance, visible, kind);
    }
}

void AssetRegistry::set_asset_gpu_bytes(uint64_t id, AssetKind kind, uint64_t gpu_bytes) {
    if (residency_) {
        residency_->set_gpu_bytes(id, kind, gpu_bytes);
    }
}

ResidencyEnforceResult AssetRegistry::enforce_residency_budget(
    uint64_t frame,
    const std::unordered_set<uint64_t>& active_mesh_refs,
    const std::unordered_set<uint64_t>& active_texture_refs,
    const ResidencyEvictCallback& on_evict_cb) {
    ResidencyEnforceResult result{};
    if (!residency_) {
        return result;
    }

    residency_->set_current_frame(frame);
    ResidencyActiveRefs refs{};
    refs.mesh_ids = &active_mesh_refs;
    refs.texture_ids = &active_texture_refs;

    auto ref_count_fn = [this](uint64_t id, AssetKind kind) noexcept -> uint32_t {
        return (kind == AssetKind::Mesh) ? mesh_ref_count(id) : texture_ref_count(id);
    };

    const std::vector<ResidencyEvictionCandidate> candidates =
        residency_->plan_evictions(frame, refs, ref_count_fn);

    for (const ResidencyEvictionCandidate& cand : candidates) {
        if (cand.kind == AssetKind::Mesh) {
            auto it = entries_.find(cand.asset_id);
            if (it == entries_.end()) {
                continue;
            }
            if (it->second.ref_count > 0u || residency_->is_pinned(cand.asset_id, AssetKind::Mesh) ||
                active_mesh_refs.contains(cand.asset_id)) {
                continue;
            }
            residency_->on_evicting(cand.asset_id, AssetKind::Mesh);
            const uint64_t freed_cpu = it->second.tracked_bytes;
            MemoryTracker::record_free(MemoryTag::Assets, freed_cpu);
            total_tracked_bytes_ -= freed_cpu;
            uri_to_id_.erase(it->second.uri);
            entries_.erase(it);
            residency_->on_evicted(cand.asset_id, AssetKind::Mesh, frame);
            ++result.evicted_meshes;
            result.freed_cpu_bytes += freed_cpu;
            result.freed_gpu_bytes += cand.gpu_bytes;
            if (on_evict_cb) {
                on_evict_cb(cand.asset_id, AssetKind::Mesh);
            }
        } else {
            auto it = tex_entries_.find(cand.asset_id);
            if (it == tex_entries_.end()) {
                continue;
            }
            if (it->second.ref_count > 0u || residency_->is_pinned(cand.asset_id, AssetKind::Texture) ||
                active_texture_refs.contains(cand.asset_id)) {
                continue;
            }
            residency_->on_evicting(cand.asset_id, AssetKind::Texture);
            const uint64_t freed_cpu = it->second.tracked_bytes;
            MemoryTracker::record_free(MemoryTag::Assets, freed_cpu);
            total_tracked_bytes_ -= freed_cpu;
            for (auto uit = tex_uri_to_id_.begin(); uit != tex_uri_to_id_.end();) {
                if (uit->second == cand.asset_id) {
                    uit = tex_uri_to_id_.erase(uit);
                } else {
                    ++uit;
                }
            }
            tex_entries_.erase(it);
            residency_->on_evicted(cand.asset_id, AssetKind::Texture, frame);
            ++result.evicted_textures;
            result.freed_cpu_bytes += freed_cpu;
            result.freed_gpu_bytes += cand.gpu_bytes;
            if (on_evict_cb) {
                on_evict_cb(cand.asset_id, AssetKind::Texture);
            }
        }
    }

    residency_->finalize_enforce(frame, &result.over_soft_budget_after, &result.over_hard_budget_after);
    return result;
}

ResidencyEnforceResult AssetRegistry::enforce_residency_budget(
    uint64_t frame,
    const std::unordered_set<uint64_t>& active_refs,
    const ResidencyEvictCallback& on_evict_cb) {
    return enforce_residency_budget(frame, active_refs, active_refs, on_evict_cb);
}

Result<uint64_t> AssetRegistry::ensure_mesh_resident(uint64_t id) {
    if (id == 0ULL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid mesh asset ID 0"));
    }
    if (entries_.contains(id)) {
        return id;
    }
    if (!residency_) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Mesh asset not resident"));
    }
    const auto src = residency_->source_desc(id, AssetKind::Mesh);
    if (!src || !src->restreamable || src->uri.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Evicted mesh asset has no restreamable source descriptor"));
    }
    return load_mesh(src->uri, src->base_dir);
}

Result<uint64_t> AssetRegistry::ensure_texture_resident(uint64_t id) {
    if (id == 0ULL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid texture asset ID 0"));
    }
    if (tex_entries_.contains(id)) {
        return id;
    }
    if (!residency_) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Texture asset not resident"));
    }
    const auto src = residency_->source_desc(id, AssetKind::Texture);
    if (!src || !src->restreamable || src->uri.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Evicted texture asset has no restreamable source descriptor"));
    }
    return load_texture(src->uri, src->base_dir, src->srgb);
}

ResidencyStats AssetRegistry::residency_stats() const noexcept {
    return residency_ ? residency_->stats() : ResidencyStats{};
}

std::optional<ResidencyRecord> AssetRegistry::residency_record(uint64_t id, AssetKind kind) const {
    return residency_ ? residency_->record(id, kind) : std::nullopt;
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
    if (residency_) {
        residency_->clear();
    }
}

} // namespace stratum::assets
