#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/core/os.hpp"
#include "stratum/assets/gltf_scene.hpp"

#include <algorithm>
#include <cctype>
#include <deque>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace stratum::assets {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::filesystem::path canonical_or_abs(const std::filesystem::path& p) {
    std::error_code ec;
    const std::filesystem::path c = std::filesystem::weakly_canonical(p, ec);
    if (!ec) return c;
    const std::filesystem::path a = std::filesystem::absolute(p, ec);
    if (!ec) return a.lexically_normal();
    return p.lexically_normal();
}

Result<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Unable to read file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool is_virtual_uri(std::string_view uri) noexcept {
    return uri.starts_with("proc://") ||
           uri.starts_with("tex://") ||
           uri.starts_with("audio://") ||
           uri.starts_with("data:");
}

// Lightweight extractor for glTF 2.0 / GLB JSON: finds external buffer/image URIs and detects "skins".
void inspect_gltf_file(const std::filesystem::path& gltf_path,
                       bool& out_has_skins,
                       std::vector<std::string>& out_deps) {
    out_has_skins = false;
    auto text_res = read_text_file(gltf_path);
    if (!text_res) {
        return;
    }
    std::string_view src(*text_res);
    if (text_res->size() >= 20u) {
        const auto bytes = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(text_res->data()), text_res->size());
        if (auto chunks = unpack_glb(bytes)) {
            src = chunks->json;
        }
    }

    // Detect "skins": [ ... ] with at least one object
    if (const size_t sp = src.find("\"skins\""); sp != std::string_view::npos) {
        const size_t lb = src.find('[', sp);
        const size_t rb = (lb != std::string_view::npos) ? src.find(']', lb) : std::string_view::npos;
        if (lb != std::string_view::npos && rb != std::string_view::npos) {
            for (size_t i = lb + 1; i < rb; ++i) {
                if (src[i] == '{') {
                    out_has_skins = true;
                    break;
                }
            }
        }
    }

    // Extract every `"uri": "..."` field (used by buffers[] and images[])
    size_t pos = 0;
    while ((pos = src.find("\"uri\"", pos)) != std::string_view::npos) {
        pos += 5;
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) {
            ++pos;
        }
        if (pos >= src.size() || src[pos] != ':') continue;
        ++pos;
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) {
            ++pos;
        }
        if (pos >= src.size() || src[pos] != '"') continue;
        ++pos;
        std::string val;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\' && pos + 1 < src.size()) {
                ++pos;
            }
            val.push_back(src[pos++]);
        }
        if (!val.empty() && !is_virtual_uri(val)) {
            out_deps.push_back(std::move(val));
        }
    }
}

// Built-in lightweight `.stscene` / `.stprefab` dependency scanner (works even without stratum_scene).
std::vector<std::string> extract_stscene_deps_builtin(const std::filesystem::path& scene_path) {
    std::vector<std::string> deps;
    auto text_res = read_text_file(scene_path);
    if (!text_res) {
        return deps;
    }
    const std::string& src = *text_res;
    static constexpr std::string_view kKeys[] = {
        "mesh", "albedo_tex", "normal_tex", "orm_tex", "emissive_tex", "uri", "prefab", "base",
        "material_graph", "anim_graph", "behavior_tree", "texture", "texture_uri", "vfx_uri",
        "clip", "clip_uri", "intro_sequence", "intro_sequence_uri"
    };

    size_t i = 0;
    while (i < src.size()) {
        // Skip line comments (# or //)
        if (src[i] == '#' || (src[i] == '/' && i + 1 < src.size() && src[i + 1] == '/')) {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        // Skip string literals not preceded by a key
        if (src[i] == '"') {
            ++i;
            while (i < src.size() && src[i] != '"') {
                if (src[i] == '\\' && i + 1 < src.size()) ++i;
                ++i;
            }
            if (i < src.size()) ++i;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(src[i])) || src[i] == '_') {
            const size_t start = i;
            while (i < src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) {
                ++i;
            }
            const std::string_view ident(src.data() + start, i - start);
            bool match = false;
            for (std::string_view k : kKeys) {
                if (ident == k) {
                    match = true;
                    break;
                }
            }
            if (!match) continue;

            size_t j = i;
            while (j < src.size() && std::isspace(static_cast<unsigned char>(src[j]))) ++j;
            if (j >= src.size() || src[j] != ':') continue;
            ++j;
            while (j < src.size() && std::isspace(static_cast<unsigned char>(src[j]))) ++j;
            if (j >= src.size() || src[j] != '"') continue;
            ++j;
            std::string val;
            while (j < src.size() && src[j] != '"') {
                if (src[j] == '\\' && j + 1 < src.size()) ++j;
                val.push_back(src[j++]);
            }
            if (j < src.size()) ++j;
            i = j;

            if (!val.empty() && !is_virtual_uri(val)) {
                deps.push_back(std::move(val));
            }
            continue;
        }
        ++i;
    }
    return deps;
}

bool should_skip_directory(const std::filesystem::path& dir_path) noexcept {
    const std::string s = dir_path.filename().string();
    if (s.empty()) return false;
    if (s[0] == '.') return true; // skips .git, .stratum_cache, etc.
    if (s == "CMakeFiles") return true;
    std::error_code ec;
    // Skip CMake build directories
    if (std::filesystem::is_regular_file(dir_path / "CMakeCache.txt", ec)) {
        return true;
    }
    // Skip packaged standalone bundle output directories (manifest.json + main.stscene)
    if (std::filesystem::is_regular_file(dir_path / "manifest.json", ec) &&
        std::filesystem::is_regular_file(dir_path / "main.stscene", ec)) {
        return true;
    }
    return false;
}

} // namespace

std::string CustomAssetImporterRegistry::normalize_ext(std::string_view extension) {
    if (extension.empty()) {
        return {};
    }
    std::string out;
    out.reserve(extension.size() + 1u);
    if (extension.front() != '.') {
        out.push_back('.');
    }
    for (char c : extension) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool CustomAssetImporterRegistry::register_importer(std::string_view extension,
                                                    CustomAssetImportCallback fn) {
    const std::string key = normalize_ext(extension);
    if (key.size() <= 1u || !fn) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    importers_.insert_or_assign(key, std::move(fn));
    return true;
}

bool CustomAssetImporterRegistry::unregister_importer(std::string_view extension) {
    const std::string key = normalize_ext(extension);
    if (key.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return importers_.erase(key) > 0u;
}

bool CustomAssetImporterRegistry::has_importer(std::string_view extension) const {
    const std::string key = normalize_ext(extension);
    if (key.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return importers_.find(key) != importers_.end();
}

std::optional<CustomAssetImportCallback> CustomAssetImporterRegistry::find(
    std::string_view extension) const {
    const std::string key = normalize_ext(extension);
    if (key.empty()) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = importers_.find(key);
    if (it == importers_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<std::string> CustomAssetImporterRegistry::registered_extensions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(importers_.size());
    for (const auto& [ext, fn] : importers_) {
        (void)fn;
        out.push_back(ext);
    }
    return out;
}

void CustomAssetImporterRegistry::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    importers_.clear();
}

size_t CustomAssetImporterRegistry::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return importers_.size();
}

CustomAssetImporterRegistry& global_custom_asset_importers() {
    static CustomAssetImporterRegistry instance;
    return instance;
}

void AssetDatabase::set_scene_dependency_extractor(SceneDepExtractor fn) {
    scene_extractor_ = std::move(fn);
}

void AssetDatabase::set_prefab_dependency_extractor(SceneDepExtractor fn) {
    prefab_extractor_ = std::move(fn);
}

void AssetDatabase::set_material_dependency_extractor(SceneDepExtractor fn) {
    material_extractor_ = std::move(fn);
}

void AssetDatabase::clear() noexcept {
    project_root_.clear();
    records_.clear();
    rel_path_to_uuid_.clear();
    abs_path_to_uuid_.clear();
}

std::string AssetDatabase::normalize_rel_path(const std::filesystem::path& abs_path) const {
    std::error_code ec;
    const std::filesystem::path rel = std::filesystem::relative(abs_path, project_root_, ec);
    if (!ec && !rel.empty()) {
        return rel.generic_string();
    }
    return abs_path.filename().generic_string();
}

Status AssetDatabase::scan(const std::filesystem::path& project_root,
                           bool create_missing_meta,
                           const std::vector<std::filesystem::path>& exclude_dirs) {
    std::error_code ec;
    if (!std::filesystem::exists(project_root, ec) || !std::filesystem::is_directory(project_root, ec)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "AssetDatabase::scan root directory not found: " + project_root.string()));
    }

    records_.clear();
    rel_path_to_uuid_.clear();
    abs_path_to_uuid_.clear();
    project_root_ = canonical_or_abs(project_root);

    std::unordered_set<std::string> excluded_abs;
    excluded_abs.reserve(exclude_dirs.size());
    for (const std::filesystem::path& ex : exclude_dirs) {
        if (!ex.empty()) {
            excluded_abs.insert(canonical_or_abs(ex).generic_string());
        }
    }

    // 1. Collect all recognized asset files AND any orphaned `.stmeta` sidecars whose base file moved
    struct OrphanMeta {
        std::filesystem::path meta_path;
        AssetMeta meta;
        bool adopted = false;
    };
    std::vector<OrphanMeta> orphan_metas;
    std::vector<std::filesystem::path> asset_files;

    std::filesystem::recursive_directory_iterator it(
        project_root_,
        std::filesystem::directory_options::skip_permission_denied,
        ec);
    std::filesystem::recursive_directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const auto& entry = *it;
        if (entry.is_directory(ec)) {
            const std::filesystem::path dir_abs = canonical_or_abs(entry.path());
            if (should_skip_directory(entry.path()) ||
                excluded_abs.contains(dir_abs.generic_string())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }

        const std::filesystem::path abs_p = canonical_or_abs(entry.path());
        const std::string ext = to_lower_ascii(abs_p.extension().string());
        if (ext == ".stmeta") {
            std::filesystem::path base_p = abs_p;
            base_p.replace_extension(); // strips ".stmeta"
            if (!std::filesystem::exists(base_p, ec)) {
                if (auto loaded = load_asset_meta(abs_p)) {
                    orphan_metas.push_back(OrphanMeta{abs_p, std::move(*loaded), false});
                }
            }
            continue;
        }

        if (infer_asset_type_from_path(abs_p) != AssetType::Unknown ||
            global_custom_asset_importers().has_importer(ext)) {
            asset_files.push_back(abs_p);
        }
    }

    std::sort(asset_files.begin(), asset_files.end());

    // 2. Load existing .stmeta, adopt orphaned .stmeta on content-hash match (file moved without .stmeta),
    //    or create a fresh .stmeta with a new persistent UUID.
    for (const std::filesystem::path& abs_p : asset_files) {
        const std::string rel_p = normalize_rel_path(abs_p);
        const std::filesystem::path mp = meta_path_for(abs_p);

        auto hash_res = hash_file_fnv1a(abs_p);
        if (!hash_res) {
            return std::unexpected(hash_res.error());
        }
        const uint64_t content_hash = *hash_res;

        AssetType inferred = infer_asset_type_from_path(abs_p);
        std::vector<std::string> discovered_deps;
        const std::string ext = to_lower_ascii(abs_p.extension().string());
        if (inferred == AssetType::Unknown && global_custom_asset_importers().has_importer(ext)) {
            inferred = AssetType::Custom;
        }
        if (ext == ".gltf" || ext == ".glb") {
            bool has_skins = false;
            inspect_gltf_file(abs_p, has_skins, discovered_deps);
            if (has_skins) {
                inferred = AssetType::Skeleton;
            }
        } else if (ext == ".stscene") {
            if (scene_extractor_) {
                if (auto dres = scene_extractor_(abs_p)) {
                    discovered_deps = std::move(*dres);
                }
            } else {
                discovered_deps = extract_stscene_deps_builtin(abs_p);
            }
        } else if (ext == ".stprefab") {
            if (prefab_extractor_) {
                if (auto dres = prefab_extractor_(abs_p)) {
                    discovered_deps = std::move(*dres);
                }
            } else {
                discovered_deps = extract_stscene_deps_builtin(abs_p);
            }
        } else if (ext == ".stmat") {
            if (material_extractor_) {
                if (auto dres = material_extractor_(abs_p)) {
                    discovered_deps = std::move(*dres);
                }
            } else {
                discovered_deps = extract_stscene_deps_builtin(abs_p);
            }
        } else if (ext == ".stseq") {
            discovered_deps = extract_stscene_deps_builtin(abs_p);
        } else if (ext == ".stvfx") {
            if (auto eres = extract_asset_file_references(abs_p, AssetType::Vfx)) {
                for (const AssetDependencyEdge& edge : *eres) {
                    if (!edge.raw_uri.empty()) {
                        discovered_deps.push_back(edge.raw_uri);
                    }
                }
                std::sort(discovered_deps.begin(), discovered_deps.end());
                discovered_deps.erase(std::unique(discovered_deps.begin(), discovered_deps.end()),
                                      discovered_deps.end());
            }
        } else if (ext == ".stlayer") {
            if (auto eres = extract_asset_file_references(abs_p, AssetType::WorldLayer)) {
                for (const AssetDependencyEdge& edge : *eres) {
                    if (!edge.raw_uri.empty()) {
                        discovered_deps.push_back(edge.raw_uri);
                    }
                }
                std::sort(discovered_deps.begin(), discovered_deps.end());
                discovered_deps.erase(std::unique(discovered_deps.begin(), discovered_deps.end()),
                                      discovered_deps.end());
            }
        }

        AssetMeta meta{};
        bool meta_loaded = false;
        bool meta_dirty = false;

        if (std::filesystem::exists(mp, ec) && std::filesystem::is_regular_file(mp, ec)) {
            auto loaded = load_asset_meta(mp);
            if (loaded) {
                meta = std::move(*loaded);
                meta_loaded = true;
            }
        }

        if (!meta_loaded) {
            // Attempt UUID-preserving adoption of a unique orphaned .stmeta matching (content_hash, asset_type)
            int match_idx = -1;
            int match_count = 0;
            for (size_t oi = 0; oi < orphan_metas.size(); ++oi) {
                if (orphan_metas[oi].adopted) continue;
                if (orphan_metas[oi].meta.content_hash == content_hash &&
                    (orphan_metas[oi].meta.asset_type == inferred ||
                     (orphan_metas[oi].meta.asset_type == AssetType::Mesh && inferred == AssetType::Skeleton) ||
                     (orphan_metas[oi].meta.asset_type == AssetType::Skeleton && inferred == AssetType::Mesh))) {
                    match_idx = static_cast<int>(oi);
                    ++match_count;
                }
            }
            if (match_count == 1 && match_idx >= 0) {
                meta = orphan_metas[static_cast<size_t>(match_idx)].meta;
                orphan_metas[static_cast<size_t>(match_idx)].adopted = true;
                std::error_code rm_ec;
                std::filesystem::remove(orphan_metas[static_cast<size_t>(match_idx)].meta_path, rm_ec);
                meta_loaded = true;
                meta_dirty = true;
            }
        }

        if (!meta_loaded) {
            meta.uuid = AssetUuid::generate_v4();
            meta.asset_type = inferred;
            meta.source_path = rel_p;
            meta.content_hash = content_hash;
            if (inferred == AssetType::Texture) {
                const std::string lower_name = to_lower_ascii(abs_p.filename().string());
                if (lower_name.find("normal") != std::string::npos ||
                    lower_name.find("_n.") != std::string::npos) {
                    meta.texture.srgb = false;
                    meta.texture.is_normal_map = true;
                } else if (lower_name.find("orm") != std::string::npos ||
                           lower_name.find("rough") != std::string::npos ||
                           lower_name.find("metal") != std::string::npos) {
                    meta.texture.srgb = false;
                }
            }
            meta.settings_hash = meta.compute_settings_hash();
            const bool suppress_auto_meta =
                (inferred == AssetType::WorldPartition || inferred == AssetType::WorldLayer ||
                 inferred == AssetType::Shader);
            meta_dirty = create_missing_meta && !suppress_auto_meta;
        } else {
            if (meta.asset_type == AssetType::Unknown ||
                (meta.asset_type == AssetType::Mesh && inferred == AssetType::Skeleton)) {
                meta.asset_type = inferred;
                meta_dirty = true;
            }
            if (meta.source_path != rel_p) {
                meta.source_path = rel_p;
                meta_dirty = true;
            }
            if (meta.content_hash != content_hash) {
                meta.content_hash = content_hash;
                meta_dirty = true;
            }
            const uint64_t sh = meta.compute_settings_hash();
            if (meta.settings_hash != sh) {
                meta.settings_hash = sh;
                meta_dirty = true;
            }
        }

        // Guard against accidental duplicate UUIDs copied between two distinct files
        if (records_.contains(meta.uuid)) {
            meta.uuid = AssetUuid::generate_v4();
            meta_dirty = true;
        }

        AssetRecord rec{};
        rec.uuid = meta.uuid;
        rec.type = meta.asset_type;
        rec.rel_path = rel_p;
        rec.abs_path = abs_p;
        rec.meta_path = mp;
        rec.meta = meta;
        rec.raw_dependencies = std::move(discovered_deps);
        for (const std::string& explicit_dep : meta.dependencies) {
            if (!explicit_dep.empty() && !is_virtual_uri(explicit_dep)) {
                rec.raw_dependencies.push_back(explicit_dep);
            }
        }

        if (meta_dirty && create_missing_meta) {
            if (auto st = save_asset_meta(mp, rec.meta); !st) {
                return st;
            }
        }

        rel_path_to_uuid_[rec.rel_path] = rec.uuid;
        abs_path_to_uuid_[rec.abs_path.generic_string()] = rec.uuid;
        records_.emplace(rec.uuid, std::move(rec));
    }

    // 3. Build forward & reverse dependency edges and persist normalized dependency lists in .stmeta
    rebuild_dependency_graph();
    if (create_missing_meta) {
        for (auto& [uuid, rec] : records_) {
            (void)uuid;
            std::vector<std::string> norm_deps;
            norm_deps.reserve(rec.dependencies.size());
            for (const AssetUuid& dep_id : rec.dependencies) {
                if (const AssetRecord* dep_rec = find_by_uuid(dep_id)) {
                    norm_deps.push_back(dep_rec->rel_path);
                }
            }
            std::sort(norm_deps.begin(), norm_deps.end());
            norm_deps.erase(std::unique(norm_deps.begin(), norm_deps.end()), norm_deps.end());
            if (rec.meta.dependencies != norm_deps) {
                rec.meta.dependencies = std::move(norm_deps);
                std::error_code m_ec;
                const bool suppress_auto_meta =
                    (rec.type == AssetType::WorldPartition || rec.type == AssetType::WorldLayer ||
                     rec.type == AssetType::Shader) &&
                    !std::filesystem::exists(rec.meta_path, m_ec);
                if (!suppress_auto_meta) {
                    if (auto st = save_asset_meta(rec.meta_path, rec.meta); !st) {
                        return st;
                    }
                }
            }
        }
    }

    return {};
}

void AssetDatabase::rebuild_dependency_graph() {
    for (auto& [uuid, rec] : records_) {
        (void)uuid;
        rec.dependencies.clear();
        rec.dependents.clear();
    }

    for (auto& [uuid, rec] : records_) {
        std::unordered_set<AssetUuid> unique_deps;
        const std::filesystem::path parent_dir = rec.abs_path.parent_path();

        for (const std::string& raw : rec.raw_dependencies) {
            if (raw.empty() || is_virtual_uri(raw)) {
                continue;
            }
            std::optional<AssetUuid> target = uuid_for_uri(raw, parent_dir);
            if (!target && !project_root_.empty()) {
                target = uuid_for_uri(raw, project_root_);
            }
            if (target && *target != uuid && records_.contains(*target)) {
                unique_deps.insert(*target);
            }
        }

        rec.dependencies.assign(unique_deps.begin(), unique_deps.end());
        std::sort(rec.dependencies.begin(), rec.dependencies.end());
    }

    for (const auto& [uuid, rec] : records_) {
        for (const AssetUuid& dep : rec.dependencies) {
            if (auto it = records_.find(dep); it != records_.end()) {
                it->second.dependents.push_back(uuid);
            }
        }
    }

    for (auto& [uuid, rec] : records_) {
        (void)uuid;
        std::sort(rec.dependents.begin(), rec.dependents.end());
        rec.dependents.erase(std::unique(rec.dependents.begin(), rec.dependents.end()),
                             rec.dependents.end());
    }
}

Status AssetDatabase::move_asset(const std::filesystem::path& old_path,
                                 const std::filesystem::path& new_path) {
    const AssetRecord* existing = find_by_path(old_path);
    if (!existing) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Asset not found in database for move: " + old_path.string()));
    }

    const AssetUuid uuid = existing->uuid;
    const std::filesystem::path src_abs = existing->abs_path;
    const std::filesystem::path src_meta = existing->meta_path;

    std::filesystem::path dst_abs = new_path;
    if (dst_abs.is_relative() && !project_root_.empty()) {
        dst_abs = project_root_ / dst_abs;
    }
    dst_abs = canonical_or_abs(dst_abs);
    const std::filesystem::path dst_meta = meta_path_for(dst_abs);

    std::error_code ec;
    if (dst_abs.has_parent_path()) {
        std::filesystem::create_directories(dst_abs.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating destination directory: " + ec.message()));
        }
    }

    if (auto st = core::os_atomic_replace_file(src_abs, dst_abs); !st) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed moving asset file: " + st.error().message));
    }

    if (std::filesystem::exists(src_meta, ec)) {
        if (auto st = core::os_atomic_replace_file(src_meta, dst_meta); !st) {
            // Roll back file move if meta rename failed
            (void)core::os_atomic_replace_file(dst_abs, src_abs);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed moving asset .stmeta: " + st.error().message));
        }
    }

    AssetRecord& rec = records_.at(uuid);
    const std::string old_rel = rec.rel_path;
    rel_path_to_uuid_.erase(rec.rel_path);
    abs_path_to_uuid_.erase(rec.abs_path.generic_string());

    rec.abs_path = dst_abs;
    rec.meta_path = dst_meta;
    rec.rel_path = normalize_rel_path(dst_abs);
    rec.meta.source_path = rec.rel_path;

    rel_path_to_uuid_[rec.rel_path] = uuid;
    abs_path_to_uuid_[rec.abs_path.generic_string()] = uuid;

    // Keep explicit dependency references pointing to the moved asset up to date
    for (auto& [other_id, other_rec] : records_) {
        if (other_id == uuid) continue;
        bool updated = false;
        for (std::string& dep : other_rec.raw_dependencies) {
            if (dep == old_rel) {
                dep = rec.rel_path;
                updated = true;
            }
        }
        if (updated) {
            for (std::string& dep : other_rec.meta.dependencies) {
                if (dep == old_rel) {
                    dep = rec.rel_path;
                }
            }
            (void)save_asset_meta(other_rec.meta_path, other_rec.meta);
        }
    }

    if (auto st = save_asset_meta(rec.meta_path, rec.meta); !st) {
        return st;
    }
    rebuild_dependency_graph();
    return {};
}

Status AssetDatabase::reimport(const AssetUuid& uuid, const TextureImportSettings& settings) {
    auto it = records_.find(uuid);
    if (it == records_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Unknown asset UUID for reimport: " + uuid.to_string()));
    }
    AssetRecord& rec = it->second;
    if (rec.type != AssetType::Texture) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Asset is not a texture: " + rec.rel_path));
    }

    TextureImportSettings clean = settings;
    if (clean.compression == TextureCompression::BC5) {
        clean.srgb = false;
    }
    rec.meta.texture = clean;
    if (auto h = hash_file_fnv1a(rec.abs_path)) {
        rec.meta.content_hash = *h;
    }
    rec.meta.settings_hash = rec.meta.compute_settings_hash();
    return save_asset_meta(rec.meta_path, rec.meta);
}

Status AssetDatabase::reimport(const AssetUuid& uuid, const MeshImportSettings& settings) {
    auto it = records_.find(uuid);
    if (it == records_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Unknown asset UUID for reimport: " + uuid.to_string()));
    }
    AssetRecord& rec = it->second;
    if (rec.type != AssetType::Mesh) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Asset is not a mesh: " + rec.rel_path));
    }

    rec.meta.mesh = settings;
    if (auto h = hash_file_fnv1a(rec.abs_path)) {
        rec.meta.content_hash = *h;
    }
    rec.meta.settings_hash = rec.meta.compute_settings_hash();
    return save_asset_meta(rec.meta_path, rec.meta);
}

Result<AssetUuid> AssetDatabase::reimport(std::string_view uuid_or_path,
                                          std::optional<TextureImportSettings> tex_settings,
                                          std::optional<MeshImportSettings> mesh_settings) {
    const AssetRecord* rec = find_by_uri_or_path(uuid_or_path, project_root_);
    if (!rec) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Asset not found for reimport: " + std::string(uuid_or_path)));
    }
    const AssetUuid id = rec->uuid;
    if (tex_settings && rec->type == AssetType::Texture) {
        if (auto st = reimport(id, *tex_settings); !st) {
            return std::unexpected(st.error());
        }
        return id;
    }
    if (mesh_settings && rec->type == AssetType::Mesh) {
        if (auto st = reimport(id, *mesh_settings); !st) {
            return std::unexpected(st.error());
        }
        return id;
    }
    // Generic hash refresh
    AssetRecord& mut = records_.at(id);
    if (auto h = hash_file_fnv1a(mut.abs_path)) {
        mut.meta.content_hash = *h;
    }
    mut.meta.settings_hash = mut.meta.compute_settings_hash();
    if (auto st = save_asset_meta(mut.meta_path, mut.meta); !st) {
        return std::unexpected(st.error());
    }
    return id;
}

const AssetRecord* AssetDatabase::find_by_uuid(const AssetUuid& uuid) const noexcept {
    auto it = records_.find(uuid);
    return it != records_.end() ? &it->second : nullptr;
}

const AssetRecord* AssetDatabase::find_by_path(const std::filesystem::path& path) const noexcept {
    if (path.empty()) {
        return nullptr;
    }
    const std::string generic = path.lexically_normal().generic_string();
    if (auto it = rel_path_to_uuid_.find(generic); it != rel_path_to_uuid_.end()) {
        return find_by_uuid(it->second);
    }

    std::filesystem::path candidate = path;
    if (candidate.is_relative() && !project_root_.empty()) {
        candidate = project_root_ / candidate;
    }
    const std::string abs_key = canonical_or_abs(candidate).generic_string();
    if (auto it = abs_path_to_uuid_.find(abs_key); it != abs_path_to_uuid_.end()) {
        return find_by_uuid(it->second);
    }
    return nullptr;
}

const AssetRecord* AssetDatabase::find_by_uri_or_path(std::string_view id_or_path,
                                                      const std::filesystem::path& base_dir) const {
    if (id_or_path.empty()) {
        return nullptr;
    }
    if (auto u = AssetUuid::parse(id_or_path)) {
        return find_by_uuid(*u);
    }
    std::string_view raw = id_or_path;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        if (const AssetRecord* r = find_by_path(base_dir / p)) {
            return r;
        }
    }
    return find_by_path(p);
}

std::optional<std::filesystem::path> AssetDatabase::resolve_uri(
    std::string_view uri,
    const std::filesystem::path& base_dir) const {
    if (uri.empty() || is_virtual_uri(uri)) {
        return std::nullopt;
    }
    if (uri.starts_with("asset://")) {
        auto u = AssetUuid::parse(uri);
        if (!u) return std::nullopt;
        const AssetRecord* rec = find_by_uuid(*u);
        if (!rec) return std::nullopt;
        return rec->abs_path;
    }
    if (const AssetRecord* rec = find_by_uri_or_path(uri, base_dir)) {
        return rec->abs_path;
    }
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    return p;
}

std::optional<AssetUuid> AssetDatabase::uuid_for_uri(
    std::string_view uri,
    const std::filesystem::path& base_dir) const {
    if (const AssetRecord* rec = find_by_uri_or_path(uri, base_dir)) {
        return rec->uuid;
    }
    return std::nullopt;
}

std::vector<const AssetRecord*> AssetDatabase::list_all(std::optional<AssetType> filter) const {
    std::vector<const AssetRecord*> out;
    out.reserve(records_.size());
    for (const auto& [uuid, rec] : records_) {
        (void)uuid;
        if (!filter || rec.type == *filter) {
            out.push_back(&rec);
        }
    }
    std::sort(out.begin(), out.end(), [](const AssetRecord* a, const AssetRecord* b) {
        return a->rel_path < b->rel_path;
    });
    return out;
}

std::vector<AssetUuid> AssetDatabase::dependencies_of(const AssetUuid& uuid, bool transitive) const {
    const AssetRecord* root = find_by_uuid(uuid);
    if (!root) {
        return {};
    }
    if (!transitive) {
        return root->dependencies;
    }

    std::unordered_set<AssetUuid> visited;
    visited.insert(uuid);
    std::deque<AssetUuid> queue;
    std::vector<AssetUuid> result;

    for (const AssetUuid& d : root->dependencies) {
        if (visited.insert(d).second) {
            queue.push_back(d);
            result.push_back(d);
        }
    }

    while (!queue.empty()) {
        const AssetUuid cur = queue.front();
        queue.pop_front();
        const AssetRecord* rec = find_by_uuid(cur);
        if (!rec) continue;
        for (const AssetUuid& nxt : rec->dependencies) {
            if (visited.insert(nxt).second) {
                queue.push_back(nxt);
                result.push_back(nxt);
            }
        }
    }

    std::sort(result.begin(), result.end());
    return result;
}

std::vector<AssetUuid> AssetDatabase::dependents_of(const AssetUuid& uuid, bool transitive) const {
    const AssetRecord* root = find_by_uuid(uuid);
    if (!root) {
        return {};
    }
    if (!transitive) {
        return root->dependents;
    }

    std::unordered_set<AssetUuid> visited;
    visited.insert(uuid);
    std::deque<AssetUuid> queue;
    std::vector<AssetUuid> result;

    for (const AssetUuid& d : root->dependents) {
        if (visited.insert(d).second) {
            queue.push_back(d);
            result.push_back(d);
        }
    }

    while (!queue.empty()) {
        const AssetUuid cur = queue.front();
        queue.pop_front();
        const AssetRecord* rec = find_by_uuid(cur);
        if (!rec) continue;
        for (const AssetUuid& nxt : rec->dependents) {
            if (visited.insert(nxt).second) {
                queue.push_back(nxt);
                result.push_back(nxt);
            }
        }
    }

    std::sort(result.begin(), result.end());
    return result;
}

} // namespace stratum::assets
