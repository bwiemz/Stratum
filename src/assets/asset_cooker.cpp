#include "stratum/assets/asset_cooker.hpp"

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <mutex>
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

std::string sanitize_stem(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("asset") : out;
}

uint64_t hash_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

std::string_view tex_format_str(TextureFormat fmt) noexcept {
    switch (fmt) {
        case TextureFormat::BC1:   return "bc1";
        case TextureFormat::BC3:   return "bc3";
        case TextureFormat::BC5:   return "bc5";
        case TextureFormat::RGBA8:
        default:                   return "rgba8";
    }
}

TextureFormat parse_tex_format_str(std::string_view sv) noexcept {
    if (sv == "bc1") return TextureFormat::BC1;
    if (sv == "bc3") return TextureFormat::BC3;
    if (sv == "bc5") return TextureFormat::BC5;
    return TextureFormat::RGBA8;
}

bool parse_hex_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty() || sv.size() > 16) return false;
    uint64_t v = 0;
    for (char c : sv) {
        int n = -1;
        if (c >= '0' && c <= '9') n = c - '0';
        else if (c >= 'a' && c <= 'f') n = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') n = 10 + (c - 'A');
        else return false;
        v = (v << 4) | static_cast<uint64_t>(n);
    }
    out = v;
    return true;
}

uint64_t compute_asset_cook_key(const AssetDatabase& db,
                                const AssetRecord& rec,
                                uint64_t effective_settings_hash) {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, static_cast<uint64_t>(kCookerVersion));
    h = hash_u64(h, rec.uuid.hi);
    h = hash_u64(h, rec.uuid.lo);
    h = hash_u64(h, rec.meta.content_hash);
    h = hash_u64(h, effective_settings_hash);

    // Include dependency content hashes for compound assets (e.g., .gltf -> .bin, .stprefab -> base/nested, .stmat -> textures, .stanim, .stbt, .stseq)
    if (rec.type == AssetType::Mesh || rec.type == AssetType::Skeleton ||
        rec.type == AssetType::Prefab || rec.type == AssetType::Material ||
        rec.type == AssetType::AnimGraph || rec.type == AssetType::BehaviorTree ||
        rec.type == AssetType::Sequence) {
        std::vector<AssetUuid> deps = db.dependencies_of(rec.uuid, true);
        std::sort(deps.begin(), deps.end());
        for (const AssetUuid& dep_id : deps) {
            if (const AssetRecord* dep = db.find_by_uuid(dep_id)) {
                h = hash_u64(h, dep->uuid.hi);
                h = hash_u64(h, dep->uuid.lo);
                h = hash_u64(h, dep->meta.content_hash);
            }
        }
    }
    return h == 0 ? 1ULL : h;
}

void recompute_smooth_normals(MeshData& mesh) {
    if (mesh.vertices.empty() || mesh.indices.size() < 3) {
        return;
    }
    std::vector<Vec3> accum(mesh.vertices.size(), Vec3::zero());
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const uint32_t i0 = mesh.indices[i + 0];
        const uint32_t i1 = mesh.indices[i + 1];
        const uint32_t i2 = mesh.indices[i + 2];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 p0(mesh.vertices[i0].pos[0], mesh.vertices[i0].pos[1], mesh.vertices[i0].pos[2]);
        const Vec3 p1(mesh.vertices[i1].pos[0], mesh.vertices[i1].pos[1], mesh.vertices[i1].pos[2]);
        const Vec3 p2(mesh.vertices[i2].pos[0], mesh.vertices[i2].pos[1], mesh.vertices[i2].pos[2]);
        const Vec3 fn = cross(p1 - p0, p2 - p0);
        accum[i0] += fn;
        accum[i1] += fn;
        accum[i2] += fn;
    }
    for (size_t i = 0; i < mesh.vertices.size(); ++i) {
        Vec3 n = accum[i];
        if (length_sq(n) > 1e-12f) {
            n = normalize(n);
            mesh.vertices[i].normal_oct = encode_oct_snorm16x2(n.to_float3());
        }
    }
}

Result<TextureData> load_source_texture_file(const std::filesystem::path& p, bool srgb) {
    const std::string ext = to_lower_ascii(p.extension().string());
    if (ext == ".sttex") return load_sttex(p);
    if (ext == ".png")   return load_png(p, srgb);
    if (ext == ".tga")   return load_tga(p, srgb);
    if (ext == ".ppm")   return load_ppm(p, srgb);
    return std::unexpected(make_error(ErrorCode::Unsupported,
                                      "Unsupported texture file for cooking: " + p.string()));
}

Result<MeshData> load_source_mesh_file(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    if (ext == ".stmesh") return load_stmesh(p);
    if (ext == ".obj")    return load_obj(p);
    if (ext == ".gltf" || ext == ".glb") return load_gltf(p);
    return std::unexpected(make_error(ErrorCode::Unsupported,
                                      "Unsupported mesh file for cooking: " + p.string()));
}

Result<uint64_t> copy_file_bytes(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::error_code ec;
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating cooked directory: " + ec.message()));
        }
    }
    std::filesystem::copy_file(src, dst, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed copying cooked asset '" + src.string() + "': " + ec.message()));
    }
    const uint64_t sz = std::filesystem::file_size(dst, ec);
    return ec ? 0ULL : sz;
}

// Cooks a single record into `cooked_dir` using explicit texture settings if Texture.
Result<CookedAssetEntry> cook_single_record(const AssetRecord& rec,
                                            const std::string& cache_key,
                                            uint64_t cook_key,
                                            uint64_t effective_settings_hash,
                                            const TextureImportSettings& tex_settings,
                                            const std::filesystem::path& cooked_dir) {
    CookedAssetEntry out{};
    out.cache_key = cache_key;
    out.uuid = rec.uuid;
    out.type = rec.type;
    out.source_rel_path = rec.rel_path;
    out.cook_key = cook_key;
    out.content_hash = rec.meta.content_hash;
    out.settings_hash = effective_settings_hash;
    out.was_cached = false;

    const std::string stem = sanitize_stem(rec.abs_path.stem().string());
    const std::string uid_short = rec.uuid.to_string().substr(0, 8);

    if (rec.type == AssetType::Mesh) {
        auto mesh_res = load_source_mesh_file(rec.abs_path);
        if (!mesh_res) {
            return std::unexpected(mesh_res.error());
        }
        MeshData mesh = std::move(*mesh_res);
        const float scale = rec.meta.mesh.mesh_scale;
        if (std::isfinite(scale) && scale > 0.0f && std::abs(scale - 1.0f) > 1e-6f) {
            for (PackedVertex& v : mesh.vertices) {
                v.pos[0] *= scale;
                v.pos[1] *= scale;
                v.pos[2] *= scale;
            }
        }
        if (rec.meta.mesh.recompute_normals) {
            recompute_smooth_normals(mesh);
        }
        compute_mesh_bounds(mesh);

        out.cooked_rel_name = std::format("{}_{}_{:016x}.stmesh", stem, uid_short, cook_key);
        out.cooked_path = cooked_dir / out.cooked_rel_name;
        if (auto st = save_stmesh(out.cooked_path, mesh); !st) {
            return std::unexpected(st.error());
        }
        std::error_code ec;
        out.cooked_byte_size = std::filesystem::file_size(out.cooked_path, ec);
        out.vertex_count = static_cast<uint32_t>(mesh.vertices.size());
        out.index_count = static_cast<uint32_t>(mesh.indices.size());
        return out;
    }

    if (rec.type == AssetType::Texture) {
        auto tex_res = load_source_texture_file(rec.abs_path, tex_settings.srgb);
        if (!tex_res) {
            return std::unexpected(tex_res.error());
        }
        auto comp_res = compress_texture_mipchain(*tex_res, tex_settings);
        if (!comp_res) {
            return std::unexpected(comp_res.error());
        }
        TextureData cooked_tex = std::move(*comp_res);

        out.cooked_rel_name = std::format("{}_{}_{:016x}.sttex", stem, uid_short, cook_key);
        out.cooked_path = cooked_dir / out.cooked_rel_name;
        if (auto st = save_sttex(out.cooked_path, cooked_tex); !st) {
            return std::unexpected(st.error());
        }
        std::error_code ec;
        out.cooked_byte_size = std::filesystem::file_size(out.cooked_path, ec);
        out.texture_format = cooked_tex.format;
        out.srgb = cooked_tex.srgb;
        out.width = cooked_tex.width;
        out.height = cooked_tex.height;
        out.mip_levels = cooked_tex.mip_levels;
        return out;
    }

    if (rec.type == AssetType::Custom) {
        const std::string ext = to_lower_ascii(rec.abs_path.extension().string());
        auto importer = global_custom_asset_importers().find(ext);
        if (!importer) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "No registered plugin asset importer for extension '" + ext + "' (" + rec.rel_path + ")"));
        }
        const std::string cooked_stem = std::format("{}_{}_{:016x}", stem, uid_short, cook_key);
        auto imp_res = (*importer)(rec.abs_path, cooked_dir, cooked_stem);
        if (!imp_res) {
            return std::unexpected(imp_res.error());
        }
        out.cooked_path = *imp_res;
        std::error_code ec;
        if (out.cooked_path.empty() ||
            !std::filesystem::exists(out.cooked_path, ec) || ec ||
            !std::filesystem::is_regular_file(out.cooked_path, ec) || ec) {
            return std::unexpected(make_error(
                ErrorCode::PluginError,
                "Plugin asset importer for '" + ext +
                    "' returned non-existent or non-regular cooked file: '" +
                    out.cooked_path.string() + "'"));
        }
        const uint64_t fsz = std::filesystem::file_size(out.cooked_path, ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::PluginError,
                "Failed reading cooked file size for '" + out.cooked_path.string() + "': " + ec.message()));
        }
        const std::filesystem::path rel = std::filesystem::relative(out.cooked_path, cooked_dir, ec);
        out.cooked_rel_name = (!ec && !rel.empty())
            ? rel.generic_string()
            : out.cooked_path.filename().generic_string();
        out.cooked_byte_size = fsz;
        return out;
    }

    // Skeleton (.gltf/.glb), Audio (.wav), Script (.stscript/.so), Buffer (.bin), Scene (.stscene)
    const std::string ext = rec.abs_path.extension().string();
    out.cooked_rel_name = std::format("{}_{}_{:016x}{}", stem, uid_short, cook_key, ext);
    out.cooked_path = cooked_dir / out.cooked_rel_name;
    auto sz = copy_file_bytes(rec.abs_path, out.cooked_path);
    if (!sz) {
        return std::unexpected(sz.error());
    }
    out.cooked_byte_size = *sz;
    return out;
}

// Lightweight line-oriented JSON index parser matching our deterministic save_cook_index format
std::string extract_json_string_field(std::string_view line, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t p = line.find(needle);
    if (p == std::string_view::npos) return {};
    p += needle.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == ':' || line[p] == '\t')) ++p;
    if (p >= line.size() || line[p] != '"') return {};
    ++p;
    std::string out;
    while (p < line.size() && line[p] != '"') {
        if (line[p] == '\\' && p + 1 < line.size()) {
            ++p;
        }
        out.push_back(line[p++]);
    }
    return out;
}

bool extract_json_u64_field(std::string_view line, std::string_view key, uint64_t& out) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t p = line.find(needle);
    if (p == std::string_view::npos) return false;
    p += needle.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == ':' || line[p] == '\t')) ++p;
    size_t end = p;
    while (end < line.size() && std::isdigit(static_cast<unsigned char>(line[end]))) ++end;
    if (end == p) return false;
    const auto [ptr, ec] = std::from_chars(line.data() + p, line.data() + end, out);
    return ec == std::errc{} && ptr == line.data() + end;
}

bool extract_json_bool_field(std::string_view line, std::string_view key, bool& out) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t p = line.find(needle);
    if (p == std::string_view::npos) return false;
    p += needle.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == ':' || line[p] == '\t')) ++p;
    if (line.substr(p).starts_with("true")) {
        out = true;
        return true;
    }
    if (line.substr(p).starts_with("false")) {
        out = false;
        return true;
    }
    return false;
}

} // namespace

std::unordered_map<std::string, AssetCooker::CachedIndexEntry> AssetCooker::load_cook_index(
    const std::filesystem::path& index_path) {
    std::unordered_map<std::string, CachedIndexEntry> out;
    std::ifstream ifs(index_path, std::ios::binary);
    if (!ifs.is_open()) {
        return out;
    }

    std::string line;
    CachedIndexEntry cur{};
    bool in_entry = false;
    while (std::getline(ifs, line)) {
        if (line.find("\"cache_key\"") != std::string::npos) {
            cur = CachedIndexEntry{};
            cur.cache_key = extract_json_string_field(line, "cache_key");
            in_entry = !cur.cache_key.empty();
        } else if (in_entry) {
            if (line.find("\"uuid\"") != std::string::npos) {
                if (auto u = AssetUuid::parse(extract_json_string_field(line, "uuid"))) {
                    cur.uuid = *u;
                }
            } else if (line.find("\"type\"") != std::string::npos) {
                cur.type = parse_asset_type(extract_json_string_field(line, "type"));
            } else if (line.find("\"source_rel_path\"") != std::string::npos) {
                cur.source_rel_path = extract_json_string_field(line, "source_rel_path");
            } else if (line.find("\"cooked_rel_name\"") != std::string::npos) {
                cur.cooked_rel_name = extract_json_string_field(line, "cooked_rel_name");
            } else if (line.find("\"cook_key\"") != std::string::npos) {
                (void)parse_hex_u64(extract_json_string_field(line, "cook_key"), cur.cook_key);
            } else if (line.find("\"content_hash\"") != std::string::npos) {
                (void)parse_hex_u64(extract_json_string_field(line, "content_hash"), cur.content_hash);
            } else if (line.find("\"settings_hash\"") != std::string::npos) {
                (void)parse_hex_u64(extract_json_string_field(line, "settings_hash"), cur.settings_hash);
            } else if (line.find("\"cooked_byte_size\"") != std::string::npos) {
                (void)extract_json_u64_field(line, "cooked_byte_size", cur.cooked_byte_size);
            } else if (line.find("\"texture_format\"") != std::string::npos) {
                cur.texture_format = parse_tex_format_str(extract_json_string_field(line, "texture_format"));
            } else if (line.find("\"srgb\"") != std::string::npos) {
                (void)extract_json_bool_field(line, "srgb", cur.srgb);
            } else if (line.find("\"width\"") != std::string::npos) {
                uint64_t v = 0;
                if (extract_json_u64_field(line, "width", v)) cur.width = static_cast<uint32_t>(v);
            } else if (line.find("\"height\"") != std::string::npos) {
                uint64_t v = 0;
                if (extract_json_u64_field(line, "height", v)) cur.height = static_cast<uint32_t>(v);
            } else if (line.find("\"mip_levels\"") != std::string::npos) {
                uint64_t v = 0;
                if (extract_json_u64_field(line, "mip_levels", v)) cur.mip_levels = static_cast<uint32_t>(v);
            } else if (line.find("\"vertex_count\"") != std::string::npos) {
                uint64_t v = 0;
                if (extract_json_u64_field(line, "vertex_count", v)) cur.vertex_count = static_cast<uint32_t>(v);
            } else if (line.find("\"index_count\"") != std::string::npos) {
                uint64_t v = 0;
                if (extract_json_u64_field(line, "index_count", v)) cur.index_count = static_cast<uint32_t>(v);
            } else if (line.find('}') != std::string::npos) {
                if (!cur.cache_key.empty() && !cur.cooked_rel_name.empty()) {
                    out.insert_or_assign(cur.cache_key, cur);
                }
                in_entry = false;
            }
        }
    }
    return out;
}

Status AssetCooker::save_cook_index(const std::filesystem::path& index_path,
                                    const std::unordered_map<std::string, CachedIndexEntry>& entries) {
    if (index_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(index_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating cook index dir: " + ec.message()));
        }
    }

    std::vector<const CachedIndexEntry*> sorted;
    sorted.reserve(entries.size());
    for (const auto& [k, e] : entries) {
        (void)k;
        sorted.push_back(&e);
    }
    std::sort(sorted.begin(), sorted.end(), [](const CachedIndexEntry* a, const CachedIndexEntry* b) {
        return a->cache_key < b->cache_key;
    });

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"cooker_version\": " << kCookerVersion << ",\n";
    oss << "  \"entries\": [\n";
    for (size_t i = 0; i < sorted.size(); ++i) {
        const CachedIndexEntry& e = *sorted[i];
        oss << "    {\n";
        oss << "      \"cache_key\": \"" << json_escape(e.cache_key) << "\",\n";
        oss << "      \"uuid\": \"" << e.uuid.to_string() << "\",\n";
        oss << "      \"type\": \"" << asset_type_to_string(e.type) << "\",\n";
        oss << "      \"source_rel_path\": \"" << json_escape(e.source_rel_path) << "\",\n";
        oss << "      \"cooked_rel_name\": \"" << json_escape(e.cooked_rel_name) << "\",\n";
        oss << "      \"cook_key\": \"" << std::format("{:016x}", e.cook_key) << "\",\n";
        oss << "      \"content_hash\": \"" << std::format("{:016x}", e.content_hash) << "\",\n";
        oss << "      \"settings_hash\": \"" << std::format("{:016x}", e.settings_hash) << "\",\n";
        oss << "      \"cooked_byte_size\": " << e.cooked_byte_size << ",\n";
        oss << "      \"texture_format\": \"" << tex_format_str(e.texture_format) << "\",\n";
        oss << "      \"srgb\": " << (e.srgb ? "true" : "false") << ",\n";
        oss << "      \"width\": " << e.width << ",\n";
        oss << "      \"height\": " << e.height << ",\n";
        oss << "      \"mip_levels\": " << e.mip_levels << ",\n";
        oss << "      \"vertex_count\": " << e.vertex_count << ",\n";
        oss << "      \"index_count\": " << e.index_count << "\n";
        oss << "    }" << (i + 1 < sorted.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";

    static std::atomic<uint64_t> s_seq{0};
    std::filesystem::path tmp = index_path;
    tmp += std::format(".{}.{}.tmp", core::os_pid(), s_seq.fetch_add(1, std::memory_order_relaxed));

    const std::string text = oss.str();
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed opening temp cook_index.json: " + tmp.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp, rm_ec);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temp cook_index.json"));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp, index_path); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic rename failed for cook_index.json: " + st.error().message));
    }
    return {};
}

Result<CookReport> AssetCooker::cook_assets(const AssetDatabase& db,
                                            const std::vector<AssetUuid>& uuids,
                                            const CookOptions& options) {
    std::filesystem::path cache_dir = options.cache_dir;
    if (cache_dir.empty()) {
        if (db.project_root().empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "AssetCooker requires cache_dir or scanned AssetDatabase"));
        }
        cache_dir = db.project_root() / ".stratum_cache";
    }

    const std::filesystem::path cooked_dir = cache_dir / "cooked";
    const std::filesystem::path index_path = cache_dir / "cook_index.json";
    std::error_code dir_ec;
    std::filesystem::create_directories(cooked_dir, dir_ec);
    if (dir_ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating cook cache directory: " + dir_ec.message()));
    }

    auto index = load_cook_index(index_path);

    // Deduplicate input UUIDs deterministically
    std::vector<const AssetRecord*> work_records;
    std::unordered_set<AssetUuid> seen;
    work_records.reserve(uuids.size());
    for (const AssetUuid& id : uuids) {
        if (!seen.insert(id).second) continue;
        const AssetRecord* rec = db.find_by_uuid(id);
        if (!rec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Unknown asset UUID in cook list: " + id.to_string()));
        }
        work_records.push_back(rec);
    }

    struct WorkItem {
        const AssetRecord* rec = nullptr;
        std::string cache_key;
        uint64_t cook_key = 0;
        uint64_t effective_settings_hash = 0;
        TextureImportSettings tex_settings{};
        bool hit = false;
        CookedAssetEntry result{};
        std::optional<Error> error;
    };

    std::vector<WorkItem> items(work_records.size());
    for (size_t i = 0; i < work_records.size(); ++i) {
        WorkItem& item = items[i];
        item.rec = work_records[i];
        item.tex_settings = item.rec->meta.texture;
        if (item.rec->type == AssetType::Texture && options.compression_override) {
            item.tex_settings.compression = *options.compression_override;
            if (item.tex_settings.compression == TextureCompression::BC5) {
                item.tex_settings.srgb = false;
            }
        }

        AssetMeta eff_meta = item.rec->meta;
        eff_meta.texture = item.tex_settings;
        item.effective_settings_hash = eff_meta.compute_settings_hash();
        item.cook_key = compute_asset_cook_key(db, *item.rec, item.effective_settings_hash);
        item.cache_key = item.rec->uuid.to_string();

        if (!options.force_recook) {
            auto it = index.find(item.cache_key);
            if (it != index.end() && it->second.cook_key == item.cook_key) {
                const std::filesystem::path candidate = cooked_dir / it->second.cooked_rel_name;
                std::error_code ec;
                if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
                    item.hit = true;
                    item.result.cache_key = it->second.cache_key;
                    item.result.uuid = it->second.uuid;
                    item.result.type = it->second.type;
                    item.result.source_rel_path = item.rec->rel_path;
                    item.result.cooked_path = candidate;
                    item.result.cooked_rel_name = it->second.cooked_rel_name;
                    item.result.cook_key = it->second.cook_key;
                    item.result.content_hash = it->second.content_hash;
                    item.result.settings_hash = it->second.settings_hash;
                    item.result.cooked_byte_size = it->second.cooked_byte_size;
                    item.result.texture_format = it->second.texture_format;
                    item.result.srgb = it->second.srgb;
                    item.result.width = it->second.width;
                    item.result.height = it->second.height;
                    item.result.mip_levels = it->second.mip_levels;
                    item.result.vertex_count = it->second.vertex_count;
                    item.result.index_count = it->second.index_count;
                    item.result.was_cached = true;
                }
            }
        }
    }

    // Collect indices that actually need cooking and execute via JobSystem::parallel_for if provided
    std::vector<size_t> to_cook;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].hit) {
            to_cook.push_back(i);
        }
    }

    auto cook_range = [&](uint32_t begin, uint32_t end) {
        for (uint32_t k = begin; k < end; ++k) {
            WorkItem& item = items[to_cook[k]];
            auto res = cook_single_record(*item.rec,
                                          item.cache_key,
                                          item.cook_key,
                                          item.effective_settings_hash,
                                          item.tex_settings,
                                          cooked_dir);
            if (!res) {
                item.error = res.error();
            } else {
                item.result = std::move(*res);
            }
        }
    };

    if (!to_cook.empty()) {
        if (options.job_system && to_cook.size() > 1) {
            auto h = options.job_system->parallel_for(
                static_cast<uint32_t>(to_cook.size()), 1u, cook_range);
            options.job_system->wait(h);
        } else {
            cook_range(0u, static_cast<uint32_t>(to_cook.size()));
        }
    }

    CookReport report{};
    report.stats.total_assets = static_cast<uint32_t>(items.size());
    report.entries.reserve(items.size());

    for (WorkItem& item : items) {
        if (item.error) {
            ++report.stats.failed_count;
            return std::unexpected(*item.error);
        }
        if (item.hit) {
            ++report.stats.skipped_up_to_date;
        } else {
            ++report.stats.cooked_count;
            CachedIndexEntry cie{};
            cie.cache_key = item.result.cache_key;
            cie.uuid = item.result.uuid;
            cie.type = item.result.type;
            cie.source_rel_path = item.result.source_rel_path;
            cie.cooked_rel_name = item.result.cooked_rel_name;
            cie.cook_key = item.result.cook_key;
            cie.content_hash = item.result.content_hash;
            cie.settings_hash = item.result.settings_hash;
            cie.cooked_byte_size = item.result.cooked_byte_size;
            cie.texture_format = item.result.texture_format;
            cie.srgb = item.result.srgb;
            cie.width = item.result.width;
            cie.height = item.result.height;
            cie.mip_levels = item.result.mip_levels;
            cie.vertex_count = item.result.vertex_count;
            cie.index_count = item.result.index_count;
            index.insert_or_assign(cie.cache_key, std::move(cie));
        }

        report.stats.total_cooked_bytes += item.result.cooked_byte_size;
        report.by_uuid.emplace(item.result.uuid, report.entries.size());
        report.entries.push_back(std::move(item.result));
    }

    if (auto st = save_cook_index(index_path, index); !st) {
        return std::unexpected(st.error());
    }

    return report;
}

Result<CookReport> AssetCooker::cook_scene(const AssetDatabase& db,
                                           const AssetUuid& scene_uuid,
                                           const CookOptions& options) {
    if (!db.find_by_uuid(scene_uuid)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Scene UUID not found in AssetDatabase: " + scene_uuid.to_string()));
    }
    const std::vector<AssetUuid> deps = db.collect_transitive_dependencies(scene_uuid);
    return cook_assets(db, deps, options);
}

Result<CookReport> AssetCooker::cook_project(const AssetDatabase& db,
                                             const CookOptions& options) {
    std::vector<AssetUuid> uuids;
    for (const AssetRecord* rec : db.list_all()) {
        if (rec->type != AssetType::Scene) {
            uuids.push_back(rec->uuid);
        }
    }
    return cook_assets(db, uuids, options);
}

Result<CookedAssetEntry> AssetCooker::cook_texture_variant(const AssetDatabase& db,
                                                           const AssetRecord& rec,
                                                           bool srgb,
                                                           TextureCompression compression,
                                                           const std::filesystem::path& cache_dir,
                                                           bool force_recook) {
    if (rec.type != AssetType::Texture) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "cook_texture_variant requires a Texture asset"));
    }

    const std::filesystem::path cooked_dir = cache_dir / "cooked";
    const std::filesystem::path index_path = cache_dir / "cook_index.json";
    std::error_code dir_ec;
    std::filesystem::create_directories(cooked_dir, dir_ec);
    if (dir_ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating cook cache directory: " + dir_ec.message()));
    }

    TextureImportSettings eff = rec.meta.texture;
    eff.compression = compression;
    eff.srgb = (compression == TextureCompression::BC5) ? false : srgb;

    AssetMeta eff_meta = rec.meta;
    eff_meta.texture = eff;
    const uint64_t eff_settings_hash = eff_meta.compute_settings_hash();
    const uint64_t cook_key = compute_asset_cook_key(db, rec, eff_settings_hash);
    const std::string cache_key = rec.uuid.to_string() +
                                  (eff.srgb ? ":srgb:" : ":lin:") +
                                  std::string(texture_compression_to_string(eff.compression));

    auto index = load_cook_index(index_path);
    if (!force_recook) {
        auto it = index.find(cache_key);
        if (it != index.end() && it->second.cook_key == cook_key) {
            const std::filesystem::path candidate = cooked_dir / it->second.cooked_rel_name;
            std::error_code ec;
            if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
                CookedAssetEntry hit{};
                hit.cache_key = it->second.cache_key;
                hit.uuid = it->second.uuid;
                hit.type = it->second.type;
                hit.source_rel_path = rec.rel_path;
                hit.cooked_path = candidate;
                hit.cooked_rel_name = it->second.cooked_rel_name;
                hit.cook_key = it->second.cook_key;
                hit.content_hash = it->second.content_hash;
                hit.settings_hash = it->second.settings_hash;
                hit.cooked_byte_size = it->second.cooked_byte_size;
                hit.texture_format = it->second.texture_format;
                hit.srgb = it->second.srgb;
                hit.width = it->second.width;
                hit.height = it->second.height;
                hit.mip_levels = it->second.mip_levels;
                hit.was_cached = true;
                return hit;
            }
        }
    }

    auto cooked = cook_single_record(rec, cache_key, cook_key, eff_settings_hash, eff, cooked_dir);
    if (!cooked) {
        return std::unexpected(cooked.error());
    }

    CachedIndexEntry cie{};
    cie.cache_key = cooked->cache_key;
    cie.uuid = cooked->uuid;
    cie.type = cooked->type;
    cie.source_rel_path = cooked->source_rel_path;
    cie.cooked_rel_name = cooked->cooked_rel_name;
    cie.cook_key = cooked->cook_key;
    cie.content_hash = cooked->content_hash;
    cie.settings_hash = cooked->settings_hash;
    cie.cooked_byte_size = cooked->cooked_byte_size;
    cie.texture_format = cooked->texture_format;
    cie.srgb = cooked->srgb;
    cie.width = cooked->width;
    cie.height = cooked->height;
    cie.mip_levels = cooked->mip_levels;
    index.insert_or_assign(cie.cache_key, std::move(cie));

    if (auto st = save_cook_index(index_path, index); !st) {
        return std::unexpected(st.error());
    }
    return *cooked;
}

} // namespace stratum::assets
