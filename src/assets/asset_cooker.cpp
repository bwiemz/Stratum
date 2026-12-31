#include "stratum/assets/asset_cooker.hpp"

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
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
        rec.type == AssetType::Sequence || rec.type == AssetType::Vfx ||
        rec.type == AssetType::WorldLayer || rec.type == AssetType::WorldPartition) {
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

// ============================================================================
// Production Content-Addressed SHA-256 Incremental Cooker & Manifest (Rank 10)
// ============================================================================

namespace {

namespace fs = std::filesystem;

constexpr size_t kMaxManifestJsonBytes = 64u * 1024u * 1024u;
constexpr uint32_t kMaxManifestJsonDepth = 32u;

std::atomic<uint64_t> g_atomic_cook_seq{0ULL};

fs::path canon_or_abs_cook(const fs::path& p) {
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(p, ec);
    if (!ec) return c;
    const fs::path a = fs::absolute(p, ec);
    if (!ec) return a.lexically_normal();
    return p.lexically_normal();
}

bool is_safe_relative_bundle_path(std::string_view rel) noexcept {
    if (rel.empty()) return false;
    if (rel.front() == '/' || rel.back() == '/') return false;
    if (rel.size() >= 2u && std::isalpha(static_cast<unsigned char>(rel[0])) && rel[1] == ':') {
        return false;
    }
    for (char ch : rel) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20u || c == 0x7Fu || ch == '\\') {
            return false;
        }
    }
    size_t start = 0u;
    while (start <= rel.size()) {
        const size_t slash = rel.find('/', start);
        const std::string_view seg = (slash == std::string_view::npos)
            ? rel.substr(start)
            : rel.substr(start, slash - start);
        if (seg.empty() || seg == "." || seg == "..") {
            return false;
        }
        if (slash == std::string_view::npos) break;
        start = slash + 1u;
    }
    return true;
}

std::string sanitize_ext_chars(std::string_view ext) {
    if (ext.empty()) return {};
    std::string out;
    out.reserve(ext.size());
    for (char c : ext) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-') {
            out.push_back(c);
        }
    }
    if (out == "." || out == "..") return {};
    return out;
}

Status verify_contained_bundle_path(const fs::path& base_dir, std::string_view safe_rel) {
    if (!is_safe_relative_bundle_path(safe_rel)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unsafe relative path in cook bundle: " + std::string(safe_rel)));
    }
    std::error_code ec;
    const fs::file_status base_st = fs::symlink_status(base_dir, ec);
    if (!ec && fs::exists(base_st) && fs::is_symlink(base_st)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Refusing symlinked cook output directory: " + base_dir.string()));
    }
    fs::path cur = base_dir;
    for (const fs::path& part : fs::path(safe_rel)) {
        cur /= part;
        const fs::file_status st = fs::symlink_status(cur, ec);
        if (!ec && fs::exists(st) && fs::is_symlink(st)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Refusing symlink path escape inside cook output directory: " + std::string(safe_rel)));
        }
    }
    const fs::path canon_base = canon_or_abs_cook(base_dir);
    const fs::path canon_target = canon_or_abs_cook(base_dir / fs::path(safe_rel));
    auto it_b = canon_base.begin();
    auto it_t = canon_target.begin();
    while (it_b != canon_base.end() && it_t != canon_target.end() && *it_b == *it_t) {
        ++it_b;
        ++it_t;
    }
    if (it_b != canon_base.end() || it_t == canon_target.end()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Cooked output path escapes output directory: " + std::string(safe_rel)));
    }
    return {};
}

std::string manifest_indent(int spaces) {
    if (spaces <= 0) return {};
    return std::string(static_cast<size_t>(spaces), ' ');
}

int manifest_hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

struct ManifestJson {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    uint64_t uval = 0ULL;
    bool is_uint = false;
    std::string sval;
    std::vector<ManifestJson> aval;
    std::vector<std::string> okeys;
    std::vector<ManifestJson> ovals;

    [[nodiscard]] const ManifestJson* find(std::string_view key) const noexcept;
};

const ManifestJson* ManifestJson::find(std::string_view key) const noexcept {
    if (kind != Kind::Object) return nullptr;
    for (size_t i = 0u; i < okeys.size(); ++i) {
        if (okeys[i] == key) return &ovals[i];
    }
    return nullptr;
}

class StrictManifestJsonParser {
public:
    explicit StrictManifestJsonParser(std::string_view src) : src_(src) {}

    Result<ManifestJson> parse() {
        if (src_.size() > kMaxManifestJsonBytes) {
            return std::unexpected(make_error(ErrorCode::ParseError, "cook_manifest.json exceeds 64 MiB limit"));
        }
        skip_ws();
        auto val = parse_value(0u);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing bytes in cook_manifest.json"));
        }
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    Result<ManifestJson> parse_value(uint32_t depth) {
        if (depth > kMaxManifestJsonDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "cook_manifest.json nesting too deep"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected EOF in cook_manifest.json"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1u);
        if (c == '[') return parse_array(depth + 1u);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            ManifestJson v;
            v.kind = ManifestJson::Kind::String;
            v.sval = std::move(*s);
            return v;
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4u;
            ManifestJson v;
            v.kind = ManifestJson::Kind::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5u;
            ManifestJson v;
            v.kind = ManifestJson::Kind::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4u;
            return ManifestJson{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected token in cook_manifest.json"));
    }

    Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in cook_manifest.json"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == '"') {
                ++pos_;
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Control character in JSON string"));
            }
            ++pos_;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated string escape"));
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > src_.size()) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated \\u escape"));
                        }
                        uint32_t cp = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const int nib = manifest_hex_nibble(src_[pos_++]);
                            if (nib < 0) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid \\u hex"));
                            }
                            cp = (cp << 4u) | static_cast<uint32_t>(nib);
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid escape in JSON string"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in cook_manifest.json"));
    }

    Result<ManifestJson> parse_number() {
        const size_t start = pos_;
        const bool neg = (src_[pos_] == '-');
        if (neg) ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in cook_manifest.json"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Leading zeros not allowed in cook_manifest.json number"));
            }
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        bool frac_or_exp = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            frac_or_exp = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid fractional number in cook_manifest.json"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            frac_or_exp = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid exponent in cook_manifest.json"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        const std::string_view tok = src_.substr(start, pos_ - start);
        double dval = 0.0;
        const auto [ptr, ec] = core::from_chars_fp(tok.data(), tok.data() + tok.size(), dval);
        if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(dval)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid float in cook_manifest.json"));
        }
        ManifestJson v;
        v.kind = ManifestJson::Kind::Number;
        if (!neg && !frac_or_exp) {
            uint64_t uv = 0ULL;
            const auto [uptr, uec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
            if (uec == std::errc{} && uptr == tok.data() + tok.size()) {
                v.uval = uv;
                v.is_uint = true;
            }
        }
        return v;
    }

    Result<ManifestJson> parse_array(uint32_t depth) {
        ++pos_;
        ManifestJson v;
        v.kind = ManifestJson::Kind::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            auto elem = parse_value(depth);
            if (!elem) return elem;
            v.aval.push_back(std::move(*elem));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in cook_manifest.json"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated array in cook_manifest.json"));
    }

    Result<ManifestJson> parse_object(uint32_t depth) {
        ++pos_;
        ManifestJson v;
        v.kind = ManifestJson::Kind::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in cook_manifest.json"));
            }
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            for (size_t oi = 0u; oi < v.okeys.size(); ++oi) {
                if (v.okeys[oi] == *key) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        "Duplicate key in cook_manifest.json object: " + *key));
                }
            }
            v.okeys.push_back(std::move(*key));
            v.ovals.push_back(std::move(*val));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in cook_manifest.json"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated object in cook_manifest.json"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

std::string compute_relative_cooked_uri(const std::string& from_cooked_rel,
                                        const std::string& target_cooked_rel) {
    const fs::path from_dir = fs::path(from_cooked_rel).parent_path();
    const fs::path tgt(target_cooked_rel);
    if (from_dir.empty()) {
        return tgt.lexically_normal().generic_string();
    }
    const fs::path rel = tgt.lexically_relative(from_dir);
    if (rel.empty()) {
        return tgt.filename().generic_string();
    }
    return rel.lexically_normal().generic_string();
}

std::string rewrite_text_uris_for_cooked_bundle(
    std::string_view original_text,
    const std::vector<AssetDependencyEdge>& edges,
    const std::string& this_cooked_rel,
    const std::unordered_map<std::string, std::string>& cooked_rel_by_uri) {
    struct SpanPatch {
        size_t begin = 0u;
        size_t end = 0u;
        std::string replacement;
    };
    std::vector<SpanPatch> patches;
    patches.reserve(edges.size());
    for (const AssetDependencyEdge& e : edges) {
        if (!e.resolved || !e.has_span || e.target_uri.empty()) continue;
        if (e.span_begin > e.span_end || e.span_end > original_text.size()) continue;
        auto it = cooked_rel_by_uri.find(e.target_uri);
        if (it == cooked_rel_by_uri.end()) continue;
        const std::string rel_uri = compute_relative_cooked_uri(this_cooked_rel, it->second);
        patches.push_back(SpanPatch{e.span_begin, e.span_end, json_escape(rel_uri)});
    }
    if (patches.empty()) {
        return std::string(original_text);
    }
    std::sort(patches.begin(), patches.end(), [](const SpanPatch& a, const SpanPatch& b) {
        if (a.begin != b.begin) return a.begin < b.begin;
        return a.end < b.end;
    });

    std::string out;
    out.reserve(original_text.size() + 64u);
    size_t cursor = 0u;
    for (const SpanPatch& sp : patches) {
        if (sp.begin < cursor) {
            continue; // skip overlapping duplicate spans defensively
        }
        out.append(original_text.substr(cursor, sp.begin - cursor));
        out.append(sp.replacement);
        cursor = sp.end;
    }
    if (cursor < original_text.size()) {
        out.append(original_text.substr(cursor));
    }
    return out;
}

Result<std::string> read_all_file_bytes(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed to open file: " + p.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return std::unexpected(make_error(ErrorCode::IoError, "I/O error reading file: " + p.string()));
    }
    return oss.str();
}

Status ensure_parent_dir(const fs::path& file_path) {
    if (!file_path.has_parent_path()) return {};
    std::error_code ec;
    fs::create_directories(file_path.parent_path(), ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed creating directory '" + file_path.parent_path().string() + "': " + ec.message()));
    }
    return {};
}

fs::path make_atomic_tmp_path(const fs::path& dst_path) {
    const uint64_t seq = g_atomic_cook_seq.fetch_add(1ULL, std::memory_order_relaxed);
    fs::path tmp = dst_path;
    tmp += std::format(".{}.{}.tmp", core::os_pid(), seq);
    return tmp;
}

Result<CookManifestEntry> cook_graph_node_to_bundle(
    const AssetDependencyNode& node,
    const std::string& cooked_rel_path,
    uint32_t cooker_abi_version,
    const fs::path& out_dir,
    const std::unordered_map<std::string, std::string>& cooked_rel_by_uri) {
    CookManifestEntry entry{};
    entry.asset_id = node.asset_id;
    entry.uri = node.uri;
    entry.type = node.type;
    entry.content_sha256 = node.content_sha256;
    entry.import_settings_sha256 = node.import_settings_sha256;
    entry.transitive_sha256 = node.transitive_sha256;
    entry.cooker_abi_version = cooker_abi_version;
    entry.cooked_rel_path = cooked_rel_path;
    entry.dependencies = node.dependencies;

    if (auto st = verify_contained_bundle_path(out_dir, cooked_rel_path); !st) {
        return std::unexpected(st.error());
    }

    const fs::path dst_path = out_dir / fs::path(cooked_rel_path);
    if (auto st = ensure_parent_dir(dst_path); !st) {
        return std::unexpected(st.error());
    }

    if (node.type == AssetType::Mesh) {
        auto mesh_res = load_source_mesh_file(node.abs_path);
        if (!mesh_res) {
            return std::unexpected(mesh_res.error());
        }
        MeshData mesh = std::move(*mesh_res);
        const float scale = node.effective_meta.mesh.mesh_scale;
        if (std::isfinite(scale) && scale > 0.0f && std::abs(scale - 1.0f) > 1e-6f) {
            for (PackedVertex& v : mesh.vertices) {
                v.pos[0] *= scale;
                v.pos[1] *= scale;
                v.pos[2] *= scale;
            }
        }
        if (node.effective_meta.mesh.recompute_normals) {
            recompute_smooth_normals(mesh);
        }
        compute_mesh_bounds(mesh);

        const fs::path tmp_path = make_atomic_tmp_path(dst_path);
        if (auto st = save_stmesh(tmp_path, mesh); !st) {
            std::error_code rm_ec;
            fs::remove(tmp_path, rm_ec);
            return std::unexpected(st.error());
        }
        if (auto st = core::os_atomic_replace_file(tmp_path, dst_path); !st) {
            std::error_code rm_ec;
            fs::remove(tmp_path, rm_ec);
            return std::unexpected(st.error());
        }
        entry.vertex_count = static_cast<uint32_t>(mesh.vertices.size());
        entry.index_count = static_cast<uint32_t>(mesh.indices.size());
    } else if (node.type == AssetType::Texture) {
        const TextureImportSettings& tset = node.effective_meta.texture;
        auto tex_res = load_source_texture_file(node.abs_path, tset.srgb);
        if (!tex_res) {
            return std::unexpected(tex_res.error());
        }
        auto comp_res = compress_texture_mipchain(*tex_res, tset);
        if (!comp_res) {
            return std::unexpected(comp_res.error());
        }
        TextureData cooked_tex = std::move(*comp_res);

        const fs::path tmp_path = make_atomic_tmp_path(dst_path);
        if (auto st = save_sttex(tmp_path, cooked_tex); !st) {
            std::error_code rm_ec;
            fs::remove(tmp_path, rm_ec);
            return std::unexpected(st.error());
        }
        if (auto st = core::os_atomic_replace_file(tmp_path, dst_path); !st) {
            std::error_code rm_ec;
            fs::remove(tmp_path, rm_ec);
            return std::unexpected(st.error());
        }
        entry.texture_format = cooked_tex.format;
        entry.srgb = cooked_tex.srgb;
        entry.width = cooked_tex.width;
        entry.height = cooked_tex.height;
        entry.mip_levels = cooked_tex.mip_levels;
    } else if (node.type == AssetType::Custom) {
        const std::string ext = to_lower_ascii(node.abs_path.extension().string());
        if (auto importer = global_custom_asset_importers().find(ext)) {
            const fs::path parent_out = dst_path.parent_path();
            const std::string stem = sanitize_stem(dst_path.stem().string());
            auto imp_res = (*importer)(node.abs_path, parent_out, stem);
            if (!imp_res) {
                return std::unexpected(imp_res.error());
            }
            std::error_code ec;
            if (imp_res->empty() || !fs::is_regular_file(*imp_res, ec) || ec) {
                return std::unexpected(make_error(
                    ErrorCode::PluginError,
                    "Custom asset importer returned missing file: " + imp_res->string()));
            }
            if (canon_or_abs_cook(*imp_res) != canon_or_abs_cook(dst_path)) {
                auto bytes_res = read_all_file_bytes(*imp_res);
                if (!bytes_res) return std::unexpected(bytes_res.error());
                if (auto st = core::os_write_file_atomic_durable(dst_path, *bytes_res, "cook"); !st) {
                    return std::unexpected(st.error());
                }
                fs::remove(*imp_res, ec);
            }
        } else {
            auto bytes_res = read_all_file_bytes(node.abs_path);
            if (!bytes_res) return std::unexpected(bytes_res.error());
            if (auto st = core::os_write_file_atomic_durable(dst_path, *bytes_res, "cook"); !st) {
                return std::unexpected(st.error());
            }
        }
    } else {
        auto bytes_res = read_all_file_bytes(node.abs_path);
        if (!bytes_res) {
            return std::unexpected(bytes_res.error());
        }
        bool has_rewritable_spans = false;
        for (const AssetDependencyEdge& e : node.edges) {
            if (e.resolved && e.has_span) {
                has_rewritable_spans = true;
                break;
            }
        }
        if (has_rewritable_spans) {
            const std::string rewritten = rewrite_text_uris_for_cooked_bundle(
                *bytes_res, node.edges, cooked_rel_path, cooked_rel_by_uri);
            if (auto st = core::os_write_file_atomic_durable(dst_path, rewritten, "cook"); !st) {
                return std::unexpected(st.error());
            }
        } else {
            if (auto st = core::os_write_file_atomic_durable(dst_path, *bytes_res, "cook"); !st) {
                return std::unexpected(st.error());
            }
        }
    }

    std::error_code sz_ec;
    entry.cooked_bytes = fs::file_size(dst_path, sz_ec);
    if (sz_ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed querying cooked file size '" + dst_path.string() + "': " + sz_ec.message()));
    }
    auto csha = sha256_file_hex(dst_path);
    if (!csha) {
        return std::unexpected(csha.error());
    }
    entry.cooked_sha256 = std::move(*csha);
    return entry;
}

} // namespace

std::string_view incremental_cook_reason_to_string(IncrementalCookReason reason) noexcept {
    switch (reason) {
        case IncrementalCookReason::CacheHit:              return "cache_hit";
        case IncrementalCookReason::ColdMiss:              return "cold_miss";
        case IncrementalCookReason::CleanRebuild:          return "clean";
        case IncrementalCookReason::ContentChanged:        return "content_changed";
        case IncrementalCookReason::ImportSettingsChanged: return "settings_changed";
        case IncrementalCookReason::TransitiveDepChanged:  return "transitive_dep_changed";
        case IncrementalCookReason::CookerAbiChanged:      return "abi_changed";
        case IncrementalCookReason::CookedFileMissing:     return "cooked_missing";
        case IncrementalCookReason::CookedFileCorrupt:     return "cooked_corrupt";
        case IncrementalCookReason::OutputPathChanged:     return "output_path_changed";
    }
    return "unknown";
}

std::string serialize_cook_manifest_json(const CookManifest& manifest, int indent) {
    const int step = std::max(0, indent);
    const std::string i1 = manifest_indent(step);
    const std::string i2 = manifest_indent(step * 2);
    const std::string i3 = manifest_indent(step * 3);
    const std::string i4 = manifest_indent(step * 4);
    const char nl = (step > 0) ? '\n' : ' ';

    std::vector<const CookManifestEntry*> sorted;
    sorted.reserve(manifest.entries.size());
    for (const CookManifestEntry& e : manifest.entries) {
        sorted.push_back(&e);
    }
    std::sort(sorted.begin(), sorted.end(), [](const CookManifestEntry* a, const CookManifestEntry* b) {
        return a->uri < b->uri;
    });

    std::ostringstream oss;
    oss << "{" << nl;
    oss << i1 << "\"schema_version\": " << manifest.schema_version << "," << nl;
    oss << i1 << "\"cooker_abi_version\": " << manifest.cooker_abi_version << "," << nl;
    oss << i1 << "\"project_root\": \"" << json_escape(manifest.project_root) << "\"," << nl;

    oss << i1 << "\"root_uris\": [";
    if (!manifest.root_uris.empty()) {
        oss << nl;
        for (size_t r = 0u; r < manifest.root_uris.size(); ++r) {
            oss << i2 << "\"" << json_escape(manifest.root_uris[r]) << "\"";
            if (r + 1u < manifest.root_uris.size()) oss << ",";
            oss << nl;
        }
        oss << i1;
    }
    oss << "]," << nl;

    oss << i1 << "\"entries\": [";
    if (!sorted.empty()) {
        oss << nl;
        for (size_t idx = 0u; idx < sorted.size(); ++idx) {
            const CookManifestEntry& e = *sorted[idx];
            oss << i2 << "{" << nl;
            oss << i3 << "\"asset_id\": \"" << json_escape(e.asset_id) << "\"," << nl;
            oss << i3 << "\"uri\": \"" << json_escape(e.uri) << "\"," << nl;
            oss << i3 << "\"type\": \"" << asset_type_to_string(e.type) << "\"," << nl;
            oss << i3 << "\"content_sha256\": \"" << e.content_sha256 << "\"," << nl;
            oss << i3 << "\"import_settings_sha256\": \"" << e.import_settings_sha256 << "\"," << nl;
            oss << i3 << "\"transitive_sha256\": \"" << e.transitive_sha256 << "\"," << nl;
            oss << i3 << "\"cooker_abi_version\": " << e.cooker_abi_version << "," << nl;
            oss << i3 << "\"cooked_rel_path\": \"" << json_escape(e.cooked_rel_path) << "\"," << nl;
            oss << i3 << "\"cooked_sha256\": \"" << e.cooked_sha256 << "\"," << nl;
            oss << i3 << "\"cooked_bytes\": " << e.cooked_bytes << "," << nl;
            oss << i3 << "\"texture_format\": \"" << tex_format_str(e.texture_format) << "\"," << nl;
            oss << i3 << "\"srgb\": " << (e.srgb ? "true" : "false") << "," << nl;
            oss << i3 << "\"width\": " << e.width << "," << nl;
            oss << i3 << "\"height\": " << e.height << "," << nl;
            oss << i3 << "\"mip_levels\": " << e.mip_levels << "," << nl;
            oss << i3 << "\"vertex_count\": " << e.vertex_count << "," << nl;
            oss << i3 << "\"index_count\": " << e.index_count << "," << nl;
            oss << i3 << "\"dependencies\": [";
            if (!e.dependencies.empty()) {
                oss << nl;
                for (size_t di = 0u; di < e.dependencies.size(); ++di) {
                    oss << i4 << "\"" << json_escape(e.dependencies[di]) << "\"";
                    if (di + 1u < e.dependencies.size()) oss << ",";
                    oss << nl;
                }
                oss << i3;
            }
            oss << "]" << nl;
            oss << i2 << "}" << (idx + 1u < sorted.size() ? "," : "") << nl;
        }
        oss << i1;
    }
    oss << "]" << nl;
    oss << "}";
    return oss.str();
}

Result<CookManifest> parse_cook_manifest_json(std::string_view json_text) {
    StrictManifestJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    if (root_res->kind != ManifestJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "cook_manifest.json root must be an object"));
    }

    auto verify_manifest_keys = [](const ManifestJson& obj,
                                   std::initializer_list<std::string_view> allowed,
                                   std::string_view ctx) -> Status {
        for (const std::string& k : obj.okeys) {
            bool found = false;
            for (std::string_view a : allowed) {
                if (k == a) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    "Unknown key '" + k + "' in cook_manifest.json (" + std::string(ctx) + ")"));
            }
        }
        return {};
    };

    if (auto st = verify_manifest_keys(
            *root_res,
            {"schema_version", "cooker_abi_version", "project_root", "root_uris", "entries"},
            "root"); !st) {
        return std::unexpected(st.error());
    }

    const ManifestJson* sv = root_res->find("schema_version");
    const ManifestJson* abi = root_res->find("cooker_abi_version");
    const ManifestJson* pr = root_res->find("project_root");
    const ManifestJson* roots = root_res->find("root_uris");
    const ManifestJson* entries = root_res->find("entries");

    if (!sv || sv->kind != ManifestJson::Kind::Number || !sv->is_uint ||
        sv->uval != static_cast<uint64_t>(kCookManifestSchemaVersion)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unsupported or missing cook_manifest schema_version"));
    }
    if (!abi || abi->kind != ManifestJson::Kind::Number || !abi->is_uint ||
        abi->uval > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid cooker_abi_version in cook_manifest.json"));
    }
    if (!pr || pr->kind != ManifestJson::Kind::String) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing project_root in cook_manifest.json"));
    }
    if (!roots || roots->kind != ManifestJson::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing root_uris array in cook_manifest.json"));
    }
    if (!entries || entries->kind != ManifestJson::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing entries array in cook_manifest.json"));
    }

    CookManifest m{};
    m.schema_version = static_cast<uint32_t>(sv->uval);
    m.cooker_abi_version = static_cast<uint32_t>(abi->uval);
    m.project_root = pr->sval;

    m.root_uris.reserve(roots->aval.size());
    for (const ManifestJson& r : roots->aval) {
        if (r.kind != ManifestJson::Kind::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Non-string entry in cook_manifest root_uris"));
        }
        m.root_uris.push_back(r.sval);
    }

    std::unordered_set<std::string> seen_uris;
    m.entries.reserve(entries->aval.size());
    for (const ManifestJson& ej : entries->aval) {
        if (ej.kind != ManifestJson::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Entry in cook_manifest.json must be an object"));
        }
        if (auto st = verify_manifest_keys(
                ej,
                {"asset_id", "uri", "type", "content_sha256", "import_settings_sha256",
                 "transitive_sha256", "cooker_abi_version", "cooked_rel_path",
                 "cooked_sha256", "cooked_bytes", "texture_format", "srgb",
                 "width", "height", "mip_levels", "vertex_count", "index_count",
                 "dependencies"},
                "entry"); !st) {
            return std::unexpected(st.error());
        }
        const ManifestJson* aid = ej.find("asset_id");
        const ManifestJson* uri = ej.find("uri");
        const ManifestJson* typ = ej.find("type");
        const ManifestJson* csha = ej.find("content_sha256");
        const ManifestJson* isha = ej.find("import_settings_sha256");
        const ManifestJson* tsha = ej.find("transitive_sha256");
        const ManifestJson* eabi = ej.find("cooker_abi_version");
        const ManifestJson* crp = ej.find("cooked_rel_path");
        const ManifestJson* ksha = ej.find("cooked_sha256");
        const ManifestJson* kbytes = ej.find("cooked_bytes");

        if (!aid || aid->kind != ManifestJson::Kind::String || aid->sval.empty() ||
            !uri || uri->kind != ManifestJson::Kind::String || uri->sval.empty() ||
            !typ || typ->kind != ManifestJson::Kind::String ||
            !csha || csha->kind != ManifestJson::Kind::String || !is_valid_sha256_hex(csha->sval) ||
            !isha || isha->kind != ManifestJson::Kind::String || !is_valid_sha256_hex(isha->sval) ||
            !tsha || tsha->kind != ManifestJson::Kind::String || !is_valid_sha256_hex(tsha->sval) ||
            !eabi || eabi->kind != ManifestJson::Kind::Number || !eabi->is_uint ||
            eabi->uval > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
            !crp || crp->kind != ManifestJson::Kind::String || !is_safe_relative_bundle_path(crp->sval) ||
            !ksha || ksha->kind != ManifestJson::Kind::String || !is_valid_sha256_hex(ksha->sval) ||
            !kbytes || kbytes->kind != ManifestJson::Kind::Number || !kbytes->is_uint) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Malformed entry in cook_manifest.json"));
        }
        if (!seen_uris.insert(uri->sval).second) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Duplicate URI in cook_manifest.json: " + uri->sval));
        }

        CookManifestEntry e{};
        e.asset_id = aid->sval;
        e.uri = uri->sval;
        e.type = parse_asset_type(typ->sval);
        e.content_sha256 = to_lower_ascii(csha->sval);
        e.import_settings_sha256 = to_lower_ascii(isha->sval);
        e.transitive_sha256 = to_lower_ascii(tsha->sval);
        e.cooker_abi_version = static_cast<uint32_t>(eabi->uval);
        e.cooked_rel_path = crp->sval;
        e.cooked_sha256 = to_lower_ascii(ksha->sval);
        e.cooked_bytes = kbytes->uval;

        if (const ManifestJson* tf = ej.find("texture_format"); tf && tf->kind == ManifestJson::Kind::String) {
            e.texture_format = parse_tex_format_str(tf->sval);
        }
        if (const ManifestJson* sb = ej.find("srgb"); sb && sb->kind == ManifestJson::Kind::Bool) {
            e.srgb = sb->bval;
        }
        if (const ManifestJson* w = ej.find("width"); w && w->kind == ManifestJson::Kind::Number && w->is_uint) {
            e.width = static_cast<uint32_t>(w->uval);
        }
        if (const ManifestJson* h = ej.find("height"); h && h->kind == ManifestJson::Kind::Number && h->is_uint) {
            e.height = static_cast<uint32_t>(h->uval);
        }
        if (const ManifestJson* ml = ej.find("mip_levels"); ml && ml->kind == ManifestJson::Kind::Number && ml->is_uint) {
            e.mip_levels = static_cast<uint32_t>(ml->uval);
        }
        if (const ManifestJson* vc = ej.find("vertex_count"); vc && vc->kind == ManifestJson::Kind::Number && vc->is_uint) {
            e.vertex_count = static_cast<uint32_t>(vc->uval);
        }
        if (const ManifestJson* ic = ej.find("index_count"); ic && ic->kind == ManifestJson::Kind::Number && ic->is_uint) {
            e.index_count = static_cast<uint32_t>(ic->uval);
        }
        if (const ManifestJson* deps = ej.find("dependencies"); deps && deps->kind == ManifestJson::Kind::Array) {
            e.dependencies.reserve(deps->aval.size());
            for (const ManifestJson& d : deps->aval) {
                if (d.kind != ManifestJson::Kind::String) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Non-string dependency in cook_manifest.json"));
                }
                e.dependencies.push_back(d.sval);
            }
        }
        m.entries.push_back(std::move(e));
    }

    return m;
}

Status save_cook_manifest_atomic(const fs::path& manifest_path, const CookManifest& manifest) {
    if (manifest_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty manifest_path for save_cook_manifest_atomic"));
    }
    if (auto st = ensure_parent_dir(manifest_path); !st) {
        return st;
    }
    const std::string payload = serialize_cook_manifest_json(manifest, 2) + "\n";
    return core::os_write_file_atomic_durable(manifest_path, payload, "cook_manifest");
}

Result<CookManifest> load_cook_manifest(const fs::path& manifest_path) {
    auto bytes = read_all_file_bytes(manifest_path);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return parse_cook_manifest_json(*bytes);
}

Result<IncrementalCookReport> cook_incremental(const IncrementalCookConfig& config) {
    const auto t0 = std::chrono::steady_clock::now();

    fs::path project_root = config.project_root;
    if (project_root.empty()) {
        if (config.root_scenes.empty()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "cook_incremental requires project_root or at least one root scene"));
        }
        project_root = AssetDependencyGraph::infer_project_root(config.root_scenes);
    }

    std::error_code ec;
    if (!fs::exists(project_root, ec) || ec || !fs::is_directory(project_root, ec) || ec) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Project root directory not found: " + project_root.string()));
    }
    project_root = canon_or_abs_cook(project_root);

    fs::path out_dir = config.out_dir;
    fs::path cache_dir = config.cache_dir;
    if (out_dir.empty() && cache_dir.empty()) {
        cache_dir = project_root / ".stratum_cache";
        out_dir = cache_dir / "cooked_bundle";
    } else if (out_dir.empty()) {
        out_dir = cache_dir / "cooked_bundle";
    } else if (cache_dir.empty()) {
        cache_dir = out_dir;
    }
    out_dir = canon_or_abs_cook(out_dir);
    cache_dir = canon_or_abs_cook(cache_dir);

    if (out_dir == project_root) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Cook output directory must not be the same as project_root (would overwrite source assets)"));
    }

    DependencyGraphBuildOptions gopts{};
    gopts.project_root = project_root;
    gopts.root_assets = config.root_scenes;
    gopts.exclude_dirs = {out_dir, cache_dir};
    gopts.scan_project_for_orphans = config.scan_orphans;
    gopts.auto_discover_scenes_if_empty = true;
    gopts.compression_override = config.compression_override;

    auto graph_res = AssetDependencyGraph::build(gopts);
    if (!graph_res) {
        return std::unexpected(graph_res.error());
    }

    const uint32_t eff_abi = (config.cooker_abi_version_override != 0u)
        ? config.cooker_abi_version_override
        : kCookerAbiVersion;

    IncrementalCookReport report{};
    report.project_root = project_root;
    report.out_dir = out_dir;
    report.cache_dir = cache_dir;
    report.manifest_path = cache_dir / "cook_manifest.json";
    report.dry_run = config.dry_run;
    report.incremental = config.incremental && !config.clean;
    report.clean = config.clean;
    report.graph = std::move(*graph_res);

    // Cycles ALWAYS fail cooking cleanly (never infinite loop, never corrupt disk)
    if (report.graph.diagnostics().has_cycles()) {
        std::ostringstream msg;
        msg << "Dependency cycle detected (" << report.graph.diagnostics().cycles.size() << "): ";
        const auto& first_path = report.graph.diagnostics().cycles.front().path;
        for (size_t i = 0u; i < first_path.size(); ++i) {
            if (i > 0u) msg << " -> ";
            msg << first_path[i];
        }
        report.ok = false;
        report.error_code = ErrorCode::ValidationError;
        report.error_message = msg.str();
        report.stats.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return report;
    }

    // Missing dependencies fail cleanly under --strict
    if (config.strict && report.graph.diagnostics().has_missing_dependencies()) {
        const MissingDependencyDiagnostic& first_miss =
            report.graph.diagnostics().missing_dependencies.front();
        report.ok = false;
        report.error_code = ErrorCode::NotFound;
        report.error_message = std::format(
            "Missing asset dependency ({} total): '{}' field '{}' references missing '{}'",
            report.graph.diagnostics().missing_dependencies.size(),
            first_miss.referencing_uri,
            first_miss.field,
            first_miss.missing_uri);
        report.stats.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return report;
    }

    // Load previous persistent cook_manifest.json (quarantining corrupt manifests!)
    std::unordered_map<std::string, CookManifestEntry> prev_entries;
    if (fs::exists(report.manifest_path, ec) && !ec) {
        auto loaded_man = load_cook_manifest(report.manifest_path);
        if (loaded_man) {
            if (config.clean && !config.dry_run) {
                // Remove previously tracked cooked outputs safely inside out_dir (rejecting symlink escapes!)
                for (const CookManifestEntry& old_e : loaded_man->entries) {
                    if (auto vst = verify_contained_bundle_path(out_dir, old_e.cooked_rel_path); vst) {
                        std::error_code rm_ec;
                        fs::remove(out_dir / fs::path(old_e.cooked_rel_path), rm_ec);
                    }
                }
            } else if (!config.clean) {
                for (CookManifestEntry& prev_e : loaded_man->entries) {
                    prev_entries.emplace(prev_e.uri, std::move(prev_e));
                }
            }
        } else {
            // Corrupt manifest: quarantine atomically and rebuild cleanly!
            report.manifest_quarantined = true;
            if (!config.dry_run) {
                const uint64_t qseq = g_atomic_cook_seq.fetch_add(1ULL, std::memory_order_relaxed);
                fs::path quarantine_path = report.manifest_path;
                quarantine_path += std::format(".corrupt.{}.{}", core::os_pid(), qseq);
                if (auto qst = core::os_atomic_replace_file(report.manifest_path, quarantine_path); qst) {
                    report.quarantined_manifest_path = quarantine_path;
                } else {
                    std::error_code rm_ec;
                    fs::remove(report.manifest_path, rm_ec);
                }
                log_warn("AssetCooker",
                         "Quarantined corrupt cook_manifest.json ({}) and rebuilding cleanly",
                         loaded_man.error().message);
            }
        }
    }

    if (!config.dry_run) {
        fs::create_directories(out_dir, ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating cook out_dir '" + out_dir.string() + "': " + ec.message()));
        }
        fs::create_directories(cache_dir, ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating cook cache_dir '" + cache_dir.string() + "': " + ec.message()));
        }
    }

    // Determine deterministic cooked_rel_path for every reachable node in leaves-first topological order
    const std::vector<std::string> topo_uris = report.graph.reachable_topological_order();
    std::unordered_map<std::string, std::string> cooked_rel_by_uri;
    cooked_rel_by_uri.reserve(topo_uris.size());
    std::unordered_set<std::string> used_cooked_paths;
    used_cooked_paths.reserve(topo_uris.size());

    // Compute paths in canonical sorted URI order so collision disambiguation is order-independent.
    // External assets referenced outside project_root (e.g. "../ext/foo.ppm") are deterministically
    // remapped under `_external/` so cooked outputs NEVER escape out_dir!
    std::vector<std::string> sorted_reachable = topo_uris;
    std::sort(sorted_reachable.begin(), sorted_reachable.end());
    for (const std::string& uri : sorted_reachable) {
        const AssetDependencyNode* nd = report.graph.find_node(uri);
        if (!nd) continue;
        fs::path rel(uri);
        if (nd->type == AssetType::Mesh) {
            rel.replace_extension(".stmesh");
        } else if (nd->type == AssetType::Texture) {
            rel.replace_extension(".sttex");
        }
        std::string candidate = rel.lexically_normal().generic_string();
        if (!is_safe_relative_bundle_path(candidate)) {
            const std::string uri_hash = sha256_hex(nd->uri).substr(0u, 12u);
            const std::string safe_stem = sanitize_stem(rel.stem().string());
            const std::string safe_ext = sanitize_ext_chars(rel.extension().string());
            candidate = "_external/" + safe_stem + "_" + uri_hash + safe_ext;
        }
        if (!used_cooked_paths.insert(candidate).second) {
            const std::string short_id = nd->asset_id.size() >= 8u
                ? nd->asset_id.substr(0u, 8u)
                : nd->asset_id;
            const fs::path cand_p(candidate);
            fs::path disambig = cand_p.parent_path() /
                (cand_p.stem().string() + "_" + short_id + cand_p.extension().string());
            candidate = disambig.lexically_normal().generic_string();
            uint32_t collision_seq = 1u;
            while (!used_cooked_paths.insert(candidate).second && collision_seq < 10000u) {
                fs::path disambig2 = cand_p.parent_path() /
                    (cand_p.stem().string() + "_" + short_id + "_" + std::to_string(collision_seq++) +
                     cand_p.extension().string());
                candidate = disambig2.lexically_normal().generic_string();
            }
        }
        if (!is_safe_relative_bundle_path(candidate)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Unable to derive safe cooked bundle path for asset: " + uri));
        }
        cooked_rel_by_uri.emplace(uri, std::move(candidate));
    }

    // Process every reachable node in bottom-up topological order (leaves first -> root scenes last)
    report.items.reserve(topo_uris.size());
    CookManifest next_manifest{};
    next_manifest.schema_version = kCookManifestSchemaVersion;
    next_manifest.cooker_abi_version = eff_abi;
    next_manifest.project_root = ".";
    next_manifest.root_uris = report.graph.root_uris();
    next_manifest.entries.reserve(topo_uris.size());

    for (const std::string& uri : topo_uris) {
        const AssetDependencyNode* nd = report.graph.find_node(uri);
        if (!nd) continue;
        const std::string& expected_rel = cooked_rel_by_uri.at(uri);

        // Enforce strict containment & symlink-escape refusal before reading/hashing/writing ANY path
        if (auto cst = verify_contained_bundle_path(out_dir, expected_rel); !cst) {
            ++report.stats.failed_count;
            report.ok = false;
            report.error_code = cst.error().code;
            report.error_message = cst.error().message;
            report.stats.total_assets = static_cast<uint32_t>(topo_uris.size());
            report.stats.elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return report;
        }

        IncrementalCookReason reason = IncrementalCookReason::ColdMiss;
        const CookManifestEntry* prev = nullptr;

        if (config.clean) {
            reason = IncrementalCookReason::CleanRebuild;
        } else if (!config.incremental) {
            reason = IncrementalCookReason::CleanRebuild;
        } else {
            auto pit = prev_entries.find(uri);
            if (pit == prev_entries.end()) {
                reason = IncrementalCookReason::ColdMiss;
            } else {
                prev = &pit->second;
                bool dep_output_path_changed = (prev->dependencies != nd->dependencies);
                if (!dep_output_path_changed) {
                    for (const std::string& dep_uri : nd->dependencies) {
                        auto dit_prev = prev_entries.find(dep_uri);
                        auto dit_new = cooked_rel_by_uri.find(dep_uri);
                        if (dit_prev == prev_entries.end() || dit_new == cooked_rel_by_uri.end() ||
                            dit_prev->second.cooked_rel_path != dit_new->second) {
                            dep_output_path_changed = true;
                            break;
                        }
                    }
                }
                if (prev->cooker_abi_version != eff_abi) {
                    reason = IncrementalCookReason::CookerAbiChanged;
                } else if (prev->content_sha256 != nd->content_sha256) {
                    reason = IncrementalCookReason::ContentChanged;
                } else if (prev->import_settings_sha256 != nd->import_settings_sha256) {
                    reason = IncrementalCookReason::ImportSettingsChanged;
                } else if (prev->transitive_sha256 != nd->transitive_sha256 || dep_output_path_changed) {
                    reason = IncrementalCookReason::TransitiveDepChanged;
                } else if (prev->cooked_rel_path != expected_rel) {
                    reason = IncrementalCookReason::OutputPathChanged;
                } else {
                    const fs::path cooked_file = out_dir / fs::path(prev->cooked_rel_path);
                    std::error_code fec;
                    if (!fs::exists(cooked_file, fec) || fec || !fs::is_regular_file(cooked_file, fec) || fec) {
                        reason = IncrementalCookReason::CookedFileMissing;
                    } else {
                        const uint64_t disk_sz = fs::file_size(cooked_file, fec);
                        if (fec || disk_sz != prev->cooked_bytes) {
                            reason = IncrementalCookReason::CookedFileCorrupt;
                        } else {
                            auto disk_sha = sha256_file_hex(cooked_file);
                            if (!disk_sha || *disk_sha != prev->cooked_sha256) {
                                reason = IncrementalCookReason::CookedFileCorrupt;
                            } else {
                                reason = IncrementalCookReason::CacheHit;
                            }
                        }
                    }
                }
            }
        }

        IncrementalCookItemReport item{};
        item.reason = reason;

        if (reason == IncrementalCookReason::CacheHit && prev != nullptr) {
            item.cache_hit = true;
            item.cooked = false;
            item.entry = *prev;
            item.entry.asset_id = nd->asset_id;
            item.entry.dependencies = nd->dependencies;
            ++report.stats.cache_hits;
            ++report.stats.skipped_up_to_date;
            report.stats.total_cooked_bytes += item.entry.cooked_bytes;
        } else if (config.dry_run) {
            item.cache_hit = false;
            item.cooked = true; // planned to cook
            item.entry.asset_id = nd->asset_id;
            item.entry.uri = nd->uri;
            item.entry.type = nd->type;
            item.entry.content_sha256 = nd->content_sha256;
            item.entry.import_settings_sha256 = nd->import_settings_sha256;
            item.entry.transitive_sha256 = nd->transitive_sha256;
            item.entry.cooker_abi_version = eff_abi;
            item.entry.cooked_rel_path = expected_rel;
            item.entry.dependencies = nd->dependencies;
            ++report.stats.cooked_count;
        } else {
            auto cooked_res = cook_graph_node_to_bundle(
                *nd, expected_rel, eff_abi, out_dir, cooked_rel_by_uri);
            if (!cooked_res) {
                ++report.stats.failed_count;
                report.ok = false;
                report.error_code = cooked_res.error().code;
                report.error_message = "Failed cooking '" + nd->uri + "': " + cooked_res.error().message;
                report.stats.total_assets = static_cast<uint32_t>(topo_uris.size());
                report.stats.elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                return report;
            }
            item.cache_hit = false;
            item.cooked = true;
            item.entry = std::move(*cooked_res);
            ++report.stats.cooked_count;
            report.stats.total_cooked_bytes += item.entry.cooked_bytes;
        }

        next_manifest.entries.push_back(item.entry);
        report.by_uri.emplace(item.entry.uri, report.items.size());
        report.items.push_back(std::move(item));
    }

    report.stats.total_assets = static_cast<uint32_t>(report.items.size());
    if (report.stats.total_assets > 0u) {
        report.stats.cache_hit_rate =
            static_cast<double>(report.stats.cache_hits) /
            static_cast<double>(report.stats.total_assets);
    }

    std::sort(next_manifest.entries.begin(), next_manifest.entries.end(),
              [](const CookManifestEntry& a, const CookManifestEntry& b) {
                  return a.uri < b.uri;
              });

    if (!config.dry_run) {
        if (auto st = save_cook_manifest_atomic(report.manifest_path, next_manifest); !st) {
            return std::unexpected(st.error());
        }
        const fs::path bundle_manifest_path = out_dir / "cook_manifest.json";
        if (bundle_manifest_path != report.manifest_path) {
            if (auto st = save_cook_manifest_atomic(bundle_manifest_path, next_manifest); !st) {
                return std::unexpected(st.error());
            }
        }
    }

    report.manifest = std::move(next_manifest);
    report.ok = (report.stats.failed_count == 0u);
    report.error_code = report.ok ? ErrorCode::Ok : ErrorCode::Internal;
    report.stats.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return report;
}

} // namespace stratum::assets
