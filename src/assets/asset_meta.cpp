#include "stratum/assets/asset_meta.hpp"

#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>

namespace stratum::assets {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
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
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += std::format("\\u{:04x}", static_cast<uint32_t>(c));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// Self-contained lightweight JSON DOM used inside stratum_assets (zero dependency on stratum_scene).
struct MiniJson {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<MiniJson> aval;
    std::unordered_map<std::string, MiniJson> oval;

    [[nodiscard]] const MiniJson* find(std::string_view k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = oval.find(std::string(k));
        return it != oval.end() ? &it->second : nullptr;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) : src_(src) {}

    Result<MiniJson> parse() {
        skip_ws();
        auto val = parse_value();
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing characters in .stmeta JSON"));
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

    Result<MiniJson> parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected EOF in .stmeta JSON"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            MiniJson v;
            v.kind = MiniJson::Kind::String;
            v.sval = std::move(*s);
            return v;
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4;
            MiniJson v;
            v.kind = MiniJson::Kind::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5;
            MiniJson v;
            v.kind = MiniJson::Kind::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4;
            return MiniJson{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected token in .stmeta JSON"));
    }

    Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in .stmeta JSON"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated string escape in .stmeta JSON"));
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
                        if (pos_ + 4 > src_.size()) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated \\u escape in .stmeta JSON"));
                        }
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const int n = hex_nibble(src_[pos_++]);
                            if (n < 0) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid \\u hex escape"));
                            }
                            cp = (cp << 4) | static_cast<uint32_t>(n);
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else {
                            out.push_back('?');
                        }
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid escape in .stmeta JSON"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in .stmeta JSON"));
    }

    Result<MiniJson> parse_number() {
        const size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && (std::isdigit(static_cast<unsigned char>(src_[pos_])) ||
                                      src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E' ||
                                      src_[pos_] == '+' || src_[pos_] == '-')) {
            if ((src_[pos_] == '+' || src_[pos_] == '-') &&
                (pos_ == start || (src_[pos_ - 1] != 'e' && src_[pos_ - 1] != 'E'))) {
                break;
            }
            ++pos_;
        }
        double val = 0.0;
        const std::string_view tok = src_.substr(start, pos_ - start);
        const auto [ptr, ec] = stratum::core::from_chars_fp(tok.data(), tok.data() + tok.size(), val);
        if (ec != std::errc{} || ptr != tok.data() + tok.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in .stmeta JSON"));
        }
        MiniJson v;
        v.kind = MiniJson::Kind::Number;
        v.nval = val;
        return v;
    }

    Result<MiniJson> parse_array() {
        ++pos_; // '['
        MiniJson v;
        v.kind = MiniJson::Kind::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            auto elem = parse_value();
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
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in .stmeta JSON"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated array in .stmeta JSON"));
    }

    Result<MiniJson> parse_object() {
        ++pos_; // '{'
        MiniJson v;
        v.kind = MiniJson::Kind::Object;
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
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in .stmeta JSON"));
            }
            ++pos_;
            auto val = parse_value();
            if (!val) return val;
            v.oval.insert_or_assign(std::move(*key), std::move(*val));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in .stmeta JSON"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated object in .stmeta JSON"));
    }

    std::string_view src_;
    size_t pos_ = 0;
};

bool parse_hex_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.starts_with("0x") || sv.starts_with("0X")) {
        sv.remove_prefix(2);
    }
    if (sv.empty() || sv.size() > 16) {
        return false;
    }
    uint64_t v = 0;
    for (char c : sv) {
        const int n = hex_nibble(c);
        if (n < 0) return false;
        v = (v << 4) | static_cast<uint64_t>(n);
    }
    out = v;
    return true;
}

} // namespace

// --- AssetUuid ---

std::string AssetUuid::to_string() const {
    const uint32_t p1 = static_cast<uint32_t>(hi >> 32);
    const uint16_t p2 = static_cast<uint16_t>((hi >> 16) & 0xFFFFu);
    const uint16_t p3 = static_cast<uint16_t>(hi & 0xFFFFu);
    const uint16_t p4 = static_cast<uint16_t>(lo >> 48);
    const uint64_t p5 = lo & 0x0000FFFFFFFFFFFFULL;
    return std::format("{:08x}-{:04x}-{:04x}-{:04x}-{:012x}", p1, p2, p3, p4, p5);
}

std::string AssetUuid::to_uri() const {
    return "asset://" + to_string();
}

uint64_t AssetUuid::to_runtime_id(bool srgb) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, hi);
    h = hash_u64(h, lo);
    const uint8_t srgb_b = srgb ? 1u : 0u;
    h = hash_bytes(&srgb_b, 1u, h);
    return h == 0 ? 1ULL : h;
}

AssetUuid AssetUuid::from_seed(uint64_t seed_hi, uint64_t seed_lo) noexcept {
    uint64_t s1 = seed_hi ^ 0xA0761D6478BD642FULL;
    uint64_t s2 = seed_lo ^ 0xE7037ED1A0B428DBULL;
    uint64_t hi = splitmix64(s1);
    uint64_t lo = splitmix64(s2);
    // Apply RFC 4122 version 4 and variant 1 bits
    hi = (hi & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    lo = (lo & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    return AssetUuid{hi, lo};
}

AssetUuid AssetUuid::generate_v4() noexcept {
    static std::atomic<uint64_t> s_seq{1};
    const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t pid = core::os_pid();

    uint64_t r0 = 0;
    uint64_t r1 = 0;
    try {
        std::random_device rd;
        r0 = (static_cast<uint64_t>(rd()) << 32) | static_cast<uint64_t>(rd());
        r1 = (static_cast<uint64_t>(rd()) << 32) | static_cast<uint64_t>(rd());
    } catch (...) {
        r0 = now_ns ^ (pid << 17);
        r1 = seq * 0x9E3779B97F4A7C15ULL;
    }

    return from_seed(r0 ^ now_ns ^ (seq << 1), r1 ^ (pid * 0xBF58476D1CE4E5B9ULL) ^ seq);
}

Result<AssetUuid> AssetUuid::parse(std::string_view text) {
    if (text.starts_with("asset://")) {
        text.remove_prefix(8);
    }
    if (text.size() != 36 && text.size() != 32) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Invalid AssetUuid length: " + std::string(text)));
    }

    uint64_t hi = 0;
    uint64_t lo = 0;
    int nibbles = 0;

    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (text.size() == 36 && (i == 8 || i == 13 || i == 18 || i == 23)) {
            if (c != '-') {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Invalid AssetUuid hyphen layout: " + std::string(text)));
            }
            continue;
        }
        const int n = hex_nibble(c);
        if (n < 0) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Invalid hex character in AssetUuid: " + std::string(text)));
        }
        if (nibbles < 16) {
            hi = (hi << 4) | static_cast<uint64_t>(n);
        } else {
            lo = (lo << 4) | static_cast<uint64_t>(n);
        }
        ++nibbles;
    }

    if (nibbles != 32) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Incomplete AssetUuid: " + std::string(text)));
    }
    const AssetUuid out{hi, lo};
    if (!out.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Null AssetUuid is not valid"));
    }
    return out;
}

// --- Settings Hashes ---

uint64_t TextureImportSettings::compute_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    const uint8_t flags = static_cast<uint8_t>(
        (srgb ? 1u : 0u) |
        (generate_mipmaps ? 2u : 0u) |
        (flip_y ? 4u : 0u) |
        (is_normal_map ? 8u : 0u));
    const uint8_t comp = static_cast<uint8_t>(compression);
    h = hash_bytes(&flags, 1u, h);
    h = hash_bytes(&comp, 1u, h);
    h = hash_bytes(&max_size, sizeof(max_size), h);
    return h;
}

uint64_t MeshImportSettings::compute_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    const uint8_t flags = static_cast<uint8_t>(
        (generate_meshlets ? 1u : 0u) |
        (generate_lods ? 2u : 0u) |
        (recompute_normals ? 4u : 0u));
    const float canonical_scale = (std::isfinite(mesh_scale) && mesh_scale > 0.0f) ? mesh_scale : 1.0f;
    const uint32_t scale_bits = std::bit_cast<uint32_t>(canonical_scale);
    h = hash_bytes(&flags, 1u, h);
    h = hash_bytes(&scale_bits, sizeof(scale_bits), h);
    return h;
}

uint64_t AssetMeta::compute_settings_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    const uint8_t t = static_cast<uint8_t>(asset_type);
    h = hash_bytes(&t, 1u, h);
    if (asset_type == AssetType::Texture) {
        h = hash_u64(h, texture.compute_hash());
    } else if (asset_type == AssetType::Mesh) {
        h = hash_u64(h, mesh.compute_hash());
    }
    return h;
}

// --- Enum / Path Helpers ---

std::string_view asset_type_to_string(AssetType type) noexcept {
    switch (type) {
        case AssetType::Mesh:     return "mesh";
        case AssetType::Texture:  return "texture";
        case AssetType::Skeleton: return "skeleton";
        case AssetType::Audio:    return "audio";
        case AssetType::Script:   return "script";
        case AssetType::Scene:    return "scene";
        case AssetType::Buffer:   return "buffer";
        case AssetType::Prefab:    return "prefab";
        case AssetType::Material:  return "material";
        case AssetType::AnimGraph: return "anim_graph";
        case AssetType::BehaviorTree: return "behavior_tree";
        case AssetType::Sequence:  return "sequence";
        case AssetType::Custom:    return "custom";
        case AssetType::Shader:    return "shader";
        case AssetType::WorldPartition: return "world_partition";
        case AssetType::Vfx:            return "vfx";
        case AssetType::WorldLayer:     return "world_layer";
        case AssetType::Unknown:
        default:                  return "unknown";
    }
}

AssetType parse_asset_type(std::string_view text) noexcept {
    const std::string lower = to_lower_ascii(text);
    if (lower == "mesh")     return AssetType::Mesh;
    if (lower == "texture")  return AssetType::Texture;
    if (lower == "skeleton") return AssetType::Skeleton;
    if (lower == "audio")    return AssetType::Audio;
    if (lower == "script")   return AssetType::Script;
    if (lower == "scene")    return AssetType::Scene;
    if (lower == "buffer")   return AssetType::Buffer;
    if (lower == "prefab")     return AssetType::Prefab;
    if (lower == "material")   return AssetType::Material;
    if (lower == "anim_graph") return AssetType::AnimGraph;
    if (lower == "behavior_tree") return AssetType::BehaviorTree;
    if (lower == "sequence")   return AssetType::Sequence;
    if (lower == "custom")     return AssetType::Custom;
    if (lower == "shader")     return AssetType::Shader;
    if (lower == "world_partition" || lower == "world" || lower == "partition") return AssetType::WorldPartition;
    if (lower == "vfx" || lower == "particle_vfx") return AssetType::Vfx;
    if (lower == "world_layer" || lower == "layer" || lower == "collab_layer") return AssetType::WorldLayer;
    return AssetType::Unknown;
}

AssetType infer_asset_type_from_path(const std::filesystem::path& path) noexcept {
    const std::string ext = to_lower_ascii(path.extension().string());
    if (ext == ".obj" || ext == ".stmesh") return AssetType::Mesh;
    if (ext == ".gltf" || ext == ".glb")   return AssetType::Mesh; // promoted to Skeleton if rigged or referenced as skeleton
    if (ext == ".png" || ext == ".tga" || ext == ".ppm" || ext == ".sttex") return AssetType::Texture;
    if (ext == ".wav") return AssetType::Audio;
    if (ext == ".stscript" || ext == ".stbp" || core::os_is_shared_library_extension(ext)) return AssetType::Script;
    if (ext == ".stscene") return AssetType::Scene;
    if (ext == ".stprefab") return AssetType::Prefab;
    if (ext == ".stmat") return AssetType::Material;
    if (ext == ".stanim") return AssetType::AnimGraph;
    if (ext == ".stbt") return AssetType::BehaviorTree;
    if (ext == ".stseq") return AssetType::Sequence;
    if (ext == ".glsl" || ext == ".vert" || ext == ".frag" || ext == ".comp" || ext == ".spv") return AssetType::Shader;
    if (ext == ".stworld" || ext == ".stpartition") return AssetType::WorldPartition;
    if (ext == ".stlayer") return AssetType::WorldLayer;
    if (ext == ".stvfx") return AssetType::Vfx;
    if (ext == ".bin") return AssetType::Buffer;
    return AssetType::Unknown;
}

std::string_view texture_compression_to_string(TextureCompression comp) noexcept {
    switch (comp) {
        case TextureCompression::BC1:  return "bc1";
        case TextureCompression::BC3:  return "bc3";
        case TextureCompression::BC5:  return "bc5";
        case TextureCompression::None:
        default:                       return "none";
    }
}

Result<TextureCompression> parse_texture_compression(std::string_view text) {
    const std::string lower = to_lower_ascii(text);
    if (lower == "none" || lower == "rgba8" || lower == "uncompressed" || lower.empty()) {
        return TextureCompression::None;
    }
    if (lower == "bc1" || lower == "dxt1") return TextureCompression::BC1;
    if (lower == "bc3" || lower == "dxt5") return TextureCompression::BC3;
    if (lower == "bc5" || lower == "rgtc2") return TextureCompression::BC5;
    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Unknown texture compression format: " + std::string(text)));
}

std::filesystem::path meta_path_for(const std::filesystem::path& asset_path) {
    std::filesystem::path out = asset_path;
    out += ".stmeta";
    return out;
}

Result<uint64_t> hash_file_fnv1a(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open file for hashing: " + path.string()));
    }
    uint64_t h = kFnv1a64OffsetBasis;
    char buf[8192];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize n = ifs.gcount();
        if (n > 0) {
            h = hash_bytes(buf, static_cast<size_t>(n), h);
        }
    }
    if (ifs.bad()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "I/O error hashing file: " + path.string()));
    }
    return h;
}

// --- JSON Serialization / Deserialization ---

std::string serialize_asset_meta_json(const AssetMeta& meta) {
    const uint64_t eff_settings_hash =
        meta.settings_hash != 0 ? meta.settings_hash : meta.compute_settings_hash();

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"meta_version\": " << meta.meta_version << ",\n";
    oss << "  \"uuid\": \"" << meta.uuid.to_string() << "\",\n";
    oss << "  \"source_path\": \"" << json_escape(meta.source_path) << "\",\n";
    oss << "  \"asset_type\": \"" << asset_type_to_string(meta.asset_type) << "\",\n";
    oss << "  \"content_hash\": \"" << std::format("{:016x}", meta.content_hash) << "\",\n";
    oss << "  \"settings_hash\": \"" << std::format("{:016x}", eff_settings_hash) << "\",\n";
    if (!meta.import_source_path.empty()) {
        oss << "  \"import_source_path\": \"" << json_escape(meta.import_source_path) << "\",\n";
    }
    if (meta.import_source_hash != 0u) {
        oss << "  \"import_source_hash\": \"" << std::format("{:016x}", meta.import_source_hash) << "\",\n";
    }

    oss << "  \"import_settings\": {\n";
    if (meta.asset_type == AssetType::Texture) {
        oss << "    \"srgb\": " << (meta.texture.srgb ? "true" : "false") << ",\n";
        oss << "    \"generate_mipmaps\": " << (meta.texture.generate_mipmaps ? "true" : "false") << ",\n";
        oss << "    \"flip_y\": " << (meta.texture.flip_y ? "true" : "false") << ",\n";
        oss << "    \"is_normal_map\": " << (meta.texture.is_normal_map ? "true" : "false") << ",\n";
        oss << "    \"compression\": \"" << texture_compression_to_string(meta.texture.compression) << "\",\n";
        oss << "    \"max_size\": " << meta.texture.max_size << "\n";
    } else if (meta.asset_type == AssetType::Mesh) {
        oss << "    \"generate_meshlets\": " << (meta.mesh.generate_meshlets ? "true" : "false") << ",\n";
        oss << "    \"generate_lods\": " << (meta.mesh.generate_lods ? "true" : "false") << ",\n";
        oss << "    \"recompute_normals\": " << (meta.mesh.recompute_normals ? "true" : "false") << ",\n";
        oss << "    \"mesh_scale\": " << std::format("{:.6g}", meta.mesh.mesh_scale) << "\n";
    } else {
        oss << "    \"raw\": true\n";
    }
    oss << "  },\n";

    oss << "  \"dependencies\": [";
    for (size_t i = 0; i < meta.dependencies.size(); ++i) {
        if (i == 0) oss << "\n";
        oss << "    \"" << json_escape(meta.dependencies[i]) << "\"";
        if (i + 1 < meta.dependencies.size()) oss << ",";
        oss << "\n";
    }
    if (!meta.dependencies.empty()) {
        oss << "  ";
    }
    oss << "]\n";
    oss << "}\n";
    return oss.str();
}

Result<AssetMeta> parse_asset_meta_json(std::string_view json_text) {
    MiniJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    if (root_res->kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, ".stmeta root must be a JSON object"));
    }

    AssetMeta meta{};

    if (const MiniJson* mv = root_res->find("meta_version"); mv && mv->kind == MiniJson::Kind::Number) {
        meta.meta_version = static_cast<uint32_t>(mv->nval);
    }

    const MiniJson* uuid_j = root_res->find("uuid");
    if (!uuid_j || uuid_j->kind != MiniJson::Kind::String) {
        return std::unexpected(make_error(ErrorCode::ParseError, ".stmeta missing string 'uuid'"));
    }
    auto uuid_res = AssetUuid::parse(uuid_j->sval);
    if (!uuid_res) {
        return std::unexpected(uuid_res.error());
    }
    meta.uuid = *uuid_res;

    if (const MiniJson* sp = root_res->find("source_path"); sp && sp->kind == MiniJson::Kind::String) {
        meta.source_path = sp->sval;
    }
    if (const MiniJson* at = root_res->find("asset_type"); at && at->kind == MiniJson::Kind::String) {
        meta.asset_type = parse_asset_type(at->sval);
    }
    if (const MiniJson* ch = root_res->find("content_hash"); ch && ch->kind == MiniJson::Kind::String) {
        (void)parse_hex_u64(ch->sval, meta.content_hash);
    }
    if (const MiniJson* sh = root_res->find("settings_hash"); sh && sh->kind == MiniJson::Kind::String) {
        (void)parse_hex_u64(sh->sval, meta.settings_hash);
    }
    if (const MiniJson* isp = root_res->find("import_source_path"); isp && isp->kind == MiniJson::Kind::String) {
        meta.import_source_path = isp->sval;
    }
    if (const MiniJson* ish = root_res->find("import_source_hash"); ish && ish->kind == MiniJson::Kind::String) {
        (void)parse_hex_u64(ish->sval, meta.import_source_hash);
    }

    if (const MiniJson* imp = root_res->find("import_settings"); imp && imp->kind == MiniJson::Kind::Object) {
        if (const MiniJson* v = imp->find("srgb"); v && v->kind == MiniJson::Kind::Bool) {
            meta.texture.srgb = v->bval;
        }
        if (const MiniJson* v = imp->find("generate_mipmaps"); v && v->kind == MiniJson::Kind::Bool) {
            meta.texture.generate_mipmaps = v->bval;
        } else if (const MiniJson* v2 = imp->find("generate_mips"); v2 && v2->kind == MiniJson::Kind::Bool) {
            meta.texture.generate_mipmaps = v2->bval;
        }
        if (const MiniJson* v = imp->find("flip_y"); v && v->kind == MiniJson::Kind::Bool) {
            meta.texture.flip_y = v->bval;
        }
        if (const MiniJson* v = imp->find("is_normal_map"); v && v->kind == MiniJson::Kind::Bool) {
            meta.texture.is_normal_map = v->bval;
        }
        if (const MiniJson* v = imp->find("compression"); v && v->kind == MiniJson::Kind::String) {
            auto comp_res = parse_texture_compression(v->sval);
            if (!comp_res) {
                return std::unexpected(comp_res.error());
            }
            meta.texture.compression = *comp_res;
        }
        if (const MiniJson* v = imp->find("max_size"); v && v->kind == MiniJson::Kind::Number && v->nval >= 0.0) {
            meta.texture.max_size = static_cast<uint32_t>(v->nval);
        }

        if (const MiniJson* v = imp->find("generate_meshlets"); v && v->kind == MiniJson::Kind::Bool) {
            meta.mesh.generate_meshlets = v->bval;
        }
        if (const MiniJson* v = imp->find("generate_lods"); v && v->kind == MiniJson::Kind::Bool) {
            meta.mesh.generate_lods = v->bval;
        }
        if (const MiniJson* v = imp->find("recompute_normals"); v && v->kind == MiniJson::Kind::Bool) {
            meta.mesh.recompute_normals = v->bval;
        }
        if (const MiniJson* v = imp->find("mesh_scale"); v && v->kind == MiniJson::Kind::Number) {
            meta.mesh.mesh_scale = static_cast<float>(v->nval);
        } else if (const MiniJson* v2 = imp->find("scale"); v2 && v2->kind == MiniJson::Kind::Number) {
            meta.mesh.mesh_scale = static_cast<float>(v2->nval);
        }
    }

    if (const MiniJson* deps = root_res->find("dependencies"); deps && deps->kind == MiniJson::Kind::Array) {
        meta.dependencies.reserve(deps->aval.size());
        for (const MiniJson& item : deps->aval) {
            if (item.kind == MiniJson::Kind::String && !item.sval.empty()) {
                meta.dependencies.push_back(item.sval);
            }
        }
    }

    if (meta.settings_hash == 0) {
        meta.settings_hash = meta.compute_settings_hash();
    }
    return meta;
}

Status save_asset_meta(const std::filesystem::path& meta_path, const AssetMeta& meta) {
    if (meta_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty meta_path for save_asset_meta"));
    }
    if (!meta.uuid.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Cannot save AssetMeta with null UUID"));
    }
    if (meta_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(meta_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating directory for .stmeta: " + ec.message()));
        }
    }

    const std::string text = serialize_asset_meta_json(meta);

    static std::atomic<uint64_t> s_tmp_seq{0};
    const uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp_path = meta_path;
    tmp_path += std::format(".{}.{}.tmp", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed opening temp .stmeta: " + tmp_path.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temp .stmeta: " + tmp_path.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, meta_path); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic rename failed for .stmeta: " + st.error().message));
    }
    return {};
}

Result<AssetMeta> load_asset_meta(const std::filesystem::path& meta_path) {
    std::ifstream ifs(meta_path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open .stmeta: " + meta_path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_asset_meta_json(oss.str());
}

} // namespace stratum::assets
