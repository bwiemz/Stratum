#include "stratum/assets/dependency_graph.hpp"

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/gltf_scene.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_set>

namespace stratum::assets {

namespace {

namespace fs = std::filesystem;

constexpr size_t kMaxJsonInputBytes = 64u * 1024u * 1024u;
constexpr uint32_t kMaxJsonNestingDepth = 64u;
constexpr size_t kMaxGraphTraversalSteps = 1000000u;

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string normalize_separators_to_posix(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c == '\\') c = '/';
    }
    return out;
}

fs::path canonical_or_abs(const fs::path& p) {
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(p, ec);
    if (!ec) return c;
    const fs::path a = fs::absolute(p, ec);
    if (!ec) return a.lexically_normal();
    return p.lexically_normal();
}

Result<std::string> read_file_bytes(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Unable to open file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "I/O error reading file: " + path.string()));
    }
    return oss.str();
}

bool is_virtual_uri(std::string_view uri) noexcept {
    return uri.starts_with("proc://") ||
           uri.starts_with("tex://") ||
           uri.starts_with("vt://") ||
           uri.starts_with("audio://") ||
           uri.starts_with("data:");
}

bool looks_like_external_asset_uri(std::string_view sv) noexcept {
    if (sv.empty() || is_virtual_uri(sv)) return false;
    if (sv.starts_with("asset://") || sv.starts_with("file://") ||
        sv.starts_with("./") || sv.starts_with("../")) {
        return true;
    }
    if (sv.find('/') != std::string_view::npos || sv.find('\\') != std::string_view::npos) {
        return true;
    }
    const size_t dot = sv.rfind('.');
    if (dot == std::string_view::npos || dot + 1u >= sv.size()) {
        return false;
    }
    const std::string ext = to_lower_ascii(sv.substr(dot));
    return infer_asset_type_from_path(fs::path("x" + ext)) != AssetType::Unknown ||
           ext == ".stclip" || ext == ".stworld" || ext == ".stpartition" || ext == ".stlayer" ||
           ext == ".stfoliage" || ext == ".stheight" || ext == ".stpcg" || ext == ".stvfx" ||
           global_custom_asset_importers().has_importer(ext);
}

bool is_asset_uri_field(std::string_view field_path) noexcept {
    if (field_path == "mesh" ||
        field_path == "material_graph" ||
        field_path == "prefab" ||
        field_path == "base" ||
        field_path == "intro_sequence" ||
        field_path == "intro_sequence_uri" ||
        field_path == "sky_hdr" ||
        field_path == "world_partition" ||
        field_path == "partition" ||
        field_path == "material.albedo_tex" ||
        field_path == "material.normal_tex" ||
        field_path == "material.orm_tex" ||
        field_path == "material.emissive_tex" ||
        field_path == "material.virtual_tex" ||
        field_path == "audio.uri" ||
        field_path == "script.uri" ||
        field_path == "skeleton.uri" ||
        field_path == "skeleton.anim_graph" ||
        field_path == "ai_agent.behavior_tree" ||
        field_path == "particle_emitter.texture_uri" ||
        field_path == "particle_emitter.texture" ||
        field_path == "particle_emitter.vfx_uri" ||
        field_path == "particle_emitter.vfx" ||
        field_path == "terrain.heightmap_uri" ||
        field_path == "terrain.heightmap" ||
        field_path == "foliage.foliage_uri" ||
        field_path == "foliage.uri") {
        return true;
    }
    if (field_path.starts_with("foliage.layer.") &&
        (field_path.ends_with(".mesh") || field_path.ends_with(".albedo_tex"))) {
        return true;
    }
    return false;
}

bool should_skip_scan_directory(const fs::path& dir_path) noexcept {
    const std::string name = dir_path.filename().string();
    if (name.empty()) return false;
    if (name[0] == '.') return true;
    if (name == "CMakeFiles") return true;
    std::error_code ec;
    if (fs::is_regular_file(dir_path / "CMakeCache.txt", ec) && !ec) {
        return true;
    }
    if (fs::is_regular_file(dir_path / "manifest.json", ec) && !ec &&
        fs::is_regular_file(dir_path / "main.stscene", ec) && !ec) {
        return true;
    }
    if (fs::is_regular_file(dir_path / "cook_manifest.json", ec) && !ec) {
        return true;
    }
    return false;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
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

std::string indent_str(int spaces) {
    if (spaces <= 0) return {};
    return std::string(static_cast<size_t>(spaces), ' ');
}

// Deterministic UUIDv4-formatted asset ID derived from canonical URI when no .stmeta sidecar exists.
std::string derive_deterministic_asset_id(std::string_view canonical_uri) {
    Sha256Hasher hasher;
    hasher.update("stratum.asset_id.v1:");
    hasher.update(canonical_uri);
    const Sha256Digest digest = hasher.finalize();
    uint64_t hi = 0ULL;
    uint64_t lo = 0ULL;
    for (size_t i = 0u; i < 8u; ++i) {
        hi = (hi << 8u) | static_cast<uint64_t>(digest.bytes[i]);
        lo = (lo << 8u) | static_cast<uint64_t>(digest.bytes[8u + i]);
    }
    hi = (hi & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    lo = (lo & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    return AssetUuid{hi, lo}.to_string();
}

// ============================================================================
// Self-Contained Strict Span-Recording JSON DOM (zero external deps)
// ============================================================================

struct SpanJson {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double nval = 0.0;
    uint64_t uval = 0ULL;
    bool is_uint = false;
    std::string sval;
    size_t str_span_begin = 0u; // byte offset inside source string (after opening '"')
    size_t str_span_end = 0u;   // byte offset inside source string (at closing '"')
    bool has_str_span = false;
    std::vector<SpanJson> aval;
    std::vector<std::string> okeys;
    std::vector<SpanJson> ovals;

    [[nodiscard]] const SpanJson* find(std::string_view key) const noexcept;
};

const SpanJson* SpanJson::find(std::string_view key) const noexcept {
    if (kind != Kind::Object) return nullptr;
    for (size_t i = 0u; i < okeys.size(); ++i) {
        if (okeys[i] == key) return &ovals[i];
    }
    return nullptr;
}

class StrictJsonParser {
public:
    explicit StrictJsonParser(std::string_view src, bool reject_duplicate_keys = false)
        : src_(src), reject_duplicate_keys_(reject_duplicate_keys) {}

    Result<SpanJson> parse() {
        if (src_.size() > kMaxJsonInputBytes) {
            return std::unexpected(make_error(ErrorCode::ParseError, "JSON input exceeds maximum size limit"));
        }
        skip_ws();
        auto val = parse_value(0u);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing characters after JSON root"));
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

    Result<SpanJson> parse_value(uint32_t depth) {
        if (depth > kMaxJsonNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "JSON nesting depth exceeds limit"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of JSON input"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1u);
        if (c == '[') return parse_array(depth + 1u);
        if (c == '"') return parse_string_value();
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4u;
            SpanJson v;
            v.kind = SpanJson::Kind::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5u;
            SpanJson v;
            v.kind = SpanJson::Kind::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4u;
            return SpanJson{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected JSON token"));
    }

    Result<SpanJson> parse_string_value() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in JSON"));
        }
        ++pos_;
        const size_t content_begin = pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == '"') {
                const size_t content_end = pos_;
                ++pos_;
                SpanJson v;
                v.kind = SpanJson::Kind::String;
                v.sval = std::move(out);
                v.str_span_begin = content_begin;
                v.str_span_end = content_end;
                v.has_str_span = true;
                return v;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unescaped control character in JSON string"));
            }
            ++pos_;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated string escape in JSON"));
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
                            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated \\u escape in JSON"));
                        }
                        uint32_t cp = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const int n = hex_nibble(src_[pos_++]);
                            if (n < 0) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid \\u hex escape in JSON"));
                            }
                            cp = (cp << 4u) | static_cast<uint32_t>(n);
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
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid escape sequence in JSON"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in JSON"));
    }

    Result<SpanJson> parse_number() {
        const size_t start = pos_;
        bool has_dot_or_exp = false;
        const bool negative = (src_[pos_] == '-');
        if (negative) ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Leading zeros not allowed in JSON number"));
            }
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            has_dot_or_exp = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid fractional JSON number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            has_dot_or_exp = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid exponent in JSON number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        const std::string_view tok = src_.substr(start, pos_ - start);
        double dval = 0.0;
        const auto [ptr, ec] = core::from_chars_fp(tok.data(), tok.data() + tok.size(), dval);
        if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(dval)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-range JSON number"));
        }
        SpanJson v;
        v.kind = SpanJson::Kind::Number;
        v.nval = dval;
        if (!negative && !has_dot_or_exp) {
            uint64_t uv = 0ULL;
            const auto [uptr, uec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
            if (uec == std::errc{} && uptr == tok.data() + tok.size()) {
                v.uval = uv;
                v.is_uint = true;
            }
        }
        return v;
    }

    Result<SpanJson> parse_array(uint32_t depth) {
        ++pos_; // '['
        SpanJson v;
        v.kind = SpanJson::Kind::Array;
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
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in JSON array"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON array"));
    }

    Result<SpanJson> parse_object(uint32_t depth) {
        ++pos_; // '{'
        SpanJson v;
        v.kind = SpanJson::Kind::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            auto key = parse_string_value();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' after JSON object key"));
            }
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            bool replaced = false;
            for (size_t oi = 0u; oi < v.okeys.size(); ++oi) {
                if (v.okeys[oi] == key->sval) {
                    if (reject_duplicate_keys_) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            "Duplicate key in JSON object: " + key->sval));
                    }
                    v.ovals[oi] = std::move(*val);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                v.okeys.push_back(std::move(key->sval));
                v.ovals.push_back(std::move(*val));
            }
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in JSON object"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON object"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
    bool reject_duplicate_keys_ = false;
};

// ============================================================================
// Field-Aware Asset Reference Scanners (all Stratum asset types)
// ============================================================================

struct DslStringLit {
    std::string value;
    size_t span_begin = 0u;
    size_t span_end = 0u;
};

void skip_dsl_ws_and_comments(std::string_view src, size_t& pos) noexcept {
    while (pos < src.size()) {
        const char c = src[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++pos;
            continue;
        }
        if (c == '#') {
            while (pos < src.size() && src[pos] != '\n') ++pos;
            continue;
        }
        if (c == '/' && pos + 1u < src.size() && src[pos + 1u] == '/') {
            pos += 2u;
            while (pos < src.size() && src[pos] != '\n') ++pos;
            continue;
        }
        if (c == '/' && pos + 1u < src.size() && src[pos + 1u] == '*') {
            pos += 2u;
            while (pos + 1u < src.size() && !(src[pos] == '*' && src[pos + 1u] == '/')) {
                ++pos;
            }
            if (pos + 1u < src.size()) pos += 2u;
            else pos = src.size();
            continue;
        }
        break;
    }
}

bool read_dsl_string(std::string_view src, size_t& pos, DslStringLit& out) {
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    out.span_begin = pos;
    out.value.clear();
    while (pos < src.size()) {
        const char c = src[pos];
        if (c == '"') {
            out.span_end = pos;
            ++pos;
            return true;
        }
        if (c == '\\' && pos + 1u < src.size()) {
            ++pos;
            const char esc = src[pos++];
            switch (esc) {
                case 'n':  out.value.push_back('\n'); break;
                case 'r':  out.value.push_back('\r'); break;
                case 't':  out.value.push_back('\t'); break;
                case '\\': out.value.push_back('\\'); break;
                case '"':  out.value.push_back('"'); break;
                default:   out.value.push_back(esc); break;
            }
        } else {
            out.value.push_back(c);
            ++pos;
        }
    }
    return false;
}

std::string_view read_dsl_ident(std::string_view src, size_t& pos) noexcept {
    const size_t start = pos;
    while (pos < src.size() &&
           (std::isalnum(static_cast<unsigned char>(src[pos])) || src[pos] == '_')) {
        ++pos;
    }
    return src.substr(start, pos - start);
}

void push_edge_if_external(std::vector<AssetDependencyEdge>& out,
                           std::string field,
                           const DslStringLit& lit) {
    if (lit.value.empty() || is_virtual_uri(lit.value)) {
        return;
    }
    AssetDependencyEdge e{};
    e.field = std::move(field);
    e.raw_uri = lit.value;
    e.span_begin = lit.span_begin;
    e.span_end = lit.span_end;
    e.has_span = true;
    out.push_back(std::move(e));
}

void push_json_edge_if_external(std::vector<AssetDependencyEdge>& out,
                                std::string field,
                                const SpanJson& val,
                                bool record_span = true) {
    if (val.kind != SpanJson::Kind::String || val.sval.empty() || is_virtual_uri(val.sval)) {
        return;
    }
    AssetDependencyEdge e{};
    e.field = std::move(field);
    e.raw_uri = val.sval;
    if (record_span && val.has_str_span) {
        e.span_begin = val.str_span_begin;
        e.span_end = val.str_span_end;
        e.has_span = true;
    }
    out.push_back(std::move(e));
}

// Parse an `override { target: "...", field: "...", value: ... }` block in .stscene / .stprefab DSL.
void parse_dsl_override_block(std::string_view src, size_t& pos, std::vector<AssetDependencyEdge>& out) {
    // Expects pos at '{'
    if (pos >= src.size() || src[pos] != '{') return;
    ++pos;

    std::string field_name;
    bool has_string_val = false;
    DslStringLit string_val{};
    std::vector<std::pair<std::string, DslStringLit>> obj_val_fields;

    size_t guard = 0u;
    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        skip_dsl_ws_and_comments(src, pos);
        if (pos >= src.size()) break;
        if (src[pos] == '}') {
            ++pos;
            break;
        }
        if (src[pos] == ',' || src[pos] == ';') {
            ++pos;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(src[pos])) || src[pos] == '_') {
            const std::string_view key = read_dsl_ident(src, pos);
            skip_dsl_ws_and_comments(src, pos);
            if (pos >= src.size() || src[pos] != ':') continue;
            ++pos;
            skip_dsl_ws_and_comments(src, pos);
            if (pos >= src.size()) break;

            if (key == "field" && src[pos] == '"') {
                DslStringLit lit;
                if (read_dsl_string(src, pos, lit)) {
                    field_name = lit.value;
                }
            } else if (key == "value") {
                if (src[pos] == '"') {
                    DslStringLit lit;
                    if (read_dsl_string(src, pos, lit)) {
                        has_string_val = true;
                        string_val = std::move(lit);
                    }
                } else if (src[pos] == '{') {
                    ++pos;
                    uint32_t nested = 1u;
                    while (pos < src.size() && nested > 0u && guard < kMaxGraphTraversalSteps) {
                        ++guard;
                        skip_dsl_ws_and_comments(src, pos);
                        if (pos >= src.size()) break;
                        if (src[pos] == '{') {
                            ++nested;
                            ++pos;
                        } else if (src[pos] == '}') {
                            --nested;
                            ++pos;
                        } else if (src[pos] == '"') {
                            DslStringLit dummy;
                            (void)read_dsl_string(src, pos, dummy);
                        } else if (nested == 1u &&
                                   (std::isalpha(static_cast<unsigned char>(src[pos])) || src[pos] == '_')) {
                            const std::string_view subk = read_dsl_ident(src, pos);
                            skip_dsl_ws_and_comments(src, pos);
                            if (pos < src.size() && src[pos] == ':') {
                                ++pos;
                                skip_dsl_ws_and_comments(src, pos);
                                if (pos < src.size() && src[pos] == '"') {
                                    DslStringLit sublit;
                                    if (read_dsl_string(src, pos, sublit)) {
                                        obj_val_fields.emplace_back(std::string(subk), std::move(sublit));
                                    }
                                }
                            }
                        } else {
                            ++pos;
                        }
                    }
                } else {
                    // Skip scalar or array value
                    if (src[pos] == '[') {
                        uint32_t br = 1u;
                        ++pos;
                        while (pos < src.size() && br > 0u && guard < kMaxGraphTraversalSteps) {
                            ++guard;
                            if (src[pos] == '"') {
                                DslStringLit dummy;
                                (void)read_dsl_string(src, pos, dummy);
                            } else if (src[pos] == '[') {
                                ++br;
                                ++pos;
                            } else if (src[pos] == ']') {
                                --br;
                                ++pos;
                            } else {
                                ++pos;
                            }
                        }
                    } else {
                        while (pos < src.size() && src[pos] != ',' && src[pos] != '}' && src[pos] != '\n') {
                            ++pos;
                        }
                    }
                }
            } else if (src[pos] == '"') {
                DslStringLit dummy;
                (void)read_dsl_string(src, pos, dummy);
            } else {
                while (pos < src.size() && src[pos] != ',' && src[pos] != '}' && src[pos] != '\n') {
                    ++pos;
                }
            }
        } else {
            ++pos;
        }
    }

    if (field_name.empty()) return;

    if (has_string_val && is_asset_uri_field(field_name)) {
        push_edge_if_external(out, "override." + field_name, string_val);
    }
    if (!obj_val_fields.empty()) {
        for (const auto& [subk, sublit] : obj_val_fields) {
            const std::string full = field_name + "." + subk;
            if (is_asset_uri_field(full) ||
                subk == "albedo_tex" || subk == "normal_tex" || subk == "orm_tex" ||
                subk == "emissive_tex" || subk == "virtual_tex" ||
                subk == "anim_graph" || subk == "behavior_tree" ||
                subk == "texture_uri" || subk == "vfx_uri" || subk == "material_graph" ||
                (subk == "uri" && (field_name == "skeleton" || field_name == "audio" || field_name == "script"))) {
                push_edge_if_external(out, "override." + full, sublit);
            }
        }
    }
}

void scan_stscene_or_prefab_dsl(std::string_view src, std::vector<AssetDependencyEdge>& out) {
    std::vector<std::string> scope_stack;
    std::string pending_block_name;
    size_t pos = 0u;
    size_t guard = 0u;

    auto current_scope = [&]() -> std::string_view {
        for (auto it = scope_stack.rbegin(); it != scope_stack.rend(); ++it) {
            if (!it->empty()) return *it;
        }
        return {};
    };

    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        skip_dsl_ws_and_comments(src, pos);
        if (pos >= src.size()) break;

        const char c = src[pos];
        if (c == '"') {
            DslStringLit dummy;
            (void)read_dsl_string(src, pos, dummy);
            continue;
        }
        if (c == '{') {
            scope_stack.push_back(pending_block_name);
            pending_block_name.clear();
            ++pos;
            continue;
        }
        if (c == '}') {
            if (!scope_stack.empty()) scope_stack.pop_back();
            pending_block_name.clear();
            ++pos;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            const std::string_view ident = read_dsl_ident(src, pos);
            skip_dsl_ws_and_comments(src, pos);

            if (ident == "override" && pos < src.size() && src[pos] == '{') {
                parse_dsl_override_block(src, pos, out);
                pending_block_name.clear();
                continue;
            }

            if (pos < src.size() && src[pos] == ':') {
                ++pos;
                skip_dsl_ws_and_comments(src, pos);
                if (pos >= src.size()) break;

                if (src[pos] == '{') {
                    pending_block_name = std::string(ident);
                    continue;
                }
                if (src[pos] == '[') {
                    if (ident == "layer_albedo_uri") {
                        ++pos;
                        while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
                            ++guard;
                            skip_dsl_ws_and_comments(src, pos);
                            if (pos >= src.size()) break;
                            if (src[pos] == ']') { ++pos; break; }
                            if (src[pos] == ',') { ++pos; continue; }
                            if (src[pos] == '"') {
                                DslStringLit lit;
                                if (read_dsl_string(src, pos, lit)) {
                                    push_edge_if_external(out, "terrain.layer_albedo_uri", lit);
                                }
                            } else {
                                ++pos;
                            }
                        }
                    } else if (ident == "layers") {
                        // Keep scope awareness inside foliage layers
                        pending_block_name = "foliage_layer";
                    }
                    continue;
                }
                if (src[pos] == '"') {
                    DslStringLit lit;
                    if (!read_dsl_string(src, pos, lit)) continue;

                    const std::string_view sc = current_scope();
                    std::string field_label;
                    if (ident == "mesh") {
                        field_label = (sc == "foliage" || sc == "foliage_layer")
                            ? "foliage.layer.mesh" : "entity.mesh";
                    } else if (ident == "material_graph") {
                        field_label = "entity.material_graph";
                    } else if (ident == "albedo_tex") {
                        field_label = (sc == "foliage" || sc == "foliage_layer")
                            ? "foliage.layer.albedo_tex" : "material.albedo_tex";
                    } else if (ident == "normal_tex" || ident == "orm_tex" ||
                               ident == "emissive_tex" || ident == "virtual_tex") {
                        field_label = "material." + std::string(ident);
                    } else if (ident == "prefab") {
                        field_label = "prefab_instance.prefab";
                    } else if (ident == "base") {
                        field_label = "base";
                    } else if (ident == "anim_graph") {
                        field_label = "skeleton.anim_graph";
                    } else if (ident == "behavior_tree") {
                        field_label = "ai_agent.behavior_tree";
                    } else if (ident == "intro_sequence" || ident == "intro_sequence_uri") {
                        field_label = "settings.intro_sequence";
                    } else if (ident == "sky_hdr") {
                        field_label = "settings.sky_hdr";
                    } else if (ident == "world_partition" || ident == "partition") {
                        field_label = "settings.world_partition";
                    } else if (ident == "heightmap_uri" || ident == "heightmap") {
                        field_label = "terrain.heightmap_uri";
                    } else if (ident == "foliage_uri") {
                        field_label = "foliage.foliage_uri";
                    } else if (ident == "texture_uri" || ident == "texture") {
                        field_label = (sc == "particle_emitter")
                            ? "particle_emitter.texture_uri"
                            : (sc.empty() ? std::string(ident) : (std::string(sc) + "." + std::string(ident)));
                    } else if (ident == "vfx_uri" || ident == "vfx") {
                        field_label = (sc == "particle_emitter")
                            ? "particle_emitter.vfx_uri"
                            : (sc.empty() ? std::string(ident) : (std::string(sc) + "." + std::string(ident)));
                    } else if (ident == "uri") {
                        if (sc == "skeleton" || sc == "audio" || sc == "script") {
                            field_label = std::string(sc) + ".uri";
                        } else {
                            field_label = sc.empty() ? "uri" : (std::string(sc) + ".uri");
                        }
                    }

                    if (!field_label.empty()) {
                        push_edge_if_external(out, std::move(field_label), lit);
                    }
                    continue;
                }
                continue;
            }

            // Block headers such as `settings {`, `entity "Name" {`, `prefab_instance "Name" {`
            if (ident == "settings" || ident == "entity" || ident == "prefab_instance" ||
                ident == "scene" || ident == "prefab") {
                pending_block_name = std::string(ident);
            }
            continue;
        }
        ++pos;
    }
}

void scan_stscene_or_prefab_json(const SpanJson& node,
                                 const std::string& parent_key,
                                 std::vector<AssetDependencyEdge>& out) {
    if (node.kind == SpanJson::Kind::Array) {
        for (const SpanJson& elem : node.aval) {
            scan_stscene_or_prefab_json(elem, parent_key, out);
        }
        return;
    }
    if (node.kind != SpanJson::Kind::Object) return;

    // Check override object shape: { "field": "...", "value": ... }
    if (const SpanJson* fj = node.find("field"); fj && fj->kind == SpanJson::Kind::String) {
        if (const SpanJson* vj = node.find("value")) {
            if (vj->kind == SpanJson::Kind::String && is_asset_uri_field(fj->sval)) {
                push_json_edge_if_external(out, "override." + fj->sval, *vj);
            } else if (vj->kind == SpanJson::Kind::Object) {
                scan_stscene_or_prefab_json(*vj, "override." + fj->sval, out);
            }
        }
    }

    for (size_t oi = 0u; oi < node.okeys.size(); ++oi) {
        const std::string& k = node.okeys[oi];
        const SpanJson& v = node.ovals[oi];
        if (v.kind == SpanJson::Kind::String) {
            std::string label;
            if (k == "mesh") label = (parent_key == "layers") ? "foliage.layer.mesh" : "entity.mesh";
            else if (k == "material_graph" || k == "material_graph_uri") label = "entity.material_graph";
            else if (k == "albedo_tex") label = (parent_key == "layers") ? "foliage.layer.albedo_tex" : "material.albedo_tex";
            else if (k == "normal_tex" || k == "orm_tex" || k == "emissive_tex" || k == "virtual_tex") label = "material." + k;
            else if (k == "prefab" || k == "prefab_uri") label = "prefab_instance.prefab";
            else if (k == "base" || k == "base_uri") label = "base";
            else if (k == "anim_graph" || k == "anim_graph_uri") label = "skeleton.anim_graph";
            else if (k == "behavior_tree" || k == "behavior_tree_uri") label = "ai_agent.behavior_tree";
            else if (k == "intro_sequence" || k == "intro_sequence_uri") label = "settings.intro_sequence";
            else if (k == "sky_hdr") label = "settings.sky_hdr";
            else if (k == "world_partition" || k == "partition") label = "settings.world_partition";
            else if (k == "heightmap_uri" || k == "heightmap") label = "terrain.heightmap_uri";
            else if (k == "foliage_uri") label = "foliage.foliage_uri";
            else if (k == "texture_uri" || k == "texture") label = parent_key.empty() ? k : (parent_key + "." + k);
            else if (k == "vfx_uri" || k == "vfx") label = parent_key.empty() ? k : (parent_key + "." + k);
            else if (k == "uri") label = parent_key.empty() ? "uri" : (parent_key + ".uri");

            if (!label.empty()) {
                push_json_edge_if_external(out, std::move(label), v);
            }
        } else if (k == "layer_albedo_uri" && v.kind == SpanJson::Kind::Array) {
            for (const SpanJson& elem : v.aval) {
                push_json_edge_if_external(out, "terrain.layer_albedo_uri", elem);
            }
        } else if (v.kind == SpanJson::Kind::Object || v.kind == SpanJson::Kind::Array) {
            scan_stscene_or_prefab_json(v, k, out);
        }
    }
}

void scan_stmat_dsl(std::string_view src, std::vector<AssetDependencyEdge>& out) {
    size_t pos = 0u;
    size_t guard = 0u;
    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        skip_dsl_ws_and_comments(src, pos);
        if (pos >= src.size()) break;
        if (src[pos] == '"') {
            DslStringLit dummy;
            (void)read_dsl_string(src, pos, dummy);
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(src[pos])) || src[pos] == '_') {
            const std::string_view ident = read_dsl_ident(src, pos);
            skip_dsl_ws_and_comments(src, pos);
            if (pos < src.size() && src[pos] == ':') {
                ++pos;
                skip_dsl_ws_and_comments(src, pos);
                if (pos < src.size() && src[pos] == '"') {
                    DslStringLit lit;
                    if (!read_dsl_string(src, pos, lit)) continue;
                    if (ident == "texture" || ident == "texture_uri" ||
                        ident == "albedo_tex" || ident == "normal_tex" ||
                        ident == "orm_tex" || ident == "emissive_tex") {
                        push_edge_if_external(out, "material." + std::string(ident), lit);
                    } else if (ident == "shader" || ident == "shader_uri" ||
                               ident == "fragment_shader" || ident == "vertex_shader" ||
                               ident == "glsl" || ident == "spv" ||
                               ident == "base_material" || ident == "parent_material") {
                        push_edge_if_external(out, "material." + std::string(ident), lit);
                    }
                }
            }
            continue;
        }
        ++pos;
    }
}

void scan_stmat_json(const SpanJson& node, std::vector<AssetDependencyEdge>& out) {
    if (node.kind == SpanJson::Kind::Array) {
        for (const SpanJson& elem : node.aval) {
            scan_stmat_json(elem, out);
        }
        return;
    }
    if (node.kind != SpanJson::Kind::Object) return;
    for (size_t oi = 0u; oi < node.okeys.size(); ++oi) {
        const std::string& k = node.okeys[oi];
        const SpanJson& v = node.ovals[oi];
        if (v.kind == SpanJson::Kind::String) {
            if (k == "texture" || k == "texture_uri" ||
                k == "albedo_tex" || k == "normal_tex" ||
                k == "orm_tex" || k == "emissive_tex" ||
                k == "shader" || k == "shader_uri" ||
                k == "fragment_shader" || k == "vertex_shader" ||
                k == "glsl" || k == "spv" ||
                k == "base_material" || k == "parent_material") {
                push_json_edge_if_external(out, "material." + k, v);
            }
        } else if (v.kind == SpanJson::Kind::Object || v.kind == SpanJson::Kind::Array) {
            scan_stmat_json(v, out);
        }
    }
}

void scan_glsl_includes(std::string_view src, std::vector<AssetDependencyEdge>& out) {
    size_t pos = 0u;
    bool in_block_comment = false;
    size_t guard = 0u;
    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        const size_t line_start = pos;
        size_t line_end = src.find('\n', pos);
        if (line_end == std::string_view::npos) {
            line_end = src.size();
            pos = src.size();
        } else {
            pos = line_end + 1u;
        }

        size_t i = line_start;
        while (i < line_end) {
            if (in_block_comment) {
                if (i + 1u < line_end && src[i] == '*' && src[i + 1u] == '/') {
                    in_block_comment = false;
                    i += 2u;
                } else {
                    ++i;
                }
                continue;
            }
            if (src[i] == ' ' || src[i] == '\t' || src[i] == '\r') {
                ++i;
                continue;
            }
            if (i + 1u < line_end && src[i] == '/' && src[i + 1u] == '/') {
                break;
            }
            if (i + 1u < line_end && src[i] == '/' && src[i + 1u] == '*') {
                in_block_comment = true;
                i += 2u;
                continue;
            }
            if (src[i] == '#') {
                ++i;
                while (i < line_end && (src[i] == ' ' || src[i] == '\t')) ++i;
                if (src.substr(i, line_end - i).starts_with("include")) {
                    i += 7u;
                    while (i < line_end && (src[i] == ' ' || src[i] == '\t')) ++i;
                    if (i < line_end && src[i] == '"') {
                        DslStringLit lit;
                        if (read_dsl_string(src, i, lit)) {
                            push_edge_if_external(out, "shader.include", lit);
                        }
                    }
                }
            }
            // Scan remaining chars on line for block comment opens/closes
            while (i < line_end) {
                if (!in_block_comment && i + 1u < line_end && src[i] == '/' && src[i + 1u] == '/') {
                    break;
                }
                if (!in_block_comment && i + 1u < line_end && src[i] == '/' && src[i + 1u] == '*') {
                    in_block_comment = true;
                    i += 2u;
                } else if (in_block_comment && i + 1u < line_end && src[i] == '*' && src[i + 1u] == '/') {
                    in_block_comment = false;
                    i += 2u;
                } else {
                    ++i;
                }
            }
            break;
        }
    }
}

void scan_stseq_dsl(std::string_view src, std::vector<AssetDependencyEdge>& out) {
    size_t pos = 0u;
    size_t guard = 0u;
    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        skip_dsl_ws_and_comments(src, pos);
        if (pos >= src.size()) break;
        if (src[pos] == '"') {
            DslStringLit dummy;
            (void)read_dsl_string(src, pos, dummy);
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(src[pos])) || src[pos] == '_') {
            const std::string_view ident = read_dsl_ident(src, pos);
            skip_dsl_ws_and_comments(src, pos);
            if (pos < src.size() && src[pos] == ':') {
                ++pos;
                skip_dsl_ws_and_comments(src, pos);
                if (pos < src.size() && src[pos] == '"') {
                    DslStringLit lit;
                    if (!read_dsl_string(src, pos, lit)) continue;
                    if (ident == "clip" || ident == "clip_uri") {
                        push_edge_if_external(out, "sequence.audio_cue.clip", lit);
                    } else if (ident == "subsequence" || ident == "sequence_uri") {
                        push_edge_if_external(out, "sequence.subsequence", lit);
                    }
                }
            }
            continue;
        }
        ++pos;
    }
}

void scan_stanim_dsl(std::string_view src, std::vector<AssetDependencyEdge>& out) {
    size_t pos = 0u;
    size_t guard = 0u;
    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        skip_dsl_ws_and_comments(src, pos);
        if (pos >= src.size()) break;
        if (src[pos] == '"') {
            DslStringLit dummy;
            (void)read_dsl_string(src, pos, dummy);
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(src[pos])) || src[pos] == '_') {
            const std::string_view ident = read_dsl_ident(src, pos);
            skip_dsl_ws_and_comments(src, pos);
            if (pos < src.size() && src[pos] == ':') {
                ++pos;
                skip_dsl_ws_and_comments(src, pos);
                if (pos < src.size() && src[pos] == '"') {
                    DslStringLit lit;
                    if (!read_dsl_string(src, pos, lit)) continue;
                    if (ident == "skeleton" || ident == "skeleton_uri") {
                        push_edge_if_external(out, "anim_graph.skeleton", lit);
                    } else if (ident == "clip_uri" || ident == "uri") {
                        push_edge_if_external(out, "anim_graph." + std::string(ident), lit);
                    } else if (ident == "clip" && looks_like_external_asset_uri(lit.value)) {
                        // Only treat clip as external file when it is an explicit asset URI/path,
                        // never for embedded glTF clip names like "Idle" or "WalkForward".
                        push_edge_if_external(out, "anim_graph.clip", lit);
                    }
                }
            }
            continue;
        }
        ++pos;
    }
}

void scan_stbt_dsl(std::string_view src, std::vector<AssetDependencyEdge>& out) {
    size_t pos = 0u;
    size_t guard = 0u;
    while (pos < src.size() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        skip_dsl_ws_and_comments(src, pos);
        if (pos >= src.size()) break;
        if (src[pos] == '"') {
            DslStringLit dummy;
            (void)read_dsl_string(src, pos, dummy);
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(src[pos])) || src[pos] == '_') {
            const std::string_view ident = read_dsl_ident(src, pos);
            skip_dsl_ws_and_comments(src, pos);
            if (pos < src.size() && src[pos] == ':') {
                ++pos;
                skip_dsl_ws_and_comments(src, pos);
                if (pos < src.size() && src[pos] == '"') {
                    DslStringLit lit;
                    if (!read_dsl_string(src, pos, lit)) continue;
                    if (ident == "subtree" || ident == "behavior_tree" ||
                        ident == "behavior_tree_uri" || ident == "uri") {
                        push_edge_if_external(out, "behavior_tree." + std::string(ident), lit);
                    }
                }
            }
            continue;
        }
        ++pos;
    }
}

void scan_world_partition_json(const SpanJson& root, std::vector<AssetDependencyEdge>& out) {
    if (root.kind != SpanJson::Kind::Object) return;
    if (const SpanJson* pm = root.find("partition_manifest")) {
        push_json_edge_if_external(out, "world_partition.partition_manifest", *pm);
    }
    if (const SpanJson* bs = root.find("base_scene")) {
        push_json_edge_if_external(out, "world_partition.base_scene", *bs);
    }
    if (const SpanJson* ps = root.find("pcg_spec")) {
        push_json_edge_if_external(out, "world_partition.pcg_spec", *ps);
    }
    if (const SpanJson* bsp = root.find("base_scene_path")) {
        push_json_edge_if_external(out, "world_partition.base_scene_path", *bsp);
    }
    if (const SpanJson* sp = root.find("scene_path")) {
        push_json_edge_if_external(out, "world_partition.scene_path", *sp);
    }
    if (const SpanJson* cells = root.find("cells"); cells && cells->kind == SpanJson::Kind::Array) {
        for (const SpanJson& c : cells->aval) {
            if (c.kind != SpanJson::Kind::Object) continue;
            if (const SpanJson* csp = c.find("scene_path")) {
                push_json_edge_if_external(out, "world_partition.cell.scene_path", *csp);
            }
            if (const SpanJson* hlod = c.find("hlod"); hlod && hlod->kind == SpanJson::Kind::Object) {
                if (const SpanJson* m = hlod->find("mesh_uri")) {
                    push_json_edge_if_external(out, "world_partition.cell.hlod.mesh_uri", *m);
                }
                if (const SpanJson* t = hlod->find("albedo_tex")) {
                    push_json_edge_if_external(out, "world_partition.cell.hlod.albedo_tex", *t);
                }
                if (const SpanJson* t2 = hlod->find("texture_uri")) {
                    push_json_edge_if_external(out, "world_partition.cell.hlod.texture_uri", *t2);
                }
            }
        }
    }
    if (const SpanJson* regions = root.find("regions"); regions && regions->kind == SpanJson::Kind::Array) {
        for (const SpanJson& r : regions->aval) {
            if (r.kind != SpanJson::Kind::Object) continue;
            if (const SpanJson* mp = r.find("manifest_path")) {
                push_json_edge_if_external(out, "world_partition.region.manifest_path", *mp);
            }
            if (const SpanJson* sp = r.find("scene_path")) {
                push_json_edge_if_external(out, "world_partition.region.scene_path", *sp);
            }
        }
    }
    if (const SpanJson* subs = root.find("subworlds"); subs && subs->kind == SpanJson::Kind::Array) {
        for (const SpanJson& s : subs->aval) {
            if (s.kind == SpanJson::Kind::String) {
                push_json_edge_if_external(out, "world_partition.subworld", s);
            } else if (s.kind == SpanJson::Kind::Object) {
                if (const SpanJson* mp = s.find("manifest_path")) {
                    push_json_edge_if_external(out, "world_partition.subworld.manifest_path", *mp);
                }
                if (const SpanJson* sp = s.find("scene_path")) {
                    push_json_edge_if_external(out, "world_partition.subworld.scene_path", *sp);
                }
            }
        }
    }
    if (const SpanJson* collab = root.find("collab"); collab && collab->kind == SpanJson::Kind::Object) {
        if (const SpanJson* clayers = collab->find("layers"); clayers && clayers->kind == SpanJson::Kind::Array) {
            for (const SpanJson& l : clayers->aval) {
                if (l.kind == SpanJson::Kind::String) {
                    push_json_edge_if_external(out, "world_partition.collab.layer", l);
                } else if (l.kind == SpanJson::Kind::Object) {
                    if (const SpanJson* lp = l.find("layer_path")) {
                        push_json_edge_if_external(out, "world_partition.collab.layer_path", *lp);
                    }
                }
            }
        }
    }
    if (const SpanJson* layers = root.find("layers"); layers && layers->kind == SpanJson::Kind::Array) {
        for (const SpanJson& l : layers->aval) {
            if (l.kind == SpanJson::Kind::String) {
                push_json_edge_if_external(out, "world_partition.layer", l);
            } else if (l.kind == SpanJson::Kind::Object) {
                if (const SpanJson* lp = l.find("layer_path")) {
                    push_json_edge_if_external(out, "world_partition.layer.layer_path", *lp);
                }
            }
        }
    }
}

void scan_gltf_references(std::string_view raw_bytes,
                          bool is_glb,
                          bool& out_has_skins,
                          std::vector<AssetDependencyEdge>& out) {
    out_has_skins = false;
    std::string_view json_src = raw_bytes;
    bool record_spans = !is_glb;

    if (is_glb || raw_bytes.size() >= 20u) {
        const auto bytes = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(raw_bytes.data()), raw_bytes.size());
        if (auto chunks = unpack_glb(bytes)) {
            json_src = chunks->json;
            record_spans = false;
        }
    }

    StrictJsonParser parser(json_src);
    auto parsed = parser.parse();
    if (!parsed || parsed->kind != SpanJson::Kind::Object) {
        return;
    }

    if (const SpanJson* skins = parsed->find("skins");
        skins && skins->kind == SpanJson::Kind::Array && !skins->aval.empty()) {
        out_has_skins = true;
    }
    if (const SpanJson* buffers = parsed->find("buffers");
        buffers && buffers->kind == SpanJson::Kind::Array) {
        for (const SpanJson& b : buffers->aval) {
            if (const SpanJson* u = b.find("uri")) {
                push_json_edge_if_external(out, "gltf.buffer", *u, record_spans);
            }
        }
    }
    if (const SpanJson* images = parsed->find("images");
        images && images->kind == SpanJson::Kind::Array) {
        for (const SpanJson& img : images->aval) {
            if (const SpanJson* u = img.find("uri")) {
                push_json_edge_if_external(out, "gltf.image", *u, record_spans);
            }
        }
    }
}

bool gltf_file_has_skins(const fs::path& file_path) {
    auto bytes_res = read_file_bytes(file_path);
    if (!bytes_res) return false;
    const std::string ext = to_lower_ascii(file_path.extension().string());
    bool has_skins = false;
    std::vector<AssetDependencyEdge> unused;
    scan_gltf_references(*bytes_res, ext == ".glb", has_skins, unused);
    return has_skins;
}

AssetMeta build_effective_meta_readonly(const fs::path& abs_path,
                                        const std::string& rel_uri,
                                        AssetType type,
                                        const std::optional<TextureCompression>& compression_override) {
    AssetMeta meta{};
    const fs::path mp = meta_path_for(abs_path);
    std::error_code ec;
    bool loaded = false;
    if (fs::is_regular_file(mp, ec) && !ec) {
        if (auto mres = load_asset_meta(mp)) {
            meta = std::move(*mres);
            loaded = true;
        }
    }

    if (!loaded) {
        meta.asset_type = type;
        meta.source_path = rel_uri;
        if (type == AssetType::Texture) {
            const std::string lower_name = to_lower_ascii(abs_path.filename().string());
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
    } else {
        if (meta.asset_type == AssetType::Unknown ||
            (meta.asset_type == AssetType::Mesh && type == AssetType::Skeleton)) {
            meta.asset_type = type;
        }
        meta.source_path = rel_uri;
    }

    if (meta.asset_type == AssetType::Texture && compression_override) {
        meta.texture.compression = *compression_override;
        if (meta.texture.compression == TextureCompression::BC5) {
            meta.texture.srgb = false;
        }
    }
    meta.settings_hash = meta.compute_settings_hash();
    return meta;
}

std::string normalize_rel_uri(const fs::path& abs_path, const fs::path& project_root) {
    std::error_code ec;
    const fs::path rel = fs::relative(abs_path, project_root, ec);
    if (!ec && !rel.empty()) {
        return rel.lexically_normal().generic_string();
    }
    return abs_path.lexically_normal().generic_string();
}

std::vector<std::string> canonicalize_cycle_path(const std::vector<std::string>& raw_cycle) {
    // raw_cycle is [v0, v1, ..., vk-1, v0] with k >= 1
    if (raw_cycle.size() <= 2u) {
        return raw_cycle;
    }
    const size_t cycle_len = raw_cycle.size() - 1u;
    size_t min_idx = 0u;
    for (size_t i = 1u; i < cycle_len; ++i) {
        if (raw_cycle[i] < raw_cycle[min_idx]) {
            min_idx = i;
        }
    }
    std::vector<std::string> rotated;
    rotated.reserve(raw_cycle.size());
    for (size_t i = 0u; i < cycle_len; ++i) {
        rotated.push_back(raw_cycle[(min_idx + i) % cycle_len]);
    }
    rotated.push_back(rotated.front());
    return rotated;
}

} // namespace

// ============================================================================
// Pure C++23 FIPS 180-4 SHA-256 Implementation
// ============================================================================

bool Sha256Digest::is_zero() const noexcept {
    for (uint8_t b : bytes) {
        if (b != 0u) return false;
    }
    return true;
}

std::string Sha256Digest::to_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(bytes[i] >> 4u) & 0x0Fu];
        out[i * 2u + 1u] = kHex[bytes[i] & 0x0Fu];
    }
    return out;
}

void Sha256Hasher::reset() noexcept {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    total_bytes_ = 0ULL;
    buffer_len_ = 0u;
    finalized_ = false;
    cached_digest_ = {};
}

void Sha256Hasher::transform_block(const uint8_t block[64]) noexcept {
    static constexpr uint32_t kRoundConst[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    auto rotr32 = [](uint32_t x, uint32_t n) constexpr noexcept -> uint32_t {
        return (x >> n) | (x << (32u - n));
    };

    uint32_t w[64]{};
    for (size_t i = 0u; i < 16u; ++i) {
        const size_t j = i * 4u;
        w[i] = (static_cast<uint32_t>(block[j + 0u]) << 24u) |
               (static_cast<uint32_t>(block[j + 1u]) << 16u) |
               (static_cast<uint32_t>(block[j + 2u]) << 8u) |
               static_cast<uint32_t>(block[j + 3u]);
    }
    for (size_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (size_t i = 0u; i < 64u; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + kRoundConst[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256Hasher::update(const void* data, size_t size) noexcept {
    if (finalized_ || data == nullptr || size == 0u) {
        return;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    total_bytes_ += static_cast<uint64_t>(size);
    size_t offset = 0u;

    if (buffer_len_ > 0u) {
        const size_t take = std::min(64u - buffer_len_, size);
        std::memcpy(buffer_ + buffer_len_, bytes, take);
        buffer_len_ += take;
        offset += take;
        if (buffer_len_ == 64u) {
            transform_block(buffer_);
            buffer_len_ = 0u;
        }
    }

    while (offset + 64u <= size) {
        transform_block(bytes + offset);
        offset += 64u;
    }

    if (offset < size) {
        const size_t rem = size - offset;
        std::memcpy(buffer_, bytes + offset, rem);
        buffer_len_ = rem;
    }
}

void Sha256Hasher::update(std::string_view text) noexcept {
    update(text.data(), text.size());
}

void Sha256Hasher::update_u8(uint8_t v) noexcept {
    update(&v, 1u);
}

void Sha256Hasher::update_u32_le(uint32_t v) noexcept {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8u) & 0xFFu),
        static_cast<uint8_t>((v >> 16u) & 0xFFu),
        static_cast<uint8_t>((v >> 24u) & 0xFFu)
    };
    update(b, sizeof(b));
}

void Sha256Hasher::update_u64_le(uint64_t v) noexcept {
    const uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFULL),
        static_cast<uint8_t>((v >> 8u) & 0xFFULL),
        static_cast<uint8_t>((v >> 16u) & 0xFFULL),
        static_cast<uint8_t>((v >> 24u) & 0xFFULL),
        static_cast<uint8_t>((v >> 32u) & 0xFFULL),
        static_cast<uint8_t>((v >> 40u) & 0xFFULL),
        static_cast<uint8_t>((v >> 48u) & 0xFFULL),
        static_cast<uint8_t>((v >> 56u) & 0xFFULL)
    };
    update(b, sizeof(b));
}

void Sha256Hasher::update_length_prefixed(std::string_view text) noexcept {
    update_u64_le(static_cast<uint64_t>(text.size()));
    update(text.data(), text.size());
}

Sha256Digest Sha256Hasher::finalize() noexcept {
    if (finalized_) {
        return cached_digest_;
    }

    const uint64_t total_bits = total_bytes_ << 3u;
    buffer_[buffer_len_++] = 0x80u;
    if (buffer_len_ > 56u) {
        std::memset(buffer_ + buffer_len_, 0, 64u - buffer_len_);
        transform_block(buffer_);
        buffer_len_ = 0u;
    }
    std::memset(buffer_ + buffer_len_, 0, 56u - buffer_len_);
    for (size_t i = 0u; i < 8u; ++i) {
        buffer_[56u + i] = static_cast<uint8_t>((total_bits >> (56u - i * 8u)) & 0xFFULL);
    }
    transform_block(buffer_);
    buffer_len_ = 0u;

    for (size_t i = 0u; i < 8u; ++i) {
        const uint32_t w = state_[i];
        cached_digest_.bytes[i * 4u + 0u] = static_cast<uint8_t>((w >> 24u) & 0xFFu);
        cached_digest_.bytes[i * 4u + 1u] = static_cast<uint8_t>((w >> 16u) & 0xFFu);
        cached_digest_.bytes[i * 4u + 2u] = static_cast<uint8_t>((w >> 8u) & 0xFFu);
        cached_digest_.bytes[i * 4u + 3u] = static_cast<uint8_t>(w & 0xFFu);
    }
    finalized_ = true;
    return cached_digest_;
}

std::string Sha256Hasher::finalize_hex() {
    return finalize().to_hex();
}

Sha256Digest sha256_bytes(const void* data, size_t size) noexcept {
    Sha256Hasher h;
    h.update(data, size);
    return h.finalize();
}

std::string sha256_hex(const void* data, size_t size) {
    return sha256_bytes(data, size).to_hex();
}

std::string sha256_hex(std::string_view text) {
    return sha256_hex(text.data(), text.size());
}

Result<std::string> sha256_file_hex(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open file for SHA-256: " + path.string()));
    }
    Sha256Hasher hasher;
    std::array<uint8_t, 16384> chunk{};
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            hasher.update(chunk.data(), static_cast<size_t>(got));
        }
    }
    if (!ifs.eof() && ifs.fail()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "I/O error reading file for SHA-256: " + path.string()));
    }
    return hasher.finalize_hex();
}

bool is_valid_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64u) return false;
    for (char c : hex) {
        if (hex_nibble(c) < 0) return false;
    }
    return true;
}

// ============================================================================
// Reference Extractor Entry Point
// ============================================================================

Result<std::vector<AssetDependencyEdge>> extract_asset_file_references(
    const fs::path& file_path,
    AssetType type_hint) {
    const AssetType type = (type_hint != AssetType::Unknown)
        ? type_hint
        : infer_asset_type_from_path(file_path);
    const std::string ext = to_lower_ascii(file_path.extension().string());

    std::vector<AssetDependencyEdge> edges;

    if (ext == ".spv" || ext == ".png" || ext == ".tga" || ext == ".ppm" ||
        ext == ".sttex" || ext == ".stmesh" || ext == ".obj" || ext == ".wav" ||
        ext == ".bin" || ext == ".stscript" || ext == ".stbp" ||
        core::os_is_shared_library_extension(ext)) {
        return edges;
    }

    auto bytes_res = read_file_bytes(file_path);
    if (!bytes_res) {
        return std::unexpected(bytes_res.error());
    }
    const std::string& content = *bytes_res;
    std::string_view trimmed = content;
    while (!trimmed.empty() &&
           (trimmed.front() == ' ' || trimmed.front() == '\t' ||
            trimmed.front() == '\n' || trimmed.front() == '\r')) {
        trimmed.remove_prefix(1u);
    }

    if (type == AssetType::Scene || type == AssetType::Prefab ||
        ext == ".stscene" || ext == ".stprefab") {
        if (!trimmed.empty() && trimmed.front() == '{') {
            StrictJsonParser parser(content);
            if (auto j = parser.parse()) {
                scan_stscene_or_prefab_json(*j, {}, edges);
            } else {
                scan_stscene_or_prefab_dsl(content, edges);
            }
        } else {
            scan_stscene_or_prefab_dsl(content, edges);
        }
    } else if (type == AssetType::Material || ext == ".stmat") {
        if (!trimmed.empty() && trimmed.front() == '{') {
            StrictJsonParser parser(content);
            if (auto j = parser.parse()) {
                scan_stmat_json(*j, edges);
            } else {
                scan_stmat_dsl(content, edges);
            }
        } else {
            scan_stmat_dsl(content, edges);
        }
    } else if (type == AssetType::Shader ||
               ext == ".glsl" || ext == ".vert" || ext == ".frag" || ext == ".comp") {
        scan_glsl_includes(content, edges);
    } else if (ext == ".gltf" || ext == ".glb") {
        bool has_skins = false;
        scan_gltf_references(content, ext == ".glb", has_skins, edges);
        (void)has_skins;
    } else if (type == AssetType::AnimGraph || ext == ".stanim") {
        scan_stanim_dsl(content, edges);
    } else if (type == AssetType::Sequence || ext == ".stseq") {
        scan_stseq_dsl(content, edges);
    } else if (type == AssetType::BehaviorTree || ext == ".stbt") {
        scan_stbt_dsl(content, edges);
    } else if (type == AssetType::WorldPartition || ext == ".stworld" || ext == ".stpartition") {
        StrictJsonParser parser(content);
        auto j = parser.parse();
        if (!j) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Failed parsing world partition '" + file_path.string() + "': " + j.error().message));
        }
        scan_world_partition_json(*j, edges);
    } else if (type == AssetType::WorldLayer || ext == ".stlayer") {
        StrictJsonParser parser(content, true);
        auto j = parser.parse();
        if (!j || j->kind != SpanJson::Kind::Object) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Failed parsing .stlayer '" + file_path.string() + "': " +
                    (j ? std::string("root must be object") : j.error().message)));
        }
        if (const SpanJson* bcp = j->find("base_cell_path")) {
            // Track base cell dependency without rewriting its world-root-relative path
            push_json_edge_if_external(edges, "world_layer.base_cell_path", *bcp, false);
        }
        if (const SpanJson* sj = j->find("scene"); sj && sj->kind == SpanJson::Kind::Object) {
            scan_stscene_or_prefab_json(*sj, {}, edges);
        }
    } else if (ext == ".stpcg") {
        StrictJsonParser parser(content, true);
        auto j = parser.parse();
        if (!j) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Failed parsing .stpcg world '" + file_path.string() + "': " + j.error().message));
        }
        const auto each = [](const SpanJson* arr, auto&& fn) {
            if (!arr || arr->kind != SpanJson::Kind::Array) return;
            for (size_t i = 0u; i < arr->aval.size(); ++i) {
                if (arr->aval[i].kind == SpanJson::Kind::Object) fn(i, arr->aval[i]);
            }
        };
        each(j->find("settlements"), [&](size_t si, const SpanJson& town) {
            each(town.find("kit"), [&](size_t ki, const SpanJson& piece) {
                if (const SpanJson* prefab = piece.find("prefab")) {
                    push_json_edge_if_external(edges, std::format("settlements[{}].kit[{}].prefab", si, ki), *prefab);
                }
            });
        });
        each(j->find("ground"), [&](size_t gi, const SpanJson& ground) {
            if (const SpanJson* uri = ground.find("albedo_tex_uri")) {
                push_json_edge_if_external(edges, std::format("ground[{}].albedo_tex_uri", gi), *uri);
            }
        });
        each(j->find("scatter_rules"), [&](size_t ri, const SpanJson& rule) {
            for (const std::string_view field : {"mesh_uri", "albedo_tex_uri"}) {
                if (const SpanJson* uri = rule.find(field)) {
                    push_json_edge_if_external(edges, std::format("scatter_rules[{}].{}", ri, field), *uri);
                }
            }
        });
    } else if (type == AssetType::Vfx || ext == ".stvfx") {
        StrictJsonParser parser(content, true);
        auto j = parser.parse();
        if (!j) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Failed parsing .stvfx graph '" + file_path.string() + "': " + j.error().message));
        }
        if (const SpanJson* stages = j->find("stages"); stages && stages->kind == SpanJson::Kind::Array) {
            for (size_t si = 0u; si < stages->aval.size(); ++si) {
                const SpanJson& st = stages->aval[si];
                if (st.kind != SpanJson::Kind::Object) continue;
                const std::string pfx = std::format("stages[{}]", si);
                if (const SpanJson* tex = st.find("texture_uri")) {
                    push_json_edge_if_external(edges, pfx + ".texture_uri", *tex);
                }
                if (const SpanJson* mesh = st.find("mesh"); mesh && mesh->kind == SpanJson::Kind::Object) {
                    if (const SpanJson* muri = mesh->find("mesh_uri")) {
                        push_json_edge_if_external(edges, pfx + ".mesh.mesh_uri", *muri);
                    }
                }
            }
        }
    }

    return edges;
}

// ============================================================================
// AssetDependencyGraph Helpers & Build Pipeline
// ============================================================================

std::string AssetDependencyGraph::compute_import_settings_sha256(const AssetMeta& meta) {
    Sha256Hasher h;
    h.update("stratum.import_settings.v1");
    h.update_u8(0u);
    h.update_u8(static_cast<uint8_t>(meta.asset_type));
    if (meta.asset_type == AssetType::Texture) {
        h.update_u8(meta.texture.srgb ? 1u : 0u);
        h.update_u8(meta.texture.generate_mipmaps ? 1u : 0u);
        h.update_u8(meta.texture.flip_y ? 1u : 0u);
        h.update_u8(meta.texture.is_normal_map ? 1u : 0u);
        h.update_u8(static_cast<uint8_t>(meta.texture.compression));
        h.update_u32_le(meta.texture.max_size);
    } else if (meta.asset_type == AssetType::Mesh) {
        h.update_u8(meta.mesh.generate_meshlets ? 1u : 0u);
        h.update_u8(meta.mesh.generate_lods ? 1u : 0u);
        h.update_u8(meta.mesh.recompute_normals ? 1u : 0u);
        const float canonical_scale =
            (std::isfinite(meta.mesh.mesh_scale) && meta.mesh.mesh_scale > 0.0f)
                ? meta.mesh.mesh_scale
                : 1.0f;
        h.update_u32_le(std::bit_cast<uint32_t>(canonical_scale));
    } else {
        h.update_u8(1u); // canonical raw settings marker
    }
    return h.finalize_hex();
}

std::string AssetDependencyGraph::compute_node_transitive_sha256(
    std::string_view uri,
    AssetType type,
    std::string_view content_sha256,
    std::string_view import_settings_sha256,
    const std::vector<std::pair<std::string, std::string>>& sorted_child_hashes) {
    Sha256Hasher h;
    h.update("stratum.depnode.v1");
    h.update_u8(0u);
    h.update_length_prefixed(uri);
    h.update_length_prefixed(asset_type_to_string(type));
    h.update_length_prefixed(content_sha256);
    h.update_length_prefixed(import_settings_sha256);
    h.update_u64_le(static_cast<uint64_t>(sorted_child_hashes.size()));
    for (const auto& [child_uri, child_hash] : sorted_child_hashes) {
        h.update_length_prefixed(child_uri);
        h.update_length_prefixed(child_hash);
    }
    return h.finalize_hex();
}

fs::path AssetDependencyGraph::infer_project_root(const std::vector<fs::path>& asset_paths) {
    std::vector<fs::path> parents;
    parents.reserve(asset_paths.size());
    for (const fs::path& ap : asset_paths) {
        if (ap.empty()) continue;
        const fs::path abs = canonical_or_abs(ap);
        fs::path base = abs.has_parent_path() ? abs.parent_path() : abs;
        const std::string leaf = to_lower_ascii(base.filename().string());
        if ((leaf == "scenes" || leaf == "prefabs" || leaf == "worlds" ||
             leaf == "materials" || leaf == "sequences" || leaf == "animations" ||
             leaf == "ai" || leaf == "assets" || leaf == "scripts") &&
            base.has_parent_path()) {
            base = base.parent_path();
        }
        parents.push_back(base);
    }
    if (parents.empty()) {
        std::error_code ec;
        return fs::current_path(ec);
    }
    fs::path common = parents.front();
    for (size_t i = 1u; i < parents.size(); ++i) {
        fs::path merged;
        auto it1 = common.begin();
        auto it2 = parents[i].begin();
        while (it1 != common.end() && it2 != parents[i].end() && *it1 == *it2) {
            merged /= *it1;
            ++it1;
            ++it2;
        }
        if (!merged.empty()) {
            common = merged;
        }
    }
    return common;
}

Result<AssetDependencyGraph> AssetDependencyGraph::build(const DependencyGraphBuildOptions& options) {
    std::error_code ec;
    fs::path root_dir = options.project_root;
    if (root_dir.empty()) {
        if (options.root_assets.empty()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "AssetDependencyGraph::build requires project_root or at least one root_asset"));
        }
        root_dir = infer_project_root(options.root_assets);
    }
    if (!fs::exists(root_dir, ec) || ec || !fs::is_directory(root_dir, ec) || ec) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Project root directory not found: " + root_dir.string()));
    }
    root_dir = canonical_or_abs(root_dir);

    std::unordered_set<std::string> excluded_abs;
    excluded_abs.reserve(options.exclude_dirs.size());
    for (const fs::path& ex : options.exclude_dirs) {
        if (!ex.empty()) {
            excluded_abs.insert(canonical_or_abs(ex).generic_string());
        }
    }

    // 1. Validate explicit root assets
    std::vector<fs::path> explicit_roots;
    explicit_roots.reserve(options.root_assets.size());
    for (const fs::path& ra : options.root_assets) {
        if (ra.empty()) continue;
        fs::path candidate = ra;
        if (candidate.is_relative()) {
            const fs::path under_root = root_dir / candidate;
            if (fs::exists(under_root, ec) && !ec) {
                candidate = under_root;
            }
        }
        if (!fs::exists(candidate, ec) || ec || !fs::is_regular_file(candidate, ec) || ec) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Root asset file not found: " + ra.string()));
        }
        explicit_roots.push_back(canonical_or_abs(candidate));
    }

    // 2. Scan project directory read-only for:
    //    (a) UUID -> abs_path lookup table from existing `.stmeta` sidecars (so `asset://<uuid>` resolves cleanly!)
    //    (b) All project asset files (for orphan detection and auto-scene discovery)
    std::unordered_map<std::string, fs::path> uuid_to_abs_path;
    std::vector<fs::path> discovered_project_assets;
    std::vector<fs::path> discovered_scenes;

    {
        fs::recursive_directory_iterator it(
            root_dir,
            fs::directory_options::skip_permission_denied,
            ec);
        fs::recursive_directory_iterator end;
        size_t scan_guard = 0u;
        for (; !ec && it != end && scan_guard < kMaxGraphTraversalSteps; it.increment(ec), ++scan_guard) {
            const auto& entry = *it;
            std::error_code tec;
            if (entry.is_directory(tec) && !tec) {
                const fs::path dir_abs = canonical_or_abs(entry.path());
                if (should_skip_scan_directory(entry.path()) ||
                    excluded_abs.contains(dir_abs.generic_string())) {
                    it.disable_recursion_pending();
                }
                continue;
            }
            if (!entry.is_regular_file(tec) || tec) {
                continue;
            }
            const fs::path abs_p = canonical_or_abs(entry.path());
            const std::string ext = to_lower_ascii(abs_p.extension().string());
            if (ext == ".stmeta") {
                fs::path base_p = abs_p;
                base_p.replace_extension();
                if (fs::is_regular_file(base_p, tec) && !tec) {
                    if (auto mres = load_asset_meta(abs_p)) {
                        uuid_to_abs_path[mres->uuid.to_string()] = canonical_or_abs(base_p);
                    }
                }
                continue;
            }

            const AssetType inferred = infer_asset_type_from_path(abs_p);
            const bool recognized = (inferred != AssetType::Unknown) ||
                                    ext == ".stclip" || ext == ".stworld" || ext == ".stpartition" || ext == ".stlayer" ||
                                    ext == ".stfoliage" || ext == ".stheight" || ext == ".stpcg" || ext == ".stvfx" ||
                                    global_custom_asset_importers().has_importer(ext);
            if (!recognized) {
                continue;
            }
            // Skip compiled shared-library plugins (e.g., build outputs) from project orphan noise
            if (core::os_is_shared_library_extension(ext)) {
                continue;
            }
            if (options.scan_project_for_orphans) {
                discovered_project_assets.push_back(abs_p);
            }
            if (inferred == AssetType::Scene) {
                discovered_scenes.push_back(abs_p);
            }
        }
    }

    std::sort(discovered_project_assets.begin(), discovered_project_assets.end());
    std::sort(discovered_scenes.begin(), discovered_scenes.end());

    if (explicit_roots.empty() && options.auto_discover_scenes_if_empty) {
        explicit_roots = discovered_scenes;
    }

    // 3. Build working node map via iterative BFS from all roots + (if enabled) all discovered project assets
    struct WorkNode {
        std::string uri;
        fs::path abs_path;
        AssetType type = AssetType::Unknown;
        bool is_root = false;
        bool reachable = false;
        std::vector<AssetDependencyEdge> edges;
    };

    std::unordered_map<std::string, WorkNode> work_nodes;
    std::unordered_set<std::string> queued;
    std::deque<std::string> queue;

    auto register_file = [&](const fs::path& abs_p, bool mark_root, bool mark_reachable) -> std::string {
        const fs::path canon = canonical_or_abs(abs_p);
        const std::string uri = normalize_rel_uri(canon, root_dir);
        auto it = work_nodes.find(uri);
        if (it == work_nodes.end()) {
            WorkNode wn{};
            wn.uri = uri;
            wn.abs_path = canon;
            const std::string ext = to_lower_ascii(canon.extension().string());
            wn.type = infer_asset_type_from_path(canon);
            if (wn.type == AssetType::Unknown && global_custom_asset_importers().has_importer(ext)) {
                wn.type = AssetType::Custom;
            }
            if ((ext == ".gltf" || ext == ".glb") && gltf_file_has_skins(canon)) {
                wn.type = AssetType::Skeleton;
            }
            wn.is_root = mark_root;
            wn.reachable = mark_reachable;
            it = work_nodes.emplace(uri, std::move(wn)).first;
        } else {
            if (mark_root) it->second.is_root = true;
            if (mark_reachable) it->second.reachable = true;
        }
        if (queued.insert(uri).second) {
            queue.push_back(uri);
        }
        return uri;
    };

    std::vector<std::string> root_uris;
    std::unordered_set<std::string> root_uri_set;
    for (const fs::path& rp : explicit_roots) {
        const std::string u = register_file(rp, true, true);
        if (root_uri_set.insert(u).second) {
            root_uris.push_back(u);
        }
    }
    std::sort(root_uris.begin(), root_uris.end());

    if (options.scan_project_for_orphans) {
        for (const fs::path& ap : discovered_project_assets) {
            (void)register_file(ap, false, false);
        }
    }

    auto resolve_ref_target = [&](std::string_view raw_uri, const fs::path& referrer_abs) -> std::optional<fs::path> {
        if (raw_uri.empty() || is_virtual_uri(raw_uri)) {
            return std::nullopt;
        }
        if (raw_uri.starts_with("asset://")) {
            auto ures = AssetUuid::parse(raw_uri);
            if (!ures) return std::nullopt;
            auto uit = uuid_to_abs_path.find(ures->to_string());
            if (uit == uuid_to_abs_path.end()) return std::nullopt;
            std::error_code fec;
            if (fs::is_regular_file(uit->second, fec) && !fec) {
                return uit->second;
            }
            return std::nullopt;
        }
        std::string_view stripped = raw_uri;
        if (stripped.starts_with("file://")) {
            stripped.remove_prefix(7u);
        }
        const std::string norm_raw = normalize_separators_to_posix(stripped);
        fs::path p(norm_raw);
        std::error_code fec;
        if (p.is_relative()) {
            const fs::path rel_parent = referrer_abs.parent_path() / p;
            if (fs::is_regular_file(rel_parent, fec) && !fec) {
                return canonical_or_abs(rel_parent);
            }
            const fs::path rel_root = root_dir / p;
            if (fs::is_regular_file(rel_root, fec) && !fec) {
                return canonical_or_abs(rel_root);
            }
            return std::nullopt;
        }
        if (fs::is_regular_file(p, fec) && !fec) {
            return canonical_or_abs(p);
        }
        return std::nullopt;
    };

    AssetDependencyGraph graph{};
    graph.project_root_ = root_dir;
    graph.root_uris_ = root_uris;

    // 4. Iteratively scan every queued file for references and resolve targets
    size_t bfs_guard = 0u;
    while (!queue.empty() && bfs_guard < kMaxGraphTraversalSteps) {
        ++bfs_guard;
        const std::string cur_uri = std::move(queue.front());
        queue.pop_front();

        WorkNode& wn = work_nodes.at(cur_uri);
        auto refs_res = extract_asset_file_references(wn.abs_path, wn.type);
        if (!refs_res) {
            graph.diagnostics_.warnings.push_back(
                "Warning scanning '" + cur_uri + "': " + refs_res.error().message);
            continue;
        }
        wn.edges = std::move(*refs_res);

        // Also incorporate any extra explicit dependencies from .stmeta (if present) that were not
        // already extracted directly from the source file.
        const fs::path mp = meta_path_for(wn.abs_path);
        std::error_code mec;
        if (fs::is_regular_file(mp, mec) && !mec) {
            if (auto mres = load_asset_meta(mp)) {
                std::unordered_set<std::string> already_resolved;
                for (const AssetDependencyEdge& ex_edge : wn.edges) {
                    if (auto tgt = resolve_ref_target(ex_edge.raw_uri, wn.abs_path)) {
                        already_resolved.insert(normalize_rel_uri(*tgt, root_dir));
                    }
                }
                for (const std::string& mdep : mres->dependencies) {
                    if (mdep.empty() || is_virtual_uri(mdep)) continue;
                    if (auto tgt = resolve_ref_target(mdep, wn.abs_path)) {
                        const std::string tgt_uri = normalize_rel_uri(*tgt, root_dir);
                        if (tgt_uri != cur_uri && !already_resolved.contains(tgt_uri)) {
                            AssetDependencyEdge me{};
                            me.field = "meta.dependency";
                            me.raw_uri = mdep;
                            me.has_span = false;
                            wn.edges.push_back(std::move(me));
                            already_resolved.insert(tgt_uri);
                        }
                    }
                }
            }
        }

        // Resolve each edge target & enqueue newly discovered files
        for (AssetDependencyEdge& edge : wn.edges) {
            if (auto tgt = resolve_ref_target(edge.raw_uri, wn.abs_path)) {
                const std::string tgt_uri = register_file(*tgt, false, false);
                edge.target_uri = tgt_uri;
                edge.resolved = true;

                // If referenced as skeleton.uri, promote .gltf/.glb to AssetType::Skeleton
                if (edge.field == "skeleton.uri" || edge.field == "override.skeleton.uri") {
                    WorkNode& child_wn = work_nodes.at(tgt_uri);
                    if (child_wn.type == AssetType::Mesh) {
                        child_wn.type = AssetType::Skeleton;
                    }
                }
            } else {
                edge.resolved = false;
                edge.target_uri.clear();
            }
        }
    }

    // 5. Materialize deterministically sorted AssetDependencyNode list
    std::vector<std::string> sorted_uris;
    sorted_uris.reserve(work_nodes.size());
    for (const auto& [u, wn] : work_nodes) {
        (void)wn;
        sorted_uris.push_back(u);
    }
    std::sort(sorted_uris.begin(), sorted_uris.end());

    graph.nodes_.reserve(sorted_uris.size());
    for (size_t idx = 0u; idx < sorted_uris.size(); ++idx) {
        WorkNode& wn = work_nodes.at(sorted_uris[idx]);
        AssetDependencyNode node{};
        node.uri = wn.uri;
        node.abs_path = wn.abs_path;
        node.type = wn.type;
        node.is_root = wn.is_root;

        std::error_code sz_ec;
        node.file_size_bytes = fs::file_size(wn.abs_path, sz_ec);
        if (sz_ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed querying file size for '" + wn.abs_path.string() + "': " + sz_ec.message()));
        }

        auto sha_res = sha256_file_hex(wn.abs_path);
        if (!sha_res) {
            return std::unexpected(sha_res.error());
        }
        node.content_sha256 = std::move(*sha_res);

        node.effective_meta = build_effective_meta_readonly(
            wn.abs_path, wn.uri, wn.type, options.compression_override);
        node.asset_id = node.effective_meta.uuid.is_valid()
            ? node.effective_meta.uuid.to_string()
            : derive_deterministic_asset_id(wn.uri);
        node.import_settings_sha256 = compute_import_settings_sha256(node.effective_meta);

        // Sort edges deterministically; extract sorted unique resolved dependencies
        std::sort(wn.edges.begin(), wn.edges.end(),
                  [](const AssetDependencyEdge& a, const AssetDependencyEdge& b) {
                      if (a.target_uri != b.target_uri) return a.target_uri < b.target_uri;
                      if (a.field != b.field) return a.field < b.field;
                      if (a.raw_uri != b.raw_uri) return a.raw_uri < b.raw_uri;
                      return a.span_begin < b.span_begin;
                  });
        node.edges = std::move(wn.edges);

        std::set<std::string> uniq_deps;
        for (const AssetDependencyEdge& e : node.edges) {
            if (e.resolved && !e.target_uri.empty()) {
                uniq_deps.insert(e.target_uri);
            }
        }
        node.dependencies.assign(uniq_deps.begin(), uniq_deps.end());

        graph.uri_to_index_[node.uri] = idx;
        graph.asset_id_to_index_[node.asset_id] = idx;
        graph.nodes_.push_back(std::move(node));
    }

    const size_t n = graph.nodes_.size();

    // 6. Populate reverse_dependents (sorted unique)
    for (size_t u = 0u; u < n; ++u) {
        for (const std::string& dep_uri : graph.nodes_[u].dependencies) {
            auto dit = graph.uri_to_index_.find(dep_uri);
            if (dit != graph.uri_to_index_.end()) {
                graph.nodes_[dit->second].reverse_dependents.push_back(graph.nodes_[u].uri);
            }
        }
    }
    for (AssetDependencyNode& node : graph.nodes_) {
        std::sort(node.reverse_dependents.begin(), node.reverse_dependents.end());
        node.reverse_dependents.erase(
            std::unique(node.reverse_dependents.begin(), node.reverse_dependents.end()),
            node.reverse_dependents.end());
    }

    // 7. Compute exact reachability from root_uris (cycle-safe BFS)
    if (!graph.root_uris_.empty()) {
        std::vector<uint8_t> vis(n, 0u);
        std::deque<size_t> rq;
        for (const std::string& ru : graph.root_uris_) {
            if (auto it = graph.uri_to_index_.find(ru); it != graph.uri_to_index_.end()) {
                if (!vis[it->second]) {
                    vis[it->second] = 1u;
                    rq.push_back(it->second);
                }
            }
        }
        size_t rguard = 0u;
        while (!rq.empty() && rguard < kMaxGraphTraversalSteps) {
            ++rguard;
            const size_t cur = rq.front();
            rq.pop_front();
            graph.nodes_[cur].reachable_from_roots = true;
            for (const std::string& dep_uri : graph.nodes_[cur].dependencies) {
                if (auto dit = graph.uri_to_index_.find(dep_uri); dit != graph.uri_to_index_.end()) {
                    if (!vis[dit->second]) {
                        vis[dit->second] = 1u;
                        rq.push_back(dit->second);
                    }
                }
            }
        }
    } else {
        for (AssetDependencyNode& node : graph.nodes_) {
            node.reachable_from_roots = true;
        }
    }

    // 8. Collect missing dependency diagnostics (for reachable nodes, or all nodes if no roots specified)
    //    and orphan assets (project assets unreachable from roots).
    {
        struct MissingKey {
            std::string ref;
            std::string field;
            std::string uri;
            bool operator<(const MissingKey& o) const {
                if (ref != o.ref) return ref < o.ref;
                if (field != o.field) return field < o.field;
                return uri < o.uri;
            }
        };
        std::set<MissingKey> uniq_missing;
        for (const AssetDependencyNode& node : graph.nodes_) {
            if (!node.reachable_from_roots) {
                if (!graph.root_uris_.empty()) {
                    graph.diagnostics_.orphan_assets.push_back(node.uri);
                }
                continue;
            }
            for (const AssetDependencyEdge& e : node.edges) {
                if (!e.resolved) {
                    uniq_missing.insert(MissingKey{node.uri, e.field, e.raw_uri});
                }
            }
        }
        for (const MissingKey& mk : uniq_missing) {
            graph.diagnostics_.missing_dependencies.push_back(
                MissingDependencyDiagnostic{mk.ref, mk.field, mk.uri});
        }
        std::sort(graph.diagnostics_.orphan_assets.begin(), graph.diagnostics_.orphan_assets.end());
    }

    // 9. Iterative 3-color DFS cycle detection (zero recursion -> zero stack overflow on deep graphs!)
    {
        std::vector<std::vector<size_t>> adj(n);
        for (size_t u = 0u; u < n; ++u) {
            adj[u].reserve(graph.nodes_[u].dependencies.size());
            for (const std::string& dep_uri : graph.nodes_[u].dependencies) {
                if (auto dit = graph.uri_to_index_.find(dep_uri); dit != graph.uri_to_index_.end()) {
                    adj[u].push_back(dit->second);
                }
            }
        }

        // Only detect cycles reachable from roots when roots are given; if roots are empty, check entire graph.
        // Also detect cycles among all nodes if no roots given.
        std::vector<uint8_t> color(n, 0u); // 0=White, 1=Gray, 2=Black
        std::set<std::vector<std::string>> unique_cycles;

        struct DfsFrame {
            size_t node = 0u;
            size_t edge_idx = 0u;
        };

        for (size_t start = 0u; start < n; ++start) {
            if (color[start] != 0u) continue;
            if (!graph.root_uris_.empty() && !graph.nodes_[start].reachable_from_roots) continue;

            std::vector<DfsFrame> stack;
            std::vector<size_t> active_path;
            color[start] = 1u;
            stack.push_back(DfsFrame{start, 0u});
            active_path.push_back(start);

            size_t dfs_guard = 0u;
            while (!stack.empty() && dfs_guard < kMaxGraphTraversalSteps) {
                ++dfs_guard;
                DfsFrame& top = stack.back();
                const size_t u = top.node;
                if (top.edge_idx < adj[u].size()) {
                    const size_t v = adj[u][top.edge_idx++];
                    if (color[v] == 0u) {
                        color[v] = 1u;
                        stack.push_back(DfsFrame{v, 0u});
                        active_path.push_back(v);
                    } else if (color[v] == 1u) {
                        auto pit = std::find(active_path.begin(), active_path.end(), v);
                        if (pit != active_path.end()) {
                            std::vector<std::string> cycle;
                            for (auto it2 = pit; it2 != active_path.end(); ++it2) {
                                cycle.push_back(graph.nodes_[*it2].uri);
                            }
                            cycle.push_back(graph.nodes_[v].uri);
                            unique_cycles.insert(canonicalize_cycle_path(cycle));
                        }
                    }
                } else {
                    color[u] = 2u;
                    active_path.pop_back();
                    stack.pop_back();
                }
            }
        }

        for (const auto& cyc : unique_cycles) {
            graph.diagnostics_.cycles.push_back(DependencyCycleDiagnostic{cyc});
        }
    }

    // 10. Deterministic leaves-first topological order via Kahn's algorithm (min-heap by URI)
    {
        std::vector<size_t> remaining_deps(n, 0u);
        std::vector<std::vector<size_t>> rev_adj(n);
        for (size_t u = 0u; u < n; ++u) {
            for (const std::string& dep_uri : graph.nodes_[u].dependencies) {
                if (auto dit = graph.uri_to_index_.find(dep_uri); dit != graph.uri_to_index_.end()) {
                    ++remaining_deps[u];
                    rev_adj[dit->second].push_back(u);
                }
            }
        }

        // Min-heap of node indices (since nodes_ is already sorted by uri, index order == URI order!)
        std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
        for (size_t u = 0u; u < n; ++u) {
            if (remaining_deps[u] == 0u) {
                ready.push(u);
            }
        }

        std::vector<uint8_t> in_topo(n, 0u);
        graph.topological_order_.reserve(n);
        size_t topo_guard = 0u;
        while (!ready.empty() && topo_guard < kMaxGraphTraversalSteps) {
            ++topo_guard;
            const size_t u = ready.top();
            ready.pop();
            in_topo[u] = 1u;
            graph.topological_order_.push_back(graph.nodes_[u].uri);

            for (size_t parent : rev_adj[u]) {
                if (remaining_deps[parent] > 0u) {
                    --remaining_deps[parent];
                    if (remaining_deps[parent] == 0u) {
                        ready.push(parent);
                    }
                }
            }
        }

        // 11. Compute canonical bottom-up transitive_sha256 for all acyclic nodes first
        for (const std::string& u_uri : graph.topological_order_) {
            AssetDependencyNode& node = graph.nodes_[graph.uri_to_index_.at(u_uri)];
            std::vector<std::pair<std::string, std::string>> child_hashes;
            child_hashes.reserve(node.dependencies.size());
            for (const std::string& dep_uri : node.dependencies) {
                const AssetDependencyNode& dep_node = graph.nodes_[graph.uri_to_index_.at(dep_uri)];
                child_hashes.emplace_back(dep_node.uri, dep_node.transitive_sha256);
            }
            // node.dependencies is already sorted lexicographically
            node.transitive_sha256 = compute_node_transitive_sha256(
                node.uri,
                node.type,
                node.content_sha256,
                node.import_settings_sha256,
                child_hashes);
        }

        // For any cyclic / cycle-dependent nodes not covered by topological_order_, compute
        // deterministic finite hashes (zero infinite recursion!).
        for (size_t u = 0u; u < n; ++u) {
            if (in_topo[u]) continue;
            AssetDependencyNode& node = graph.nodes_[u];
            Sha256Hasher h;
            h.update("stratum.depnode.cyclic.v1");
            h.update_u8(0u);
            h.update_length_prefixed(node.uri);
            h.update_length_prefixed(asset_type_to_string(node.type));
            h.update_length_prefixed(node.content_sha256);
            h.update_length_prefixed(node.import_settings_sha256);
            h.update_u64_le(static_cast<uint64_t>(node.dependencies.size()));
            for (const std::string& dep_uri : node.dependencies) {
                const AssetDependencyNode& dep_node = graph.nodes_[graph.uri_to_index_.at(dep_uri)];
                h.update_length_prefixed(dep_node.uri);
                h.update_length_prefixed(dep_node.content_sha256);
                h.update_length_prefixed(dep_node.import_settings_sha256);
            }
            node.transitive_sha256 = h.finalize_hex();
        }
    }

    return graph;
}

size_t AssetDependencyGraph::edge_count() const noexcept {
    size_t total = 0u;
    for (const AssetDependencyNode& node : nodes_) {
        total += node.edges.size();
    }
    return total;
}

const AssetDependencyNode* AssetDependencyGraph::find_node(std::string_view uri_or_path) const {
    if (uri_or_path.empty()) return nullptr;
    const std::string direct = normalize_separators_to_posix(uri_or_path);
    if (auto it = uri_to_index_.find(direct); it != uri_to_index_.end()) {
        return &nodes_[it->second];
    }

    // Check asset://<uuid> or bare UUID
    if (auto ures = AssetUuid::parse(uri_or_path)) {
        if (auto it = asset_id_to_index_.find(ures->to_string()); it != asset_id_to_index_.end()) {
            return &nodes_[it->second];
        }
    }

    // Strip file:// and normalize relative or absolute path against project_root_
    std::string_view stripped = direct;
    if (stripped.starts_with("file://")) {
        stripped.remove_prefix(7u);
    }
    fs::path p(stripped);
    const std::string norm = p.lexically_normal().generic_string();
    if (auto it = uri_to_index_.find(norm); it != uri_to_index_.end()) {
        return &nodes_[it->second];
    }
    if (!project_root_.empty()) {
        const fs::path abs_cand = p.is_relative()
            ? canonical_or_abs(project_root_ / p)
            : canonical_or_abs(p);
        const std::string rel = normalize_rel_uri(abs_cand, project_root_);
        if (auto it = uri_to_index_.find(rel); it != uri_to_index_.end()) {
            return &nodes_[it->second];
        }
    }
    return nullptr;
}

std::vector<std::string> AssetDependencyGraph::direct_dependencies(std::string_view uri_or_path) const {
    const AssetDependencyNode* node = find_node(uri_or_path);
    return node ? node->dependencies : std::vector<std::string>{};
}

std::vector<std::string> AssetDependencyGraph::transitive_dependencies(std::string_view uri_or_path) const {
    const AssetDependencyNode* root = find_node(uri_or_path);
    if (!root) return {};

    std::unordered_set<std::string> visited;
    visited.insert(root->uri);
    std::deque<std::string> q;
    std::vector<std::string> out;

    for (const std::string& d : root->dependencies) {
        if (visited.insert(d).second) {
            q.push_back(d);
            out.push_back(d);
        }
    }

    size_t guard = 0u;
    while (!q.empty() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        const std::string cur = std::move(q.front());
        q.pop_front();
        const AssetDependencyNode* cn = find_node(cur);
        if (!cn) continue;
        for (const std::string& nxt : cn->dependencies) {
            if (visited.insert(nxt).second) {
                q.push_back(nxt);
                out.push_back(nxt);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> AssetDependencyGraph::reverse_dependents(std::string_view uri_or_path) const {
    const AssetDependencyNode* node = find_node(uri_or_path);
    return node ? node->reverse_dependents : std::vector<std::string>{};
}

std::vector<std::string> AssetDependencyGraph::transitive_dependents(std::string_view uri_or_path) const {
    const AssetDependencyNode* root = find_node(uri_or_path);
    if (!root) return {};

    std::unordered_set<std::string> visited;
    visited.insert(root->uri);
    std::deque<std::string> q;
    std::vector<std::string> out;

    for (const std::string& p : root->reverse_dependents) {
        if (visited.insert(p).second) {
            q.push_back(p);
            out.push_back(p);
        }
    }

    size_t guard = 0u;
    while (!q.empty() && guard < kMaxGraphTraversalSteps) {
        ++guard;
        const std::string cur = std::move(q.front());
        q.pop_front();
        const AssetDependencyNode* cn = find_node(cur);
        if (!cn) continue;
        for (const std::string& nxt : cn->reverse_dependents) {
            if (visited.insert(nxt).second) {
                q.push_back(nxt);
                out.push_back(nxt);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> AssetDependencyGraph::reachable_topological_order() const {
    std::vector<std::string> out;
    out.reserve(topological_order_.size());
    for (const std::string& u : topological_order_) {
        if (auto it = uri_to_index_.find(u); it != uri_to_index_.end()) {
            if (nodes_[it->second].reachable_from_roots) {
                out.push_back(u);
            }
        }
    }
    return out;
}

// ============================================================================
// Deterministic JSON Serialization & Strict Parser
// ============================================================================

std::string AssetDependencyGraph::to_json(int indent) const {
    const int step = std::max(0, indent);
    const std::string i1 = indent_str(step);
    const std::string i2 = indent_str(step * 2);
    const std::string i3 = indent_str(step * 3);
    const std::string i4 = indent_str(step * 4);
    const char nl = (step > 0) ? '\n' : ' ';

    auto write_str_array = [&](std::ostringstream& oss,
                               const std::vector<std::string>& arr,
                               const std::string& base_ind,
                               const std::string& elem_ind) {
        oss << "[";
        if (!arr.empty()) {
            oss << nl;
            for (size_t k = 0u; k < arr.size(); ++k) {
                oss << elem_ind << "\"" << json_escape(arr[k]) << "\"";
                if (k + 1u < arr.size()) oss << ",";
                oss << nl;
            }
            oss << base_ind;
        }
        oss << "]";
    };

    std::ostringstream oss;
    oss << "{" << nl;
    oss << i1 << "\"schema_version\": " << kDependencyGraphSchemaVersion << "," << nl;
    oss << i1 << "\"project_root\": \"" << json_escape(project_root_.generic_string()) << "\"," << nl;

    oss << i1 << "\"root_uris\": ";
    write_str_array(oss, root_uris_, i1, i2);
    oss << "," << nl;

    oss << i1 << "\"topological_order\": ";
    write_str_array(oss, topological_order_, i1, i2);
    oss << "," << nl;

    oss << i1 << "\"nodes\": [";
    if (!nodes_.empty()) {
        oss << nl;
        for (size_t idx = 0u; idx < nodes_.size(); ++idx) {
            const AssetDependencyNode& nd = nodes_[idx];
            oss << i2 << "{" << nl;
            oss << i3 << "\"uri\": \"" << json_escape(nd.uri) << "\"," << nl;
            oss << i3 << "\"asset_id\": \"" << json_escape(nd.asset_id) << "\"," << nl;
            oss << i3 << "\"type\": \"" << asset_type_to_string(nd.type) << "\"," << nl;
            oss << i3 << "\"file_size_bytes\": " << nd.file_size_bytes << "," << nl;
            oss << i3 << "\"content_sha256\": \"" << nd.content_sha256 << "\"," << nl;
            oss << i3 << "\"import_settings_sha256\": \"" << nd.import_settings_sha256 << "\"," << nl;
            oss << i3 << "\"transitive_sha256\": \"" << nd.transitive_sha256 << "\"," << nl;
            oss << i3 << "\"is_root\": " << (nd.is_root ? "true" : "false") << "," << nl;
            oss << i3 << "\"reachable_from_roots\": " << (nd.reachable_from_roots ? "true" : "false") << "," << nl;
            oss << i3 << "\"dependencies\": ";
            write_str_array(oss, nd.dependencies, i3, i4);
            oss << "," << nl;
            oss << i3 << "\"reverse_dependents\": ";
            write_str_array(oss, nd.reverse_dependents, i3, i4);
            oss << "," << nl;
            oss << i3 << "\"edges\": [";
            if (!nd.edges.empty()) {
                oss << nl;
                for (size_t ei = 0u; ei < nd.edges.size(); ++ei) {
                    const AssetDependencyEdge& e = nd.edges[ei];
                    oss << i4 << "{ \"field\": \"" << json_escape(e.field)
                        << "\", \"raw_uri\": \"" << json_escape(e.raw_uri)
                        << "\", \"target_uri\": \"" << json_escape(e.target_uri)
                        << "\", \"resolved\": " << (e.resolved ? "true" : "false") << " }";
                    if (ei + 1u < nd.edges.size()) oss << ",";
                    oss << nl;
                }
                oss << i3;
            }
            oss << "]" << nl;
            oss << i2 << "}" << (idx + 1u < nodes_.size() ? "," : "") << nl;
        }
        oss << i1;
    }
    oss << "]," << nl;

    oss << i1 << "\"diagnostics\": {" << nl;
    oss << i2 << "\"cycles\": [";
    if (!diagnostics_.cycles.empty()) {
        oss << nl;
        for (size_t ci = 0u; ci < diagnostics_.cycles.size(); ++ci) {
            oss << i3;
            write_str_array(oss, diagnostics_.cycles[ci].path, i3, i4);
            if (ci + 1u < diagnostics_.cycles.size()) oss << ",";
            oss << nl;
        }
        oss << i2;
    }
    oss << "]," << nl;

    oss << i2 << "\"missing_dependencies\": [";
    if (!diagnostics_.missing_dependencies.empty()) {
        oss << nl;
        for (size_t mi = 0u; mi < diagnostics_.missing_dependencies.size(); ++mi) {
            const MissingDependencyDiagnostic& m = diagnostics_.missing_dependencies[mi];
            oss << i3 << "{ \"referencing_uri\": \"" << json_escape(m.referencing_uri)
                << "\", \"field\": \"" << json_escape(m.field)
                << "\", \"missing_uri\": \"" << json_escape(m.missing_uri) << "\" }";
            if (mi + 1u < diagnostics_.missing_dependencies.size()) oss << ",";
            oss << nl;
        }
        oss << i2;
    }
    oss << "]," << nl;

    oss << i2 << "\"orphan_assets\": ";
    write_str_array(oss, diagnostics_.orphan_assets, i2, i3);
    oss << "," << nl;

    oss << i2 << "\"warnings\": ";
    write_str_array(oss, diagnostics_.warnings, i2, i3);
    oss << nl;

    oss << i1 << "}" << nl;
    oss << "}";
    return oss.str();
}

Result<AssetDependencyGraph> AssetDependencyGraph::from_json(std::string_view json_text) {
    StrictJsonParser parser(json_text, true);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    if (root_res->kind != SpanJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Dependency graph JSON root must be an object"));
    }

    auto verify_allowed_keys = [](const SpanJson& obj,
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
                    "Unknown key '" + k + "' in dependency graph JSON (" + std::string(ctx) + ")"));
            }
        }
        return {};
    };

    if (auto st = verify_allowed_keys(
            *root_res,
            {"schema_version", "project_root", "root_uris", "topological_order", "nodes", "diagnostics"},
            "root"); !st) {
        return std::unexpected(st.error());
    }

    const SpanJson* sv = root_res->find("schema_version");
    if (!sv || sv->kind != SpanJson::Kind::Number || !sv->is_uint ||
        sv->uval != static_cast<uint64_t>(kDependencyGraphSchemaVersion)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unsupported or missing dependency graph schema_version"));
    }

    AssetDependencyGraph graph{};
    const SpanJson* pr = root_res->find("project_root");
    if (!pr || pr->kind != SpanJson::Kind::String) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Dependency graph missing string 'project_root'"));
    }
    graph.project_root_ = fs::path(pr->sval);

    auto read_string_array = [](const SpanJson* arr, std::vector<std::string>& dst, std::string_view name) -> Status {
        if (!arr || arr->kind != SpanJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Dependency graph missing array '" + std::string(name) + "'"));
        }
        dst.reserve(arr->aval.size());
        for (const SpanJson& item : arr->aval) {
            if (item.kind != SpanJson::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Non-string element in '" + std::string(name) + "'"));
            }
            dst.push_back(item.sval);
        }
        return {};
    };

    if (auto st = read_string_array(root_res->find("root_uris"), graph.root_uris_, "root_uris"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_string_array(root_res->find("topological_order"), graph.topological_order_, "topological_order"); !st) {
        return std::unexpected(st.error());
    }

    const SpanJson* nodes_j = root_res->find("nodes");
    if (!nodes_j || nodes_j->kind != SpanJson::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Dependency graph missing array 'nodes'"));
    }

    graph.nodes_.reserve(nodes_j->aval.size());
    for (const SpanJson& nj : nodes_j->aval) {
        if (nj.kind != SpanJson::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Dependency graph node must be an object"));
        }
        if (auto st = verify_allowed_keys(
                nj,
                {"uri", "asset_id", "type", "file_size_bytes", "content_sha256",
                 "import_settings_sha256", "transitive_sha256", "is_root",
                 "reachable_from_roots", "dependencies", "reverse_dependents", "edges"},
                "node"); !st) {
            return std::unexpected(st.error());
        }
        AssetDependencyNode nd{};
        const SpanJson* uri_j = nj.find("uri");
        const SpanJson* aid_j = nj.find("asset_id");
        const SpanJson* typ_j = nj.find("type");
        const SpanJson* fsz_j = nj.find("file_size_bytes");
        const SpanJson* csha_j = nj.find("content_sha256");
        const SpanJson* isha_j = nj.find("import_settings_sha256");
        const SpanJson* tsha_j = nj.find("transitive_sha256");
        const SpanJson* root_j = nj.find("is_root");
        const SpanJson* reach_j = nj.find("reachable_from_roots");

        if (!uri_j || uri_j->kind != SpanJson::Kind::String || uri_j->sval.empty() ||
            !aid_j || aid_j->kind != SpanJson::Kind::String || aid_j->sval.empty() ||
            !typ_j || typ_j->kind != SpanJson::Kind::String ||
            !fsz_j || fsz_j->kind != SpanJson::Kind::Number || !fsz_j->is_uint ||
            !csha_j || csha_j->kind != SpanJson::Kind::String || !is_valid_sha256_hex(csha_j->sval) ||
            !isha_j || isha_j->kind != SpanJson::Kind::String || !is_valid_sha256_hex(isha_j->sval) ||
            !tsha_j || tsha_j->kind != SpanJson::Kind::String || !is_valid_sha256_hex(tsha_j->sval) ||
            !root_j || root_j->kind != SpanJson::Kind::Bool ||
            !reach_j || reach_j->kind != SpanJson::Kind::Bool) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Malformed node entry in dependency graph JSON"));
        }

        if (graph.uri_to_index_.contains(uri_j->sval)) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Duplicate node URI in dependency graph JSON: " + uri_j->sval));
        }

        nd.uri = uri_j->sval;
        nd.asset_id = aid_j->sval;
        nd.type = parse_asset_type(typ_j->sval);
        nd.file_size_bytes = fsz_j->uval;
        nd.content_sha256 = to_lower_ascii(csha_j->sval);
        nd.import_settings_sha256 = to_lower_ascii(isha_j->sval);
        nd.transitive_sha256 = to_lower_ascii(tsha_j->sval);
        nd.is_root = root_j->bval;
        nd.reachable_from_roots = reach_j->bval;
        if (!graph.project_root_.empty()) {
            nd.abs_path = graph.project_root_ / fs::path(nd.uri);
        }

        if (auto st = read_string_array(nj.find("dependencies"), nd.dependencies, "dependencies"); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = read_string_array(nj.find("reverse_dependents"), nd.reverse_dependents, "reverse_dependents"); !st) {
            return std::unexpected(st.error());
        }

        const SpanJson* edges_j = nj.find("edges");
        if (!edges_j || edges_j->kind != SpanJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Node missing array 'edges'"));
        }
        nd.edges.reserve(edges_j->aval.size());
        for (const SpanJson& ej : edges_j->aval) {
            if (ej.kind != SpanJson::Kind::Object) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Edge entry must be an object"));
            }
            if (auto st = verify_allowed_keys(ej, {"field", "raw_uri", "target_uri", "resolved"}, "edge"); !st) {
                return std::unexpected(st.error());
            }
            const SpanJson* f = ej.find("field");
            const SpanJson* ru = ej.find("raw_uri");
            const SpanJson* tu = ej.find("target_uri");
            const SpanJson* res = ej.find("resolved");
            if (!f || f->kind != SpanJson::Kind::String ||
                !ru || ru->kind != SpanJson::Kind::String ||
                !tu || tu->kind != SpanJson::Kind::String ||
                !res || res->kind != SpanJson::Kind::Bool) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed edge entry in dependency graph JSON"));
            }
            AssetDependencyEdge e{};
            e.field = f->sval;
            e.raw_uri = ru->sval;
            e.target_uri = tu->sval;
            e.resolved = res->bval;
            nd.edges.push_back(std::move(e));
        }

        const size_t idx = graph.nodes_.size();
        graph.uri_to_index_[nd.uri] = idx;
        graph.asset_id_to_index_[nd.asset_id] = idx;
        graph.nodes_.push_back(std::move(nd));
    }

    const SpanJson* diag_j = root_res->find("diagnostics");
    if (!diag_j || diag_j->kind != SpanJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Dependency graph missing 'diagnostics' object"));
    }
    if (auto st = verify_allowed_keys(
            *diag_j, {"cycles", "missing_dependencies", "orphan_assets", "warnings"}, "diagnostics"); !st) {
        return std::unexpected(st.error());
    }

    const SpanJson* cyc_j = diag_j->find("cycles");
    if (!cyc_j || cyc_j->kind != SpanJson::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Diagnostics missing 'cycles' array"));
    }
    for (const SpanJson& cj : cyc_j->aval) {
        std::vector<std::string> path;
        if (auto st = read_string_array(&cj, path, "cycles[]"); !st) {
            return std::unexpected(st.error());
        }
        if (path.size() < 2u) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid cycle path length in diagnostics"));
        }
        graph.diagnostics_.cycles.push_back(DependencyCycleDiagnostic{std::move(path)});
    }

    const SpanJson* miss_j = diag_j->find("missing_dependencies");
    if (!miss_j || miss_j->kind != SpanJson::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Diagnostics missing 'missing_dependencies' array"));
    }
    for (const SpanJson& mj : miss_j->aval) {
        if (mj.kind != SpanJson::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Missing dependency entry must be an object"));
        }
        if (auto st = verify_allowed_keys(
                mj, {"referencing_uri", "field", "missing_uri"}, "missing_dependency"); !st) {
            return std::unexpected(st.error());
        }
        const SpanJson* ref = mj.find("referencing_uri");
        const SpanJson* fld = mj.find("field");
        const SpanJson* mu = mj.find("missing_uri");
        if (!ref || ref->kind != SpanJson::Kind::String ||
            !fld || fld->kind != SpanJson::Kind::String ||
            !mu || mu->kind != SpanJson::Kind::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Malformed missing dependency entry"));
        }
        graph.diagnostics_.missing_dependencies.push_back(
            MissingDependencyDiagnostic{ref->sval, fld->sval, mu->sval});
    }

    if (auto st = read_string_array(diag_j->find("orphan_assets"), graph.diagnostics_.orphan_assets, "orphan_assets"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_string_array(diag_j->find("warnings"), graph.diagnostics_.warnings, "warnings"); !st) {
        return std::unexpected(st.error());
    }

    return graph;
}

std::string serialize_dependency_graph_json(const AssetDependencyGraph& graph, int indent) {
    return graph.to_json(indent);
}

Result<AssetDependencyGraph> parse_dependency_graph_json(std::string_view json_text) {
    return AssetDependencyGraph::from_json(json_text);
}

} // namespace stratum::assets
