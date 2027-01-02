#include "stratum/assets/gltf_scene.hpp"
#include "stratum/core/charconv.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <unordered_map>

namespace stratum::assets {

namespace {

constexpr uint32_t kMaxJsonDepth = 128u;
constexpr size_t kMaxEncodedBytes = 512u * 1024u * 1024u; // 512 MiB safety cap

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string url_decode_path(std::string_view uri) {
    std::string out;
    out.reserve(uri.size());
    for (size_t i = 0; i < uri.size(); ++i) {
        if (uri[i] == '%' && i + 2 < uri.size()) {
            const int hi = hex_nibble(uri[i + 1]);
            const int lo = hex_nibble(uri[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(uri[i]);
    }
    return out;
}

Result<std::filesystem::path> resolve_safe_external_uri(const std::filesystem::path& base_dir,
                                                        std::string_view uri) {
    const std::string decoded = url_decode_path(uri);
    if (decoded.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Empty external glTF URI"));
    }
    for (char c : decoded) {
        if (c == '\0' || c == '\\') {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Invalid character in external glTF URI: " + std::string(uri)));
        }
    }
    const std::filesystem::path rel(decoded);
    if (rel.is_absolute() || rel.has_root_path() || rel.has_root_name()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "External glTF URI must not be absolute: " + std::string(uri)));
    }
    const std::filesystem::path norm = rel.lexically_normal();
    for (const auto& part : norm) {
        if (part == "..") {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "External glTF URI escapes base directory: " + std::string(uri)));
        }
    }
    if (base_dir.empty()) {
        return norm;
    }
    const std::filesystem::path combined = base_dir / norm;
    std::error_code ec1;
    std::error_code ec2;
    const std::filesystem::path canon_base = std::filesystem::weakly_canonical(base_dir, ec1);
    const std::filesystem::path canon_target = std::filesystem::weakly_canonical(combined, ec2);
    if (!ec1 && !ec2) {
        const std::filesystem::path rel_inside = canon_target.lexically_relative(canon_base);
        if (rel_inside.empty() || *rel_inside.begin() == "..") {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "External glTF URI resolves outside base directory: " + std::string(uri)));
        }
    }
    return combined;
}

Result<std::vector<uint8_t>> read_binary_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open file: " + path.string()));
    }
    const std::streamoff size = ifs.tellg();
    if (size < 0 || static_cast<uint64_t>(size) > kMaxEncodedBytes) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Invalid or oversized file: " + path.string()));
    }
    std::vector<uint8_t> out(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    if (size > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), size)) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed reading file: " + path.string()));
    }
    return out;
}

Result<std::vector<uint8_t>> decode_base64(std::string_view input) {
    static constexpr auto kTable = []() constexpr {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) {
            t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
            t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
        }
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    std::vector<uint8_t> out;
    out.reserve((input.size() / 4u) * 3u);
    uint32_t acc = 0;
    int bits = 0;
    bool seen_pad = false;

    for (char raw : input) {
        if (raw == ' ' || raw == '\t' || raw == '\r' || raw == '\n') {
            continue;
        }
        if (raw == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Invalid characters after base64 padding"));
        }
        const int8_t val = kTable[static_cast<unsigned char>(raw)];
        if (val < 0) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Invalid base64 character in data URI"));
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

Result<std::pair<std::string, std::vector<uint8_t>>> decode_data_uri(std::string_view uri) {
    if (!uri.starts_with("data:")) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Not a data: URI"));
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Malformed data: URI (missing comma)"));
    }
    const std::string_view meta = uri.substr(5, comma - 5);
    const std::string_view payload = uri.substr(comma + 1);
    const size_t semi = meta.find(';');
    const std::string mime = (semi != std::string_view::npos)
        ? std::string(meta.substr(0, semi))
        : std::string(meta);
    if (meta.find(";base64") == std::string_view::npos) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Only base64-encoded data: URIs are supported in glTF"));
    }
    auto bytes = decode_base64(payload);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return std::make_pair(mime, std::move(*bytes));
}

// --- Self-contained depth-bounded JSON parser for glTF 2.0 ---

struct GltfJson {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<GltfJson> aval;
    std::unordered_map<std::string, GltfJson> oval;

    [[nodiscard]] const GltfJson* find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = oval.find(std::string(key));
        return it != oval.end() ? &it->second : nullptr;
    }

    [[nodiscard]] bool is_object() const noexcept { return kind == Kind::Object; }
    [[nodiscard]] bool is_array()  const noexcept { return kind == Kind::Array; }
    [[nodiscard]] bool is_string() const noexcept { return kind == Kind::String; }
    [[nodiscard]] bool is_number() const noexcept { return kind == Kind::Number; }
    [[nodiscard]] bool is_bool()   const noexcept { return kind == Kind::Bool; }

    [[nodiscard]] double as_double(double fallback = 0.0) const noexcept {
        return (kind == Kind::Number && std::isfinite(nval)) ? nval : fallback;
    }
    [[nodiscard]] float as_float(float fallback = 0.0f) const noexcept {
        if (kind != Kind::Number || !std::isfinite(nval)) return fallback;
        if (nval > static_cast<double>(std::numeric_limits<float>::max()) ||
            nval < static_cast<double>(std::numeric_limits<float>::lowest())) {
            return fallback;
        }
        return static_cast<float>(nval);
    }
    [[nodiscard]] std::optional<int32_t> try_i32() const noexcept {
        if (kind != Kind::Number || !std::isfinite(nval) || std::trunc(nval) != nval ||
            nval < -2147483648.0 || nval > 2147483647.0) {
            return std::nullopt;
        }
        return static_cast<int32_t>(nval);
    }
    [[nodiscard]] std::optional<uint32_t> try_u32() const noexcept {
        if (kind != Kind::Number || !std::isfinite(nval) || std::trunc(nval) != nval ||
            nval < 0.0 || nval > 4294967295.0) {
            return std::nullopt;
        }
        return static_cast<uint32_t>(nval);
    }
    [[nodiscard]] std::optional<size_t> try_size() const noexcept {
        if (kind != Kind::Number || !std::isfinite(nval) || std::trunc(nval) != nval ||
            nval < 0.0 || nval >= 18446744073709551616.0) {
            return std::nullopt;
        }
        const uint64_t u = static_cast<uint64_t>(nval);
        if (u > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return std::nullopt;
        }
        return static_cast<size_t>(u);
    }
    [[nodiscard]] int32_t as_i32(int32_t fallback = -1) const noexcept {
        return try_i32().value_or(fallback);
    }
    [[nodiscard]] uint32_t as_u32(uint32_t fallback = 0u) const noexcept {
        return try_u32().value_or(fallback);
    }
    [[nodiscard]] size_t as_size(size_t fallback = 0u) const noexcept {
        return try_size().value_or(fallback);
    }
};

Result<size_t> require_nonneg_size(const GltfJson& obj, std::string_view key, std::string_view ctx) {
    const GltfJson* field = obj.find(key);
    if (!field) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "glTF " + std::string(ctx) + " missing required field '" + std::string(key) + "'"));
    }
    const auto val = field->try_size();
    if (!val) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "glTF " + std::string(ctx) + " invalid non-negative integer '" + std::string(key) + "'"));
    }
    return *val;
}

Result<size_t> optional_nonneg_size(const GltfJson& obj, std::string_view key, size_t default_val, std::string_view ctx) {
    const GltfJson* field = obj.find(key);
    if (!field) {
        return default_val;
    }
    const auto val = field->try_size();
    if (!val) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "glTF " + std::string(ctx) + " invalid non-negative integer '" + std::string(key) + "'"));
    }
    return *val;
}

class GltfJsonParser {
public:
    explicit GltfJsonParser(std::string_view src) noexcept : src_(src) {}

    Result<GltfJson> parse() {
        skip_ws();
        auto val = parse_value(0);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing characters in glTF JSON"));
        }
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    Result<GltfJson> parse_value(uint32_t depth) {
        if (depth > kMaxJsonDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF JSON nesting depth exceeded"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected EOF in glTF JSON"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            GltfJson v;
            v.kind = GltfJson::Kind::String;
            v.sval = std::move(*s);
            return v;
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4;
            GltfJson v;
            v.kind = GltfJson::Kind::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5;
            GltfJson v;
            v.kind = GltfJson::Kind::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4;
            return GltfJson{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected token in glTF JSON"));
    }

    Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in glTF JSON"));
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
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated string escape in glTF JSON"));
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
                            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated \\u escape in glTF JSON"));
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
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid string escape in glTF JSON"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in glTF JSON"));
    }

    Result<GltfJson> parse_number() {
        const size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                if ((c == '+' || c == '-') &&
                    (pos_ == start || (src_[pos_ - 1] != 'e' && src_[pos_ - 1] != 'E'))) {
                    break;
                }
                ++pos_;
            } else {
                break;
            }
        }
        const std::string_view tok = src_.substr(start, pos_ - start);
        double val = 0.0;
        const auto [ptr, ec] = stratum::core::from_chars_fp(tok.data(), tok.data() + tok.size(), val);
        if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(val)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in glTF JSON"));
        }
        GltfJson v;
        v.kind = GltfJson::Kind::Number;
        v.nval = val;
        return v;
    }

    Result<GltfJson> parse_array(uint32_t depth) {
        ++pos_; // '['
        GltfJson v;
        v.kind = GltfJson::Kind::Array;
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
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in glTF JSON array"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated glTF JSON array"));
    }

    Result<GltfJson> parse_object(uint32_t depth) {
        ++pos_; // '{'
        GltfJson v;
        v.kind = GltfJson::Kind::Object;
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
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in glTF JSON object"));
            }
            ++pos_;
            auto val = parse_value(depth);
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
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in glTF JSON object"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated glTF JSON object"));
    }

    std::string_view src_;
    size_t pos_ = 0;
};

// --- Accessor / BufferView decoding helpers ---

struct BufferViewInfo {
    size_t buffer_index = 0;
    size_t byte_offset = 0;
    size_t byte_length = 0;
    size_t byte_stride = 0;
};

struct AccessorSlice {
    const uint8_t* base = nullptr;
    size_t count = 0;
    size_t stride = 0;
    int32_t component_type = 0;
    uint32_t component_count = 0;
    bool normalized = false;
};

size_t gltf_component_byte_size(int32_t component_type) noexcept {
    switch (component_type) {
        case 5120: // BYTE
        case 5121: // UNSIGNED_BYTE
            return 1u;
        case 5122: // SHORT
        case 5123: // UNSIGNED_SHORT
            return 2u;
        case 5125: // UNSIGNED_INT
        case 5126: // FLOAT
            return 4u;
        default:
            return 0u;
    }
}

uint32_t gltf_type_component_count(std::string_view type_name) noexcept {
    if (type_name == "SCALAR") return 1u;
    if (type_name == "VEC2")   return 2u;
    if (type_name == "VEC3")   return 3u;
    if (type_name == "VEC4")   return 4u;
    if (type_name == "MAT2")   return 4u;
    if (type_name == "MAT3")   return 9u;
    if (type_name == "MAT4")   return 16u;
    return 0u;
}

float read_accessor_scalar_f32(const uint8_t* ptr, int32_t comp_type, bool normalized) noexcept {
    switch (comp_type) {
        case 5126: { // FLOAT
            float f = 0.0f;
            std::memcpy(&f, ptr, sizeof(float));
            return std::isfinite(f) ? f : 0.0f;
        }
        case 5120: { // BYTE
            const int8_t v = static_cast<int8_t>(*ptr);
            return normalized ? std::max(static_cast<float>(v) / 127.0f, -1.0f) : static_cast<float>(v);
        }
        case 5121: { // UNSIGNED_BYTE
            const uint8_t v = *ptr;
            return normalized ? static_cast<float>(v) / 255.0f : static_cast<float>(v);
        }
        case 5122: { // SHORT
            int16_t v = 0;
            std::memcpy(&v, ptr, sizeof(v));
            return normalized ? std::max(static_cast<float>(v) / 32767.0f, -1.0f) : static_cast<float>(v);
        }
        case 5123: { // UNSIGNED_SHORT
            uint16_t v = 0;
            std::memcpy(&v, ptr, sizeof(v));
            return normalized ? static_cast<float>(v) / 65535.0f : static_cast<float>(v);
        }
        case 5125: { // UNSIGNED_INT
            uint32_t v = 0;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        default:
            return 0.0f;
    }
}

Result<AccessorSlice> resolve_accessor(const GltfJson& root,
                                       int32_t accessor_idx,
                                       const std::vector<BufferViewInfo>& views,
                                       const std::vector<std::vector<uint8_t>>& buffers) {
    const GltfJson* accessors = root.find("accessors");
    if (!accessors || !accessors->is_array() ||
        accessor_idx < 0 || static_cast<size_t>(accessor_idx) >= accessors->aval.size()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor index out of range"));
    }
    const GltfJson& acc = accessors->aval[static_cast<size_t>(accessor_idx)];
    if (!acc.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor must be an object"));
    }

    const GltfJson* ct_j = acc.find("componentType");
    const GltfJson* type_j = acc.find("type");
    if (!ct_j || !type_j || !type_j->is_string()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor missing required fields"));
    }

    auto bv_idx_res = require_nonneg_size(acc, "bufferView", "accessor");
    if (!bv_idx_res) return std::unexpected(bv_idx_res.error());
    if (*bv_idx_res >= views.size()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor bufferView index out of range"));
    }
    const BufferViewInfo& bv = views[*bv_idx_res];
    if (bv.buffer_index >= buffers.size()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView buffer index out of range"));
    }
    const std::vector<uint8_t>& buf = buffers[bv.buffer_index];

    const auto comp_type_opt = ct_j->try_i32();
    if (!comp_type_opt) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF accessor componentType"));
    }
    const int32_t comp_type = *comp_type_opt;
    const size_t comp_sz = gltf_component_byte_size(comp_type);
    const uint32_t comp_cnt = gltf_type_component_count(type_j->sval);
    if (comp_sz == 0 || comp_cnt == 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unsupported glTF accessor component/type"));
    }

    auto count_res = require_nonneg_size(acc, "count", "accessor");
    if (!count_res) return std::unexpected(count_res.error());
    auto acc_offset_res = optional_nonneg_size(acc, "byteOffset", 0u, "accessor");
    if (!acc_offset_res) return std::unexpected(acc_offset_res.error());
    const size_t count = *count_res;
    const size_t acc_offset = *acc_offset_res;
    const size_t elem_size = comp_sz * static_cast<size_t>(comp_cnt);
    const size_t stride = (bv.byte_stride > 0) ? bv.byte_stride : elem_size;
    if (stride < elem_size) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView byteStride smaller than element size"));
    }

    if (bv.byte_offset > buf.size() || bv.byte_length > buf.size() - bv.byte_offset) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView exceeds buffer bounds"));
    }
    if (acc_offset > bv.byte_length) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor byteOffset exceeds bufferView"));
    }
    if (count > 0) {
        const size_t avail = bv.byte_length - acc_offset;
        if (elem_size > avail) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor exceeds bufferView bounds"));
        }
        const size_t max_tail = (avail - elem_size) / stride;
        if (count - 1u > max_tail) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor count overflows bufferView bounds"));
        }
    }

    AccessorSlice slice{};
    slice.base = buf.data() + bv.byte_offset + acc_offset;
    slice.count = count;
    slice.stride = stride;
    slice.component_type = comp_type;
    slice.component_count = comp_cnt;
    slice.normalized = acc.find("normalized") && acc.find("normalized")->is_bool() && acc.find("normalized")->bval;
    return slice;
}

// --- Normal & Tangent generation ---

Float3 safe_normalize_f3(Float3 v, Float3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const Vec3 vv(v);
    const float lsq = length_sq(vv);
    if (!std::isfinite(lsq) || lsq <= 1e-20f) {
        return fallback;
    }
    return (vv * (1.0f / std::sqrt(lsq))).to_float3();
}

Float3 build_ortho_tangent(Float3 n) noexcept {
    const Vec3 nv(n);
    const Vec3 up = (std::abs(nv.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    return normalize(cross(up, nv)).to_float3();
}

void generate_missing_normals_and_tangents(const std::vector<Float3>& positions,
                                           std::vector<Float3>& normals,
                                           std::vector<Float3>& tangents,
                                           const std::vector<Float2>& uvs,
                                           const std::vector<uint32_t>& indices,
                                           bool has_normals,
                                           bool has_tangents) {
    const size_t n_verts = positions.size();
    if (!has_normals) {
        normals.assign(n_verts, {0.0f, 0.0f, 0.0f});
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const uint32_t i0 = indices[i + 0];
            const uint32_t i1 = indices[i + 1];
            const uint32_t i2 = indices[i + 2];
            if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) continue;
            const Vec3 p0(positions[i0]);
            const Vec3 p1(positions[i1]);
            const Vec3 p2(positions[i2]);
            const Vec3 fn = cross(p1 - p0, p2 - p0);
            normals[i0].x += fn.x; normals[i0].y += fn.y; normals[i0].z += fn.z;
            normals[i1].x += fn.x; normals[i1].y += fn.y; normals[i1].z += fn.z;
            normals[i2].x += fn.x; normals[i2].y += fn.y; normals[i2].z += fn.z;
        }
        for (size_t v = 0; v < n_verts; ++v) {
            normals[v] = safe_normalize_f3(normals[v], {0.0f, 1.0f, 0.0f});
        }
    } else {
        for (size_t v = 0; v < n_verts; ++v) {
            normals[v] = safe_normalize_f3(normals[v], {0.0f, 1.0f, 0.0f});
        }
    }

    if (!has_tangents) {
        std::vector<Vec3> tan_accum(n_verts, Vec3::zero());
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const uint32_t i0 = indices[i + 0];
            const uint32_t i1 = indices[i + 1];
            const uint32_t i2 = indices[i + 2];
            if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) continue;
            const Vec3 e1 = Vec3(positions[i1]) - Vec3(positions[i0]);
            const Vec3 e2 = Vec3(positions[i2]) - Vec3(positions[i0]);
            const float du1 = uvs[i1].x - uvs[i0].x;
            const float dv1 = uvs[i1].y - uvs[i0].y;
            const float du2 = uvs[i2].x - uvs[i0].x;
            const float dv2 = uvs[i2].y - uvs[i0].y;
            const float det = du1 * dv2 - du2 * dv1;
            if (std::abs(det) > 1e-10f) {
                const float inv_det = 1.0f / det;
                const Vec3 t = (e1 * dv2 - e2 * dv1) * inv_det;
                tan_accum[i0] += t;
                tan_accum[i1] += t;
                tan_accum[i2] += t;
            }
        }
        tangents.resize(n_verts);
        for (size_t v = 0; v < n_verts; ++v) {
            const Vec3 n(normals[v]);
            const Vec3 t = tan_accum[v] - n * dot(n, tan_accum[v]);
            if (length_sq(t) > 1e-12f) {
                tangents[v] = normalize(t).to_float3();
            } else {
                tangents[v] = build_ortho_tangent(normals[v]);
            }
        }
    } else {
        for (size_t v = 0; v < n_verts; ++v) {
            const Vec3 n(normals[v]);
            const Vec3 t = Vec3(tangents[v]) - n * dot(n, Vec3(tangents[v]));
            tangents[v] = (length_sq(t) > 1e-12f) ? normalize(t).to_float3() : build_ortho_tangent(normals[v]);
        }
    }
}

// --- Matrix TRS decomposition ---

Quat quat_from_rot_basis(Vec3 c0, Vec3 c1, Vec3 c2) noexcept {
    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;

    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

void decompose_gltf_matrix(const float m[16], Float3& out_t, Quat& out_r, Float3& out_s) noexcept {
    // glTF matrix is column-major: m[0..3]=col0, m[4..7]=col1, m[8..11]=col2, m[12..15]=col3
    out_t = {m[12], m[13], m[14]};
    Vec3 c0(m[0], m[1], m[2]);
    Vec3 c1(m[4], m[5], m[6]);
    Vec3 c2(m[8], m[9], m[10]);

    float sx = length(c0);
    float sy = length(c1);
    float sz = length(c2);

    Vec3 r0 = (sx > 1e-7f) ? (c0 * (1.0f / sx)) : Vec3(1.0f, 0.0f, 0.0f);
    Vec3 r1 = (sy > 1e-7f) ? (c1 * (1.0f / sy)) : Vec3(0.0f, 1.0f, 0.0f);
    Vec3 r2 = (sz > 1e-7f) ? (c2 * (1.0f / sz)) : Vec3(0.0f, 0.0f, 1.0f);

    // Ensure right-handed orthonormal rotation basis
    if (dot(cross(r0, r1), r2) < 0.0f) {
        r2 = -r2;
    }
    r1 = normalize(r1 - r0 * dot(r0, r1));
    if (length_sq(r1) < 1e-12f) {
        r1 = Vec3(build_ortho_tangent(r0.to_float3()));
    }
    r2 = normalize(cross(r0, r1));

    out_r = quat_from_rot_basis(r0, r1, r2);
    out_s = {
        std::max(sx, 1e-4f),
        std::max(sy, 1e-4f),
        std::max(sz, 1e-4f)
    };
}

// Bilinear RGBA8 sampling at normalized UV in [0, 1]
std::array<float, 4> sample_bilinear_rgba8(const TextureData& tex, float u, float v) noexcept {
    const float fx = std::clamp(u * static_cast<float>(tex.width) - 0.5f,
                                0.0f, static_cast<float>(tex.width - 1u));
    const float fy = std::clamp(v * static_cast<float>(tex.height) - 0.5f,
                                0.0f, static_cast<float>(tex.height - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    const uint32_t x1 = std::min(x0 + 1u, tex.width - 1u);
    const uint32_t y1 = std::min(y0 + 1u, tex.height - 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    auto px = [&](uint32_t x, uint32_t y) -> const uint8_t* {
        return tex.rgba8.data() + (static_cast<size_t>(y) * tex.width + x) * 4u;
    };
    const uint8_t* p00 = px(x0, y0);
    const uint8_t* p10 = px(x1, y0);
    const uint8_t* p01 = px(x0, y1);
    const uint8_t* p11 = px(x1, y1);

    std::array<float, 4> out{};
    for (size_t c = 0; c < 4u; ++c) {
        const float top = static_cast<float>(p00[c]) * (1.0f - tx) + static_cast<float>(p10[c]) * tx;
        const float bot = static_cast<float>(p01[c]) * (1.0f - tx) + static_cast<float>(p11[c]) * tx;
        out[c] = (top * (1.0f - ty) + bot * ty) / 255.0f;
    }
    return out;
}

GltfTextureRef parse_texture_ref(const GltfJson* obj,
                                 const std::vector<int32_t>& tex_to_image) {
    GltfTextureRef ref{};
    if (!obj || !obj->is_object()) {
        return ref;
    }
    const GltfJson* idx_j = obj->find("index");
    if (!idx_j || !idx_j->is_number()) {
        return ref;
    }
    const int32_t tex_idx = idx_j->as_i32(-1);
    if (tex_idx >= 0 && static_cast<size_t>(tex_idx) < tex_to_image.size()) {
        ref.image_index = tex_to_image[static_cast<size_t>(tex_idx)];
    }
    if (const GltfJson* tc = obj->find("texCoord"); tc && tc->is_number()) {
        ref.tex_coord = tc->as_u32(0u);
    }
    if (const GltfJson* sc = obj->find("scale"); sc && sc->is_number()) {
        ref.scale = sc->as_float(1.0f);
    }
    if (const GltfJson* st = obj->find("strength"); st && st->is_number()) {
        ref.strength = st->as_float(1.0f);
    }
    return ref;
}

std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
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
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string serialize_gltf_json_compact(const GltfJson& j) {
    switch (j.kind) {
        case GltfJson::Kind::Null:
            return "null";
        case GltfJson::Kind::Bool:
            return j.bval ? "true" : "false";
        case GltfJson::Kind::Number: {
            char buf[64];
            if (std::isfinite(j.nval) && std::trunc(j.nval) == j.nval &&
                j.nval >= -9007199254740992.0 && j.nval <= 9007199254740992.0) {
                std::snprintf(buf, sizeof(buf), "%.0f", j.nval == 0.0 ? 0.0 : j.nval);
            } else {
                std::snprintf(buf, sizeof(buf), "%.9g", j.nval == 0.0 ? 0.0 : j.nval);
            }
            return std::string(buf);
        }
        case GltfJson::Kind::String:
            return json_escape_str(j.sval);
        case GltfJson::Kind::Array: {
            std::string out = "[";
            for (size_t i = 0; i < j.aval.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += serialize_gltf_json_compact(j.aval[i]);
            }
            out.push_back(']');
            return out;
        }
        case GltfJson::Kind::Object: {
            std::vector<std::string> keys;
            keys.reserve(j.oval.size());
            for (const auto& [k, _] : j.oval) keys.push_back(k);
            std::sort(keys.begin(), keys.end());
            std::string out = "{";
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_escape_str(keys[i]);
                out.push_back(':');
                out += serialize_gltf_json_compact(j.oval.at(keys[i]));
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

void parse_stratum_extras(const GltfJson* extras_obj,
                          GltfStratumExtras& out_extras,
                          std::string& out_raw_json) {
    if (!extras_obj || !extras_obj->is_object()) {
        return;
    }
    out_raw_json = serialize_gltf_json_compact(*extras_obj);

    auto read_str_field = [](const GltfJson& obj, std::string_view key, std::string& dst) {
        if (const GltfJson* v = obj.find(key); v && v->is_string() && !v->sval.empty()) {
            dst = v->sval;
        }
    };

    // 1. Flat Blender custom property conventions (exported by Blender with export_extras=True)
    read_str_field(*extras_obj, "stratum_entity_id", out_extras.entity_id);
    read_str_field(*extras_obj, "stratum_material_graph", out_extras.material_graph_uri);
    read_str_field(*extras_obj, "stratum_material_graph_uri", out_extras.material_graph_uri);
    read_str_field(*extras_obj, "stratum_anim_graph", out_extras.anim_graph_uri);
    read_str_field(*extras_obj, "stratum_anim_graph_uri", out_extras.anim_graph_uri);
    read_str_field(*extras_obj, "stratum_prefab_uri", out_extras.prefab_uri);
    read_str_field(*extras_obj, "stratum_scene_revision", out_extras.scene_revision);
    read_str_field(*extras_obj, "stratum_export_scope", out_extras.export_scope);

    // 2. Structured nested extras.stratum object (exported by Stratum's GLB writer; takes priority)
    if (const GltfJson* st = extras_obj->find("stratum"); st && st->is_object()) {
        read_str_field(*st, "entity_id", out_extras.entity_id);
        read_str_field(*st, "material_graph_uri", out_extras.material_graph_uri);
        read_str_field(*st, "anim_graph_uri", out_extras.anim_graph_uri);
        read_str_field(*st, "prefab_uri", out_extras.prefab_uri);
        read_str_field(*st, "scene_revision", out_extras.scene_revision);
        read_str_field(*st, "export_scope", out_extras.export_scope);
        read_str_field(*st, "physics_body", out_extras.physics_body);

        if (const GltfJson* v = st->find("physics_mass"); v && v->is_number()) {
            out_extras.physics_mass = std::max(0.0f, v->as_float(0.0f));
        }
        if (const GltfJson* v = st->find("physics_restitution"); v && v->is_number()) {
            out_extras.physics_restitution = std::clamp(v->as_float(0.2f), 0.0f, 1.0f);
        }
        if (const GltfJson* v = st->find("physics_friction"); v && v->is_number()) {
            out_extras.physics_friction = std::max(0.0f, v->as_float(0.6f));
        }
        if (const GltfJson* v = st->find("physics_collision_layer"); v && v->is_number()) {
            out_extras.physics_collision_layer = v->as_u32(0u);
        }
        if (const GltfJson* v = st->find("physics_collision_mask"); v && v->is_number()) {
            out_extras.physics_collision_mask = v->as_u32(0u);
        }
        if (const GltfJson* v = st->find("physics_is_trigger"); v && v->is_bool()) {
            out_extras.has_physics_trigger = true;
            out_extras.physics_is_trigger = v->bval;
        }
        if (const GltfJson* v = st->find("physics_enable_ccd"); v && v->is_bool()) {
            out_extras.has_physics_ccd = true;
            out_extras.physics_enable_ccd = v->bval;
        }

        // Preserve any extra custom string/scalar keys inside extras.stratum deterministically
        std::vector<std::string> keys;
        keys.reserve(st->oval.size());
        for (const auto& [k, _] : st->oval) {
            if (k == "entity_id" || k == "material_graph_uri" || k == "anim_graph_uri" ||
                k == "prefab_uri" || k == "scene_revision" || k == "export_scope" ||
                k == "physics_body" || k == "physics_mass" || k == "physics_restitution" ||
                k == "physics_friction" || k == "physics_collision_layer" ||
                k == "physics_collision_mask" || k == "physics_is_trigger" ||
                k == "physics_enable_ccd") {
                continue;
            }
            keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        for (const std::string& k : keys) {
            const GltfJson& val = st->oval.at(k);
            out_extras.custom_props.emplace_back(
                k, val.is_string() ? val.sval : serialize_gltf_json_compact(val));
        }
    }
}

} // namespace

Result<GlbChunks> unpack_glb(std::span<const uint8_t> bytes) {
    if (bytes.size() < 20u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "GLB buffer truncated (< 20 bytes)"));
    }
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t total_len = 0;
    std::memcpy(&magic, bytes.data() + 0, 4);
    std::memcpy(&version, bytes.data() + 4, 4);
    std::memcpy(&total_len, bytes.data() + 8, 4);

    if (magic != kGlbMagic) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid GLB magic header"));
    }
    if (version != kGlbVersion2) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported GLB version (expected 2)"));
    }
    if (total_len < 20u || total_len > bytes.size()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "GLB length exceeds file size"));
    }

    size_t cursor = 12u;
    bool found_json = false;
    GlbChunks out{};

    while (cursor + 8u <= total_len) {
        uint32_t chunk_len = 0;
        uint32_t chunk_type = 0;
        std::memcpy(&chunk_len, bytes.data() + cursor, 4);
        std::memcpy(&chunk_type, bytes.data() + cursor + 4, 4);
        cursor += 8u;

        if (chunk_len > total_len - cursor) {
            return std::unexpected(make_error(ErrorCode::ParseError, "GLB chunk exceeds container bounds"));
        }

        if (chunk_type == kGlbChunkTypeJson && !found_json) {
            out.json = std::string_view(reinterpret_cast<const char*>(bytes.data() + cursor), chunk_len);
            found_json = true;
        } else if (chunk_type == kGlbChunkTypeBin && out.bin.empty()) {
            out.bin = bytes.subspan(cursor, chunk_len);
        }

        cursor += chunk_len;
    }

    if (!found_json || out.json.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "GLB missing JSON chunk"));
    }
    return out;
}

Result<GltfSceneDocument> parse_gltf_scene(std::string_view json_text,
                                           const std::filesystem::path& base_dir,
                                           std::span<const uint8_t> glb_bin_chunk) {
    GltfJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    const GltfJson& root = *root_res;
    if (!root.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF root must be a JSON object"));
    }

    // Validate glTF asset version if present
    if (const GltfJson* asset_j = root.find("asset"); asset_j && asset_j->is_object()) {
        if (const GltfJson* ver = asset_j->find("version"); ver && ver->is_string()) {
            if (!ver->sval.starts_with("2.")) {
                return std::unexpected(make_error(ErrorCode::Unsupported,
                                                  "Unsupported glTF version: " + ver->sval));
            }
        }
    }

    GltfSceneDocument doc{};
    doc.is_glb = !glb_bin_chunk.empty();

    // 1. Load Buffers
    std::vector<std::vector<uint8_t>> buffers;
    if (const GltfJson* bufs_j = root.find("buffers"); bufs_j && bufs_j->is_array()) {
        buffers.reserve(bufs_j->aval.size());
        for (size_t bi = 0; bi < bufs_j->aval.size(); ++bi) {
            const GltfJson& b = bufs_j->aval[bi];
            if (!b.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF buffer entry must be object"));
            }
            auto declared_len_res = require_nonneg_size(b, "byteLength", "buffer");
            if (!declared_len_res) return std::unexpected(declared_len_res.error());
            const size_t declared_len = *declared_len_res;
            const GltfJson* uri_j = b.find("uri");
            std::vector<uint8_t> buf_bytes;
            if (!uri_j || !uri_j->is_string() || uri_j->sval.empty()) {
                if (bi != 0 || glb_bin_chunk.empty()) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                                                      "glTF buffer missing URI and no GLB BIN chunk provided"));
                }
                if (declared_len > glb_bin_chunk.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                                                      "glTF buffer byteLength exceeds GLB BIN chunk size"));
                }
                buf_bytes.assign(glb_bin_chunk.begin(), glb_bin_chunk.end());
            } else if (uri_j->sval.starts_with("data:")) {
                auto dec = decode_data_uri(uri_j->sval);
                if (!dec) return std::unexpected(dec.error());
                buf_bytes = std::move(dec->second);
            } else {
                auto safe_p = resolve_safe_external_uri(base_dir, uri_j->sval);
                if (!safe_p) return std::unexpected(safe_p.error());
                doc.external_buffer_uris.push_back(uri_j->sval);
                auto fbytes = read_binary_file(*safe_p);
                if (!fbytes) return std::unexpected(fbytes.error());
                buf_bytes = std::move(*fbytes);
            }
            if (declared_len > buf_bytes.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "glTF buffer byteLength exceeds actual buffer size"));
            }
            buffers.push_back(std::move(buf_bytes));
        }
    }

    // 2. Parse BufferViews
    std::vector<BufferViewInfo> views;
    if (const GltfJson* bvs_j = root.find("bufferViews"); bvs_j && bvs_j->is_array()) {
        views.reserve(bvs_j->aval.size());
        for (const GltfJson& bv : bvs_j->aval) {
            if (!bv.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView must be object"));
            }
            auto buf_idx_res = require_nonneg_size(bv, "buffer", "bufferView");
            if (!buf_idx_res) return std::unexpected(buf_idx_res.error());
            auto off_res = optional_nonneg_size(bv, "byteOffset", 0u, "bufferView");
            if (!off_res) return std::unexpected(off_res.error());
            auto len_res = require_nonneg_size(bv, "byteLength", "bufferView");
            if (!len_res) return std::unexpected(len_res.error());
            auto stride_res = optional_nonneg_size(bv, "byteStride", 0u, "bufferView");
            if (!stride_res) return std::unexpected(stride_res.error());

            BufferViewInfo info{};
            info.buffer_index = *buf_idx_res;
            info.byte_offset = *off_res;
            info.byte_length = *len_res;
            info.byte_stride = *stride_res;
            if (info.buffer_index >= buffers.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView buffer index out of range"));
            }
            const size_t buf_sz = buffers[info.buffer_index].size();
            if (info.byte_offset > buf_sz || info.byte_length > buf_sz - info.byte_offset) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView out of buffer bounds"));
            }
            views.push_back(info);
        }
    }

    // 3. Parse Images (embedded bufferView, data: base64 URI, or external file)
    if (const GltfJson* imgs_j = root.find("images"); imgs_j && imgs_j->is_array()) {
        doc.images.reserve(imgs_j->aval.size());
        for (size_t ii = 0; ii < imgs_j->aval.size(); ++ii) {
            const GltfJson& img_j = imgs_j->aval[ii];
            if (!img_j.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF image must be object"));
            }
            GltfImage img{};
            if (const GltfJson* nm = img_j.find("name"); nm && nm->is_string()) {
                img.name = nm->sval;
            }
            if (const GltfJson* mt = img_j.find("mimeType"); mt && mt->is_string()) {
                img.mime_type = mt->sval;
            }
            if (const GltfJson* bv_j = img_j.find("bufferView")) {
                const auto bv_idx_opt = bv_j->try_size();
                if (!bv_idx_opt || *bv_idx_opt >= views.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF image bufferView out of range"));
                }
                const BufferViewInfo& bv = views[*bv_idx_opt];
                const std::vector<uint8_t>& buf = buffers[bv.buffer_index];
                img.encoded_bytes.assign(buf.begin() + static_cast<std::ptrdiff_t>(bv.byte_offset),
                                         buf.begin() + static_cast<std::ptrdiff_t>(bv.byte_offset + bv.byte_length));
                img.embedded = true;
            } else if (const GltfJson* uri_j = img_j.find("uri"); uri_j && uri_j->is_string() && !uri_j->sval.empty()) {
                img.source_uri = uri_j->sval;
                if (uri_j->sval.starts_with("data:")) {
                    auto dec = decode_data_uri(uri_j->sval);
                    if (!dec) return std::unexpected(dec.error());
                    if (img.mime_type.empty()) img.mime_type = std::move(dec->first);
                    img.encoded_bytes = std::move(dec->second);
                    img.embedded = true;
                } else {
                    auto safe_p = resolve_safe_external_uri(base_dir, uri_j->sval);
                    if (!safe_p) return std::unexpected(safe_p.error());
                    auto fbytes = read_binary_file(*safe_p);
                    if (!fbytes) return std::unexpected(fbytes.error());
                    img.encoded_bytes = std::move(*fbytes);
                    img.embedded = false;
                }
            }
            doc.images.push_back(std::move(img));
        }
    }

    // 4. Parse Textures (texture -> image index)
    std::vector<int32_t> tex_to_image;
    if (const GltfJson* texs_j = root.find("textures"); texs_j && texs_j->is_array()) {
        tex_to_image.reserve(texs_j->aval.size());
        for (const GltfJson& tj : texs_j->aval) {
            int32_t src_idx = -1;
            if (tj.is_object()) {
                if (const GltfJson* s = tj.find("source"); s && s->is_number()) {
                    const int32_t idx = s->as_i32(-1);
                    if (idx >= 0 && static_cast<size_t>(idx) < doc.images.size()) {
                        src_idx = idx;
                    }
                }
            }
            tex_to_image.push_back(src_idx);
        }
    }

    // 5. Parse Materials
    if (const GltfJson* mats_j = root.find("materials"); mats_j && mats_j->is_array()) {
        doc.materials.reserve(mats_j->aval.size());
        for (size_t mi = 0; mi < mats_j->aval.size(); ++mi) {
            const GltfJson& mj = mats_j->aval[mi];
            GltfMaterial mat{};
            if (!mj.is_object()) {
                doc.materials.push_back(std::move(mat));
                continue;
            }
            if (const GltfJson* nm = mj.find("name"); nm && nm->is_string()) {
                mat.name = nm->sval;
            }
            if (const GltfJson* pbr = mj.find("pbrMetallicRoughness"); pbr && pbr->is_object()) {
                if (const GltfJson* bcf = pbr->find("baseColorFactor"); bcf && bcf->is_array() && bcf->aval.size() >= 3) {
                    mat.base_color_factor.x = bcf->aval[0].as_float(1.0f);
                    mat.base_color_factor.y = bcf->aval[1].as_float(1.0f);
                    mat.base_color_factor.z = bcf->aval[2].as_float(1.0f);
                    mat.base_color_factor.w = (bcf->aval.size() >= 4) ? bcf->aval[3].as_float(1.0f) : 1.0f;
                }
                if (const GltfJson* mf = pbr->find("metallicFactor"); mf && mf->is_number()) {
                    mat.metallic_factor = std::clamp(mf->as_float(1.0f), 0.0f, 1.0f);
                }
                if (const GltfJson* rf = pbr->find("roughnessFactor"); rf && rf->is_number()) {
                    mat.roughness_factor = std::clamp(rf->as_float(1.0f), 0.0f, 1.0f);
                }
                mat.base_color_texture = parse_texture_ref(pbr->find("baseColorTexture"), tex_to_image);
                mat.metallic_roughness_texture = parse_texture_ref(pbr->find("metallicRoughnessTexture"), tex_to_image);
            }
            mat.normal_texture = parse_texture_ref(mj.find("normalTexture"), tex_to_image);
            mat.occlusion_texture = parse_texture_ref(mj.find("occlusionTexture"), tex_to_image);
            mat.emissive_texture = parse_texture_ref(mj.find("emissiveTexture"), tex_to_image);

            if (const GltfJson* ef = mj.find("emissiveFactor"); ef && ef->is_array() && ef->aval.size() >= 3) {
                mat.emissive_factor.x = std::max(0.0f, ef->aval[0].as_float(0.0f));
                mat.emissive_factor.y = std::max(0.0f, ef->aval[1].as_float(0.0f));
                mat.emissive_factor.z = std::max(0.0f, ef->aval[2].as_float(0.0f));
            }
            if (const GltfJson* exts = mj.find("extensions"); exts && exts->is_object()) {
                if (const GltfJson* es = exts->find("KHR_materials_emissive_strength"); es && es->is_object()) {
                    if (const GltfJson* sv = es->find("emissiveStrength"); sv && sv->is_number()) {
                        const float mult = std::max(0.0f, sv->as_float(1.0f));
                        mat.emissive_strength = mult;
                        mat.emissive_factor.x *= mult;
                        mat.emissive_factor.y *= mult;
                        mat.emissive_factor.z *= mult;
                    }
                }
                if (const GltfJson* cc = exts->find("KHR_materials_clearcoat"); cc && cc->is_object()) {
                    mat.has_clearcoat = true;
                    if (const GltfJson* cf = cc->find("clearcoatFactor"); cf && cf->is_number()) {
                        mat.clearcoat_factor = std::clamp(cf->as_float(0.0f), 0.0f, 1.0f);
                    }
                    if (const GltfJson* cr = cc->find("clearcoatRoughnessFactor"); cr && cr->is_number()) {
                        mat.clearcoat_roughness_factor = std::clamp(cr->as_float(0.0f), 0.0f, 1.0f);
                    }
                    mat.clearcoat_texture = parse_texture_ref(cc->find("clearcoatTexture"), tex_to_image);
                    mat.clearcoat_roughness_texture = parse_texture_ref(cc->find("clearcoatRoughnessTexture"), tex_to_image);
                    mat.clearcoat_normal_texture = parse_texture_ref(cc->find("clearcoatNormalTexture"), tex_to_image);
                }
                if (const GltfJson* sh = exts->find("KHR_materials_sheen"); sh && sh->is_object()) {
                    mat.has_sheen = true;
                    if (const GltfJson* sc = sh->find("sheenColorFactor"); sc && sc->is_array() && sc->aval.size() >= 3) {
                        mat.sheen_color_factor = {
                            std::clamp(sc->aval[0].as_float(0.0f), 0.0f, 1.0f),
                            std::clamp(sc->aval[1].as_float(0.0f), 0.0f, 1.0f),
                            std::clamp(sc->aval[2].as_float(0.0f), 0.0f, 1.0f)
                        };
                    }
                    if (const GltfJson* sr = sh->find("sheenRoughnessFactor"); sr && sr->is_number()) {
                        mat.sheen_roughness_factor = std::clamp(sr->as_float(0.0f), 0.0f, 1.0f);
                    }
                    mat.sheen_color_texture = parse_texture_ref(sh->find("sheenColorTexture"), tex_to_image);
                    mat.sheen_roughness_texture = parse_texture_ref(sh->find("sheenRoughnessTexture"), tex_to_image);
                }
            }
            if (const GltfJson* am = mj.find("alphaMode"); am && am->is_string()) {
                if (am->sval == "MASK") mat.alpha_mode = GltfAlphaMode::Mask;
                else if (am->sval == "BLEND") mat.alpha_mode = GltfAlphaMode::Blend;
                else mat.alpha_mode = GltfAlphaMode::Opaque;
            }
            if (const GltfJson* ac = mj.find("alphaCutoff"); ac && ac->is_number()) {
                mat.alpha_cutoff = std::clamp(ac->as_float(0.5f), 0.0f, 1.0f);
            }
            if (const GltfJson* ds = mj.find("doubleSided"); ds && ds->is_bool()) {
                mat.double_sided = ds->bval;
            }
            parse_stratum_extras(mj.find("extras"), mat.stratum_extras, mat.extras_json);

            doc.materials.push_back(std::move(mat));
        }
    }

    // 6. Parse Meshes & Primitives
    if (const GltfJson* meshes_j = root.find("meshes"); meshes_j && meshes_j->is_array()) {
        doc.meshes.reserve(meshes_j->aval.size());
        for (const GltfJson& mj : meshes_j->aval) {
            if (!mj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF mesh entry must be object"));
            }
            GltfMesh mesh{};
            if (const GltfJson* nm = mj.find("name"); nm && nm->is_string()) {
                mesh.name = nm->sval;
            }
            if (const GltfJson* wj = mj.find("weights"); wj && wj->is_array()) {
                mesh.morph_weights.reserve(wj->aval.size());
                for (const GltfJson& w : wj->aval) {
                    mesh.morph_weights.push_back(w.as_float(0.0f));
                }
            }
            if (const GltfJson* mex = mj.find("extras"); mex && mex->is_object()) {
                if (const GltfJson* tnames = mex->find("targetNames"); tnames && tnames->is_array()) {
                    mesh.morph_target_names.reserve(tnames->aval.size());
                    for (const GltfJson& tn : tnames->aval) {
                        mesh.morph_target_names.push_back(tn.is_string() ? tn.sval : std::string{});
                    }
                }
            }

            const GltfJson* prims_j = mj.find("primitives");
            if (prims_j && prims_j->is_array()) {
                mesh.primitives.reserve(prims_j->aval.size());
                for (const GltfJson& pj : prims_j->aval) {
                    if (!pj.is_object()) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF primitive must be object"));
                    }
                    const int32_t mode = pj.find("mode") ? pj.find("mode")->as_i32(4) : 4;
                    if (mode != 4) {
                        continue; // skip non-triangle primitives (points/lines) cleanly
                    }
                    const GltfJson* attrs = pj.find("attributes");
                    if (!attrs || !attrs->is_object()) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF primitive missing attributes"));
                    }
                    const GltfJson* pos_j = attrs->find("POSITION");
                    if (!pos_j || !pos_j->is_number()) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF primitive missing POSITION"));
                    }

                    auto pos_slice = resolve_accessor(root, pos_j->as_i32(-1), views, buffers);
                    if (!pos_slice) return std::unexpected(pos_slice.error());
                    if (pos_slice->component_count != 3u) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF POSITION must be VEC3"));
                    }

                    const size_t n_verts = pos_slice->count;
                    if (n_verts == 0) {
                        continue;
                    }

                    const size_t pos_csz = gltf_component_byte_size(pos_slice->component_type);
                    std::vector<Float3> positions(n_verts);
                    for (size_t v = 0; v < n_verts; ++v) {
                        const uint8_t* p = pos_slice->base + v * pos_slice->stride;
                        positions[v] = {
                            read_accessor_scalar_f32(p + 0 * pos_csz, pos_slice->component_type, pos_slice->normalized),
                            read_accessor_scalar_f32(p + 1 * pos_csz, pos_slice->component_type, pos_slice->normalized),
                            read_accessor_scalar_f32(p + 2 * pos_csz, pos_slice->component_type, pos_slice->normalized)
                        };
                    }

                    std::vector<Float3> normals(n_verts, {0.0f, 1.0f, 0.0f});
                    bool has_normals = false;
                    if (const GltfJson* norm_j = attrs->find("NORMAL"); norm_j && norm_j->is_number()) {
                        auto ns = resolve_accessor(root, norm_j->as_i32(-1), views, buffers);
                        if (!ns) return std::unexpected(ns.error());
                        if (ns->component_count == 3u && ns->count == n_verts) {
                            const size_t csz = gltf_component_byte_size(ns->component_type);
                            for (size_t v = 0; v < n_verts; ++v) {
                                const uint8_t* p = ns->base + v * ns->stride;
                                normals[v] = {
                                    read_accessor_scalar_f32(p + 0 * csz, ns->component_type, ns->normalized),
                                    read_accessor_scalar_f32(p + 1 * csz, ns->component_type, ns->normalized),
                                    read_accessor_scalar_f32(p + 2 * csz, ns->component_type, ns->normalized)
                                };
                            }
                            has_normals = true;
                        }
                    }

                    std::vector<Float3> tangents(n_verts, {1.0f, 0.0f, 0.0f});
                    bool has_tangents = false;
                    if (const GltfJson* tan_j = attrs->find("TANGENT"); tan_j && tan_j->is_number()) {
                        auto ts = resolve_accessor(root, tan_j->as_i32(-1), views, buffers);
                        if (!ts) return std::unexpected(ts.error());
                        if (ts->component_count >= 3u && ts->count == n_verts) {
                            const size_t csz = gltf_component_byte_size(ts->component_type);
                            for (size_t v = 0; v < n_verts; ++v) {
                                const uint8_t* p = ts->base + v * ts->stride;
                                tangents[v] = {
                                    read_accessor_scalar_f32(p + 0 * csz, ts->component_type, ts->normalized),
                                    read_accessor_scalar_f32(p + 1 * csz, ts->component_type, ts->normalized),
                                    read_accessor_scalar_f32(p + 2 * csz, ts->component_type, ts->normalized)
                                };
                            }
                            has_tangents = true;
                        }
                    }

                    std::vector<Float2> uvs(n_verts, {0.0f, 0.0f});
                    if (const GltfJson* uv_j = attrs->find("TEXCOORD_0"); uv_j && uv_j->is_number()) {
                        auto us = resolve_accessor(root, uv_j->as_i32(-1), views, buffers);
                        if (!us) return std::unexpected(us.error());
                        if (us->component_count == 2u && us->count == n_verts) {
                            const size_t csz = gltf_component_byte_size(us->component_type);
                            for (size_t v = 0; v < n_verts; ++v) {
                                const uint8_t* p = us->base + v * us->stride;
                                uvs[v] = {
                                    read_accessor_scalar_f32(p + 0 * csz, us->component_type, us->normalized),
                                    read_accessor_scalar_f32(p + 1 * csz, us->component_type, us->normalized)
                                };
                            }
                        }
                    }

                    std::vector<uint32_t> indices;
                    if (const GltfJson* idx_j = pj.find("indices"); idx_j && idx_j->is_number()) {
                        auto is = resolve_accessor(root, idx_j->as_i32(-1), views, buffers);
                        if (!is) return std::unexpected(is.error());
                        if (is->component_count != 1u) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "glTF indices must be SCALAR"));
                        }
                        indices.resize(is->count);
                        for (size_t k = 0; k < is->count; ++k) {
                            const uint8_t* p = is->base + k * is->stride;
                            uint32_t iv = 0;
                            if (is->component_type == 5121) {
                                iv = *p;
                            } else if (is->component_type == 5123) {
                                uint16_t u16 = 0;
                                std::memcpy(&u16, p, sizeof(u16));
                                iv = u16;
                            } else if (is->component_type == 5125) {
                                std::memcpy(&iv, p, sizeof(iv));
                            } else {
                                return std::unexpected(make_error(ErrorCode::ParseError,
                                                                  "Unsupported glTF index componentType"));
                            }
                            if (iv >= n_verts) {
                                return std::unexpected(make_error(ErrorCode::ParseError,
                                                                  "glTF triangle index out of vertex bounds"));
                            }
                            indices[k] = iv;
                        }
                    } else {
                        indices.resize(n_verts);
                        for (size_t k = 0; k < n_verts; ++k) {
                            indices[k] = static_cast<uint32_t>(k);
                        }
                    }

                    // Truncate incomplete trailing triangle if non-multiple of 3
                    indices.resize((indices.size() / 3u) * 3u);
                    if (indices.empty()) {
                        continue;
                    }

                    generate_missing_normals_and_tangents(
                        positions, normals, tangents, uvs, indices, has_normals, has_tangents);

                    GltfPrimitive prim{};
                    prim.mesh.vertices.reserve(n_verts);
                    for (size_t v = 0; v < n_verts; ++v) {
                        prim.mesh.vertices.push_back(pack_vertex(positions[v], normals[v], tangents[v], uvs[v]));
                    }
                    prim.mesh.indices = std::move(indices);
                    compute_mesh_bounds(prim.mesh);

                    if (const GltfJson* mat_j = pj.find("material"); mat_j && mat_j->is_number()) {
                        const int32_t mi = mat_j->as_i32(-1);
                        if (mi >= 0 && static_cast<size_t>(mi) < doc.materials.size()) {
                            prim.material_index = mi;
                        }
                    }
                    if (const GltfJson* targets_j = pj.find("targets"); targets_j && targets_j->is_array()) {
                        if (targets_j->aval.size() > 256u) {
                            return std::unexpected(make_error(ErrorCode::Unsupported,
                                                              "glTF morph target count exceeds 256"));
                        }
                        prim.morph_target_count = static_cast<uint32_t>(targets_j->aval.size());
                        prim.morph_targets.reserve(targets_j->aval.size());
                        for (size_t ti = 0; ti < targets_j->aval.size(); ++ti) {
                            const GltfJson& tj = targets_j->aval[ti];
                            if (!tj.is_object()) {
                                return std::unexpected(make_error(ErrorCode::ParseError,
                                                                  "glTF morph target must be an object"));
                            }
                            GltfMorphTarget mt{};
                            mt.name = (ti < mesh.morph_target_names.size() && !mesh.morph_target_names[ti].empty())
                                ? mesh.morph_target_names[ti]
                                : ("target_" + std::to_string(ti));
                            mt.position_deltas.assign(n_verts, {0.0f, 0.0f, 0.0f});
                            mt.normal_deltas.assign(n_verts, {0.0f, 0.0f, 0.0f});

                            if (const GltfJson* tp = tj.find("POSITION"); tp && tp->is_number()) {
                                auto tps = resolve_accessor(root, tp->as_i32(-1), views, buffers);
                                if (!tps) return std::unexpected(tps.error());
                                if (tps->component_count != 3u || tps->count != n_verts) {
                                    return std::unexpected(make_error(ErrorCode::ParseError,
                                                                      "Invalid glTF morph target POSITION accessor"));
                                }
                                const size_t csz = gltf_component_byte_size(tps->component_type);
                                for (size_t v = 0; v < n_verts; ++v) {
                                    const uint8_t* p = tps->base + v * tps->stride;
                                    mt.position_deltas[v] = {
                                        read_accessor_scalar_f32(p + 0 * csz, tps->component_type, tps->normalized),
                                        read_accessor_scalar_f32(p + 1 * csz, tps->component_type, tps->normalized),
                                        read_accessor_scalar_f32(p + 2 * csz, tps->component_type, tps->normalized)
                                    };
                                }
                            }
                            if (const GltfJson* tn = tj.find("NORMAL"); tn && tn->is_number()) {
                                auto tns = resolve_accessor(root, tn->as_i32(-1), views, buffers);
                                if (!tns) return std::unexpected(tns.error());
                                if (tns->component_count != 3u || tns->count != n_verts) {
                                    return std::unexpected(make_error(ErrorCode::ParseError,
                                                                      "Invalid glTF morph target NORMAL accessor"));
                                }
                                const size_t csz = gltf_component_byte_size(tns->component_type);
                                for (size_t v = 0; v < n_verts; ++v) {
                                    const uint8_t* p = tns->base + v * tns->stride;
                                    mt.normal_deltas[v] = {
                                        read_accessor_scalar_f32(p + 0 * csz, tns->component_type, tns->normalized),
                                        read_accessor_scalar_f32(p + 1 * csz, tns->component_type, tns->normalized),
                                        read_accessor_scalar_f32(p + 2 * csz, tns->component_type, tns->normalized)
                                    };
                                }
                            }
                            prim.morph_targets.push_back(std::move(mt));
                        }
                        doc.morph_target_count = std::max(doc.morph_target_count, prim.morph_target_count);
                    }
                    prim.has_skin_weights = (attrs->find("JOINTS_0") != nullptr && attrs->find("WEIGHTS_0") != nullptr);

                    mesh.primitives.push_back(std::move(prim));
                }
            }
            doc.meshes.push_back(std::move(mesh));
        }
    }

    // 7. Parse Cameras
    if (const GltfJson* cams_j = root.find("cameras"); cams_j && cams_j->is_array()) {
        doc.cameras.reserve(cams_j->aval.size());
        for (const GltfJson& cj : cams_j->aval) {
            GltfCamera cam{};
            if (cj.is_object()) {
                if (const GltfJson* nm = cj.find("name"); nm && nm->is_string()) {
                    cam.name = nm->sval;
                }
                if (const GltfJson* tp = cj.find("type"); tp && tp->is_string()) {
                    cam.is_perspective = (tp->sval == "perspective");
                }
                if (const GltfJson* persp = cj.find("perspective"); persp && persp->is_object()) {
                    if (const GltfJson* yfov = persp->find("yfov"); yfov && yfov->is_number()) {
                        cam.fov_y_deg = std::clamp(degrees(yfov->as_float(radians(60.0f))), 5.0f, 175.0f);
                    }
                    if (const GltfJson* zn = persp->find("znear"); zn && zn->is_number()) {
                        cam.near_z = std::max(zn->as_float(0.1f), 1e-4f);
                    }
                    if (const GltfJson* zf = persp->find("zfar"); zf && zf->is_number()) {
                        cam.far_z = std::max(zf->as_float(500.0f), cam.near_z + 0.1f);
                    }
                    if (const GltfJson* ar = persp->find("aspectRatio"); ar && ar->is_number()) {
                        cam.aspect_ratio = std::max(ar->as_float(0.0f), 0.0f);
                    }
                }
            }
            doc.cameras.push_back(std::move(cam));
        }
    }

    // 8. Parse KHR_lights_punctual Lights
    if (const GltfJson* exts = root.find("extensions"); exts && exts->is_object()) {
        if (const GltfJson* klp = exts->find("KHR_lights_punctual"); klp && klp->is_object()) {
            if (const GltfJson* lights_j = klp->find("lights"); lights_j && lights_j->is_array()) {
                doc.lights.reserve(lights_j->aval.size());
                for (const GltfJson& lj : lights_j->aval) {
                    GltfLight light{};
                    if (lj.is_object()) {
                        if (const GltfJson* nm = lj.find("name"); nm && nm->is_string()) {
                            light.name = nm->sval;
                        }
                        if (const GltfJson* tp = lj.find("type"); tp && tp->is_string()) {
                            if (tp->sval == "point") light.type = GltfLightType::Point;
                            else if (tp->sval == "spot") light.type = GltfLightType::Spot;
                            else light.type = GltfLightType::Directional;
                        }
                        if (const GltfJson* col = lj.find("color"); col && col->is_array() && col->aval.size() >= 3) {
                            light.color = {
                                std::max(0.0f, col->aval[0].as_float(1.0f)),
                                std::max(0.0f, col->aval[1].as_float(1.0f)),
                                std::max(0.0f, col->aval[2].as_float(1.0f))
                            };
                        }
                        if (const GltfJson* inten = lj.find("intensity"); inten && inten->is_number()) {
                            light.intensity = std::max(0.0f, inten->as_float(1.0f));
                        }
                        if (const GltfJson* rng = lj.find("range"); rng && rng->is_number()) {
                            light.range = std::max(0.0f, rng->as_float(0.0f));
                        }
                        if (const GltfJson* sp = lj.find("spot"); sp && sp->is_object()) {
                            if (const GltfJson* ic = sp->find("innerConeAngle"); ic && ic->is_number()) {
                                light.inner_cone_angle = std::clamp(ic->as_float(0.0f), 0.0f, kHalfPi);
                            }
                            if (const GltfJson* oc = sp->find("outerConeAngle"); oc && oc->is_number()) {
                                light.outer_cone_angle = std::clamp(oc->as_float(kPi * 0.25f), light.inner_cone_angle, kHalfPi);
                            }
                        }
                    }
                    doc.lights.push_back(std::move(light));
                }
            }
        }
    }

    // 9. Count Skins & Animations
    if (const GltfJson* skins_j = root.find("skins"); skins_j && skins_j->is_array()) {
        doc.skin_count = static_cast<uint32_t>(skins_j->aval.size());
    }
    if (const GltfJson* anims_j = root.find("animations"); anims_j && anims_j->is_array()) {
        doc.animation_count = static_cast<uint32_t>(anims_j->aval.size());
    }

    // 10. Parse Nodes & Scene Hierarchy
    if (const GltfJson* nodes_j = root.find("nodes"); nodes_j && nodes_j->is_array()) {
        doc.nodes.resize(nodes_j->aval.size());
        for (size_t ni = 0; ni < nodes_j->aval.size(); ++ni) {
            const GltfJson& nj = nodes_j->aval[ni];
            GltfNode& node = doc.nodes[ni];
            if (!nj.is_object()) continue;

            if (const GltfJson* nm = nj.find("name"); nm && nm->is_string()) {
                node.name = nm->sval;
            }
            if (const GltfJson* mat_j = nj.find("matrix"); mat_j && mat_j->is_array() && mat_j->aval.size() == 16) {
                float m[16]{};
                for (size_t k = 0; k < 16; ++k) {
                    m[k] = mat_j->aval[k].as_float((k % 5 == 0) ? 1.0f : 0.0f);
                }
                decompose_gltf_matrix(m, node.translation, node.rotation, node.scale);
            } else {
                if (const GltfJson* t = nj.find("translation"); t && t->is_array() && t->aval.size() >= 3) {
                    node.translation = {t->aval[0].as_float(0.0f), t->aval[1].as_float(0.0f), t->aval[2].as_float(0.0f)};
                }
                if (const GltfJson* r = nj.find("rotation"); r && r->is_array() && r->aval.size() >= 4) {
                    node.rotation = Quat(
                        r->aval[0].as_float(0.0f),
                        r->aval[1].as_float(0.0f),
                        r->aval[2].as_float(0.0f),
                        r->aval[3].as_float(1.0f)
                    ).normalized();
                }
                if (const GltfJson* s = nj.find("scale"); s && s->is_array() && s->aval.size() >= 3) {
                    node.scale = {
                        std::max(std::abs(s->aval[0].as_float(1.0f)), 1e-4f),
                        std::max(std::abs(s->aval[1].as_float(1.0f)), 1e-4f),
                        std::max(std::abs(s->aval[2].as_float(1.0f)), 1e-4f)
                    };
                }
            }
            if (const GltfJson* mi = nj.find("mesh"); mi && mi->is_number()) {
                const int32_t idx = mi->as_i32(-1);
                if (idx >= 0 && static_cast<size_t>(idx) < doc.meshes.size()) {
                    node.mesh_index = idx;
                }
            }
            if (const GltfJson* si = nj.find("skin"); si && si->is_number()) {
                const int32_t idx = si->as_i32(-1);
                if (idx >= 0 && static_cast<uint32_t>(idx) < doc.skin_count) {
                    node.skin_index = idx;
                }
            }
            if (const GltfJson* ci = nj.find("camera"); ci && ci->is_number()) {
                const int32_t idx = ci->as_i32(-1);
                if (idx >= 0 && static_cast<size_t>(idx) < doc.cameras.size()) {
                    node.camera_index = idx;
                }
            }
            if (const GltfJson* exts = nj.find("extensions"); exts && exts->is_object()) {
                if (const GltfJson* klp = exts->find("KHR_lights_punctual"); klp && klp->is_object()) {
                    if (const GltfJson* li = klp->find("light"); li && li->is_number()) {
                        const int32_t idx = li->as_i32(-1);
                        if (idx >= 0 && static_cast<size_t>(idx) < doc.lights.size()) {
                            node.light_index = idx;
                        }
                    }
                }
            }
            if (const GltfJson* wj = nj.find("weights"); wj && wj->is_array()) {
                node.morph_weights.reserve(wj->aval.size());
                for (const GltfJson& w : wj->aval) {
                    node.morph_weights.push_back(w.as_float(0.0f));
                }
            }
            parse_stratum_extras(nj.find("extras"), node.stratum_extras, node.extras_json);
            if (const GltfJson* ch = nj.find("children"); ch && ch->is_array()) {
                for (const GltfJson& cidx_j : ch->aval) {
                    const int32_t cidx = cidx_j.as_i32(-1);
                    if (cidx >= 0 && static_cast<size_t>(cidx) < doc.nodes.size() &&
                        static_cast<size_t>(cidx) != ni) {
                        node.children.push_back(cidx);
                    }
                }
            }
        }

        // Link parent indices (and guard against cycles)
        for (size_t ni = 0; ni < doc.nodes.size(); ++ni) {
            for (int32_t cidx : doc.nodes[ni].children) {
                if (doc.nodes[static_cast<size_t>(cidx)].parent_index < 0) {
                    doc.nodes[static_cast<size_t>(cidx)].parent_index = static_cast<int32_t>(ni);
                }
            }
        }
    }

    // 11. Select default scene root nodes
    if (const GltfJson* scenes_j = root.find("scenes"); scenes_j && scenes_j->is_array() && !scenes_j->aval.empty()) {
        int32_t scene_idx = root.find("scene") ? root.find("scene")->as_i32(0) : 0;
        if (scene_idx < 0 || static_cast<size_t>(scene_idx) >= scenes_j->aval.size()) {
            scene_idx = 0;
        }
        const GltfJson& sj = scenes_j->aval[static_cast<size_t>(scene_idx)];
        if (sj.is_object()) {
            if (const GltfJson* nm = sj.find("name"); nm && nm->is_string()) {
                doc.name = nm->sval;
            }
            parse_stratum_extras(sj.find("extras"), doc.stratum_extras, doc.extras_json);
            if (const GltfJson* rn = sj.find("nodes"); rn && rn->is_array()) {
                for (const GltfJson& nidx_j : rn->aval) {
                    const int32_t nidx = nidx_j.as_i32(-1);
                    if (nidx >= 0 && static_cast<size_t>(nidx) < doc.nodes.size()) {
                        doc.root_nodes.push_back(nidx);
                    }
                }
            }
        }
    }
    if (doc.root_nodes.empty() && !doc.nodes.empty()) {
        for (size_t ni = 0; ni < doc.nodes.size(); ++ni) {
            if (doc.nodes[ni].parent_index < 0) {
                doc.root_nodes.push_back(static_cast<int32_t>(ni));
            }
        }
    }

    return doc;
}

Result<GltfSceneDocument> load_gltf_scene(const std::filesystem::path& path) {
    auto bytes_res = read_binary_file(path);
    if (!bytes_res) {
        return std::unexpected(bytes_res.error());
    }
    const std::vector<uint8_t>& bytes = *bytes_res;
    const std::filesystem::path base_dir = path.parent_path();

    bool is_glb_file = (to_lower_ascii(path.extension().string()) == ".glb");
    if (!is_glb_file && bytes.size() >= 4u) {
        uint32_t magic = 0;
        std::memcpy(&magic, bytes.data(), 4);
        if (magic == kGlbMagic) {
            is_glb_file = true;
        }
    }

    Result<GltfSceneDocument> res = std::unexpected(make_error(ErrorCode::Internal, "Unreachable"));
    if (is_glb_file) {
        auto chunks = unpack_glb(bytes);
        if (!chunks) {
            return std::unexpected(chunks.error());
        }
        res = parse_gltf_scene(chunks->json, base_dir, chunks->bin);
        if (res) {
            res->is_glb = true;
        }
    } else {
        const std::string_view json_sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        res = parse_gltf_scene(json_sv, base_dir, {});
    }

    if (res && res->name.empty()) {
        res->name = path.stem().string();
    }
    return res;
}

Result<TextureData> decode_gltf_image(const GltfImage& image, bool srgb) {
    if (image.encoded_bytes.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF image has no encoded bytes"));
    }
    const std::span<const uint8_t> span(image.encoded_bytes.data(), image.encoded_bytes.size());
    const std::string mime = to_lower_ascii(image.mime_type);
    const std::string uri = to_lower_ascii(image.source_uri);

    // Check magic signatures first so embedded GLB images without mimeType still decode cleanly
    if (span.size() >= 8u &&
        span[0] == 0x89u && span[1] == 0x50u && span[2] == 0x4Eu && span[3] == 0x47u &&
        span[4] == 0x0Du && span[5] == 0x0Au && span[6] == 0x1Au && span[7] == 0x0Au) {
        return parse_png(span, srgb);
    }
    if (span.size() >= 2u && span[0] == 'P' && (span[1] == '6' || span[1] == '3')) {
        return parse_ppm(span, srgb);
    }
    if (mime == "image/png" || uri.ends_with(".png")) {
        return parse_png(span, srgb);
    }
    if (mime == "image/x-tga" || mime == "image/tga" || uri.ends_with(".tga")) {
        return parse_tga(span, srgb);
    }
    if (mime == "image/x-portable-pixmap" || uri.ends_with(".ppm")) {
        return parse_ppm(span, srgb);
    }
    // Fallback attempt: try TGA if not PNG/PPM
    if (auto tga = parse_tga(span, srgb)) {
        return tga;
    }
    return std::unexpected(make_error(ErrorCode::Unsupported,
                                      "Unsupported glTF image format (supported: PNG, TGA, PPM; mime='" +
                                      image.mime_type + "')"));
}

Result<TextureData> pack_orm_texture(const TextureData* occlusion_tex,
                                     float occlusion_strength,
                                     const TextureData* metallic_roughness_tex,
                                     float metallic_factor) {
    if (!occlusion_tex && !metallic_roughness_tex) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "pack_orm_texture requires at least one input texture"));
    }
    auto validate_tex = [](const TextureData* t, std::string_view label) -> Status {
        if (!t) return {};
        if (t->width == 0 || t->height == 0 || t->rgba8.size() < static_cast<size_t>(t->width) * t->height * 4u) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::string("Invalid RGBA8 source for ") + std::string(label)));
        }
        return {};
    };
    if (auto st = validate_tex(occlusion_tex, "occlusion"); !st) return std::unexpected(st.error());
    if (auto st = validate_tex(metallic_roughness_tex, "metallicRoughness"); !st) return std::unexpected(st.error());

    const uint32_t out_w = std::max(occlusion_tex ? occlusion_tex->width : 0u,
                                    metallic_roughness_tex ? metallic_roughness_tex->width : 0u);
    const uint32_t out_h = std::max(occlusion_tex ? occlusion_tex->height : 0u,
                                    metallic_roughness_tex ? metallic_roughness_tex->height : 0u);
    const float occ_str = std::clamp(occlusion_strength, 0.0f, 1.0f);
    const float metal = std::clamp(metallic_factor, 0.0f, 1.0f);

    TextureData orm{};
    orm.width = out_w;
    orm.height = out_h;
    orm.mip_levels = compute_mip_levels(out_w, out_h);
    orm.srgb = false; // ORM is always linear!
    orm.format = TextureFormat::RGBA8;
    orm.rgba8.resize(static_cast<size_t>(out_w) * out_h * 4u, 255u);

    const bool occ_exact = occlusion_tex && occlusion_tex->width == out_w && occlusion_tex->height == out_h;
    const bool mr_exact = metallic_roughness_tex &&
                          metallic_roughness_tex->width == out_w &&
                          metallic_roughness_tex->height == out_h;

    for (uint32_t y = 0; y < out_h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(out_h);
        for (uint32_t x = 0; x < out_w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(out_w);
            const size_t idx = (static_cast<size_t>(y) * out_w + x) * 4u;

            // R = Occlusion (glTF spec: 1.0 + strength * (occ.r - 1.0))
            uint8_t r_out = 255u;
            if (occlusion_tex) {
                const float raw_occ = occ_exact
                    ? (static_cast<float>(occlusion_tex->rgba8[idx + 0u]) / 255.0f)
                    : sample_bilinear_rgba8(*occlusion_tex, u, v)[0];
                const float eff_occ = std::clamp(1.0f + occ_str * (raw_occ - 1.0f), 0.0f, 1.0f);
                r_out = static_cast<uint8_t>(std::lround(eff_occ * 255.0f));
            }

            // G = Roughness (default 255 -> 1.0 because shader multiplies mat.roughness * orm.g)
            // B = Metallic (default 0 -> 0.0 because shader uses max(mat.metallic, orm.b))
            uint8_t g_out = 255u;
            uint8_t b_out = 0u;
            if (metallic_roughness_tex) {
                if (mr_exact) {
                    g_out = metallic_roughness_tex->rgba8[idx + 1u];
                    b_out = metallic_roughness_tex->rgba8[idx + 2u];
                } else {
                    const auto mr = sample_bilinear_rgba8(*metallic_roughness_tex, u, v);
                    g_out = static_cast<uint8_t>(std::lround(std::clamp(mr[1], 0.0f, 1.0f) * 255.0f));
                    b_out = static_cast<uint8_t>(std::lround(std::clamp(mr[2], 0.0f, 1.0f) * 255.0f));
                }
            }

            b_out = static_cast<uint8_t>(std::lround(static_cast<float>(b_out) * metal));

            orm.rgba8[idx + 0u] = r_out;
            orm.rgba8[idx + 1u] = g_out;
            orm.rgba8[idx + 2u] = b_out;
            orm.rgba8[idx + 3u] = 255u;
        }
    }

    return orm;
}

Float3 quat_to_euler_xyz_deg(Quat q) noexcept {
    q = q.normalized();
    const Mat4 r = q.to_mat4();
    // Quat::from_euler_xyz computes q_z * q_y * q_x -> R = Rz * Ry * Rx:
    //   R(0,0) = cy*cz, R(1,0) = cy*sz, R(2,0) = -sy, R(2,1) = sx*cy, R(2,2) = cx*cy
    const float sy = std::clamp(-r(2, 0), -1.0f, 1.0f);
    float rx = 0.0f;
    float ry = std::asin(sy);
    float rz = 0.0f;

    if (std::abs(sy) < 0.99999f) {
        rx = std::atan2(r(2, 1), r(2, 2));
        rz = std::atan2(r(1, 0), r(0, 0));
    } else {
        // Gimbal lock (cy ~= 0): set rz = 0 and solve rx from R(0,1) & R(1,1)
        rz = 0.0f;
        rx = (sy > 0.0f) ? std::atan2(r(0, 1), r(1, 1)) : std::atan2(-r(0, 1), r(1, 1));
    }

    auto clean_zero = [](float deg) noexcept -> float {
        return (std::abs(deg) < 1e-4f) ? 0.0f : deg;
    };
    return {
        clean_zero(degrees(rx)),
        clean_zero(degrees(ry)),
        clean_zero(degrees(rz))
    };
}

uint32_t encode_gltf_material_flags(GltfAlphaMode alpha_mode,
                                    float alpha_cutoff,
                                    bool double_sided) noexcept {
    uint32_t flags = 0u;
    if (alpha_mode == GltfAlphaMode::Mask) {
        flags |= kMaterialFlagAlphaMask;
        const uint32_t q = static_cast<uint32_t>(std::lround(std::clamp(alpha_cutoff, 0.0f, 1.0f) * 255.0f));
        flags |= (q & 0xFFu) << 8u;
    } else if (alpha_mode == GltfAlphaMode::Blend) {
        flags |= kMaterialFlagAlphaBlend;
    }
    if (double_sided) {
        flags |= kMaterialFlagDoubleSided;
    }
    return flags;
}

} // namespace stratum::assets
