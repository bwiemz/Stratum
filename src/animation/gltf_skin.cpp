#include "stratum/animation/gltf_skin.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <utility>

namespace stratum::animation {

namespace {

Float3 safe_normalize(Float3 v, Float3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (len_sq <= 1e-24f || !std::isfinite(len_sq)) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(len_sq);
    return Float3{v.x * inv, v.y * inv, v.z * inv};
}

Float3 build_orthonormal_tangent(Float3 n) noexcept {
    const Float3 up = (std::abs(n.y) < 0.99f) ? Float3{0.0f, 1.0f, 0.0f} : Float3{1.0f, 0.0f, 0.0f};
    const Vec3 t = cross(Vec3(up), Vec3(n));
    return safe_normalize(t.to_float3(), Float3{1.0f, 0.0f, 0.0f});
}

void compute_missing_normals_and_tangents(
    const std::vector<Float3>& positions,
    std::vector<Float3>& normals,
    bool has_normals,
    std::vector<Float3>& tangents,
    bool has_tangents,
    const std::vector<Float2>& uvs,
    const std::vector<uint32_t>& indices) {

    const size_t vcount = positions.size();
    if (!has_normals) {
        normals.assign(vcount, Float3{0.0f, 0.0f, 0.0f});
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const uint32_t i0 = indices[i];
            const uint32_t i1 = indices[i + 1];
            const uint32_t i2 = indices[i + 2];
            if (i0 >= vcount || i1 >= vcount || i2 >= vcount) {
                continue;
            }
            const Vec3 p0(positions[i0]);
            const Vec3 p1(positions[i1]);
            const Vec3 p2(positions[i2]);
            const Vec3 fn = cross(p1 - p0, p2 - p0);
            normals[i0].x += fn.x; normals[i0].y += fn.y; normals[i0].z += fn.z;
            normals[i1].x += fn.x; normals[i1].y += fn.y; normals[i1].z += fn.z;
            normals[i2].x += fn.x; normals[i2].y += fn.y; normals[i2].z += fn.z;
        }
        for (size_t i = 0; i < vcount; ++i) {
            normals[i] = safe_normalize(normals[i], Float3{0.0f, 1.0f, 0.0f});
        }
    } else {
        for (size_t i = 0; i < vcount; ++i) {
            normals[i] = safe_normalize(normals[i], Float3{0.0f, 1.0f, 0.0f});
        }
    }

    if (!has_tangents) {
        tangents.assign(vcount, Float3{0.0f, 0.0f, 0.0f});
        if (uvs.size() == vcount) {
            for (size_t i = 0; i + 2 < indices.size(); i += 3) {
                const uint32_t i0 = indices[i];
                const uint32_t i1 = indices[i + 1];
                const uint32_t i2 = indices[i + 2];
                if (i0 >= vcount || i1 >= vcount || i2 >= vcount) {
                    continue;
                }
                const Vec3 e1 = Vec3(positions[i1]) - Vec3(positions[i0]);
                const Vec3 e2 = Vec3(positions[i2]) - Vec3(positions[i0]);
                const float du1 = uvs[i1].x - uvs[i0].x;
                const float dv1 = uvs[i1].y - uvs[i0].y;
                const float du2 = uvs[i2].x - uvs[i0].x;
                const float dv2 = uvs[i2].y - uvs[i0].y;
                const float det = du1 * dv2 - du2 * dv1;
                if (std::abs(det) > 1e-12f) {
                    const float inv_det = 1.0f / det;
                    const Vec3 t = (e1 * dv2 - e2 * dv1) * inv_det;
                    tangents[i0].x += t.x; tangents[i0].y += t.y; tangents[i0].z += t.z;
                    tangents[i1].x += t.x; tangents[i1].y += t.y; tangents[i1].z += t.z;
                    tangents[i2].x += t.x; tangents[i2].y += t.y; tangents[i2].z += t.z;
                }
            }
        }
    }

    for (size_t i = 0; i < vcount; ++i) {
        const Vec3 n(normals[i]);
        Vec3 t(tangents[i]);
        t = t - n * dot(n, t);
        if (length_sq(t) <= 1e-12f) {
            tangents[i] = build_orthonormal_tangent(normals[i]);
        } else {
            tangents[i] = safe_normalize(t.to_float3(), build_orthonormal_tangent(normals[i]));
        }
    }
}

Result<std::vector<uint8_t>> read_binary_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open file: " + path.string()));
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 0) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to size file: " + path.string()));
    }
    const size_t size = static_cast<size_t>(end_pos);
    std::vector<uint8_t> data(size);
    ifs.seekg(0, std::ios::beg);
    if (size > 0 && !ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to read file: " + path.string()));
    }
    return data;
}

struct JsonValueEntry;

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<JsonValueEntry> obj;

    JsonValue() = default;
    ~JsonValue();
    JsonValue(const JsonValue&);
    JsonValue(JsonValue&&) noexcept;
    JsonValue& operator=(const JsonValue&);
    JsonValue& operator=(JsonValue&&) noexcept;

    const JsonValue* find(std::string_view key) const noexcept;
};

struct JsonValueEntry {
    std::string first;
    JsonValue second;
};

JsonValue::~JsonValue() = default;
JsonValue::JsonValue(const JsonValue&) = default;
JsonValue::JsonValue(JsonValue&&) noexcept = default;
JsonValue& JsonValue::operator=(const JsonValue&) = default;
JsonValue& JsonValue::operator=(JsonValue&&) noexcept = default;

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (type != Type::Object) return nullptr;
    for (const auto& [k, v] : obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

class JsonParser {
public:
    static constexpr uint32_t kMaxDepth = 512;

    explicit JsonParser(std::string_view src) : src_(src) {}

    Result<JsonValue> parse() {
        skip_ws();
        auto val = parse_value();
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
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    Result<JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of glTF JSON"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.str = std::move(*s);
            return v;
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4;
            JsonValue v;
            v.type = JsonValue::Type::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5;
            JsonValue v;
            v.type = JsonValue::Type::Bool;
            v.b = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4;
            return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid token in glTF JSON"));
    }

    Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in glTF JSON"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated escape in glTF JSON"));
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Bad \\u escape in glTF JSON"));
                        }
                        uint32_t cp = 0;
                        auto [ptr, ec] = std::from_chars(src_.data() + pos_, src_.data() + pos_ + 4, cp, 16);
                        if (ec != std::errc{} || ptr != src_.data() + pos_ + 4) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid hex in \\u escape"));
                        }
                        pos_ += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::ParseError, "Unknown escape in glTF JSON"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in glTF JSON"));
    }

    Result<JsonValue> parse_number() {
        const char* begin = src_.data() + pos_;
        const char* end = src_.data() + src_.size();
        double val = 0.0;
        auto [ptr, ec] = stratum::core::from_chars_fp(begin, end, val);
        if (ec != std::errc{} || ptr == begin || !std::isfinite(val)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in glTF JSON"));
        }
        pos_ = static_cast<size_t>(ptr - src_.data());
        JsonValue j;
        j.type = JsonValue::Type::Number;
        j.num = val;
        return j;
    }

    Result<JsonValue> parse_array() {
        if (depth_ >= kMaxDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF JSON nesting exceeds maximum depth"));
        }
        ++depth_;
        struct Guard { uint32_t& d; ~Guard() { --d; } } guard{depth_};

        ++pos_;
        JsonValue out;
        out.type = JsonValue::Type::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return out;
        }
        while (true) {
            auto elem = parse_value();
            if (!elem) return elem;
            out.arr.push_back(std::move(*elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated array in glTF JSON"));
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return out;
            }
            if (src_[pos_] != ',') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in glTF JSON"));
            }
            ++pos_;
        }
    }

    Result<JsonValue> parse_object() {
        if (depth_ >= kMaxDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF JSON nesting exceeds maximum depth"));
        }
        ++depth_;
        struct Guard { uint32_t& d; ~Guard() { --d; } } guard{depth_};

        ++pos_;
        JsonValue out;
        out.type = JsonValue::Type::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return out;
        }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in glTF JSON"));
            }
            ++pos_;
            auto val = parse_value();
            if (!val) return val;
            out.obj.emplace_back(std::move(*key), std::move(*val));
            skip_ws();
            if (pos_ >= src_.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated object in glTF JSON"));
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return out;
            }
            if (src_[pos_] != ',') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in glTF JSON"));
            }
            ++pos_;
        }
    }

    std::string_view src_;
    size_t pos_ = 0;
    uint32_t depth_ = 0;
};

Result<std::vector<uint8_t>> decode_base64(std::string_view b64) {
    static constexpr int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t accum = 0;
    int bits = 0;
    for (char ch : b64) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc == ' ' || uc == '\t' || uc == '\r' || uc == '\n') continue;
        const int8_t val = kTable[uc];
        if (val == -2) break;
        if (val < 0) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid base64 character in glTF URI"));
        }
        accum = (accum << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFFu));
        }
    }
    return out;
}

Result<size_t> parse_nonneg_size(double val, std::string_view field) {
    if (!std::isfinite(val) || val < 0.0 || std::trunc(val) != val ||
        val >= 18446744073709551616.0) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Invalid glTF non-negative integer field: " + std::string(field)));
    }
    const uint64_t u = static_cast<uint64_t>(val);
    if (u > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "glTF integer exceeds size_t range: " + std::string(field)));
    }
    return static_cast<size_t>(u);
}

Quat mat3_to_quat(const Vec3& c0, const Vec3& c1, const Vec3& c2) noexcept {
    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;
    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(std::max(1.0f + m00 - m11 - m22, 1e-12f)) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(std::max(1.0f + m11 - m00 - m22, 1e-12f)) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(std::max(1.0f + m22 - m00 - m11, 1e-12f)) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

void decompose_matrix_trs(const Mat4& m, Float3& pos, Quat& rot, Float3& scale) noexcept {
    pos = m.cols[3].xyz().to_float3();
    Vec3 c0 = m.cols[0].xyz();
    Vec3 c1 = m.cols[1].xyz();
    Vec3 c2 = m.cols[2].xyz();

    float sx = length(c0);
    float sy = length(c1);
    float sz = length(c2);

    const float det = dot(c0, cross(c1, c2));
    if (det < 0.0f) {
        sx = -sx;
    }

    scale = Float3{sx, sy, sz};
    if (std::abs(sx) > 1e-8f) c0 /= sx; else c0 = Vec3::unit_x();
    if (std::abs(sy) > 1e-8f) c1 /= sy; else c1 = Vec3::unit_y();
    if (std::abs(sz) > 1e-8f) c2 /= sz; else c2 = Vec3::unit_z();
    rot = mat3_to_quat(c0, c1, c2);
}

float read_normalized_component(const uint8_t* ptr, int component_type) noexcept {
    if (component_type == 5126) {
        float f = 0.0f;
        std::memcpy(&f, ptr, sizeof(f));
        return f;
    }
    if (component_type == 5121) { // UNSIGNED_BYTE
        return static_cast<float>(*ptr) / 255.0f;
    }
    if (component_type == 5123) { // UNSIGNED_SHORT
        uint16_t u16 = 0;
        std::memcpy(&u16, ptr, sizeof(u16));
        return static_cast<float>(u16) / 65535.0f;
    }
    if (component_type == 5120) { // BYTE
        const int8_t s8 = static_cast<int8_t>(*ptr);
        return std::max(static_cast<float>(s8) / 127.0f, -1.0f);
    }
    if (component_type == 5122) { // SHORT
        int16_t s16 = 0;
        std::memcpy(&s16, ptr, sizeof(s16));
        return std::max(static_cast<float>(s16) / 32767.0f, -1.0f);
    }
    return 0.0f;
}

size_t component_byte_size(int component_type) noexcept {
    switch (component_type) {
        case 5120: // BYTE
        case 5121: // UNSIGNED_BYTE
            return 1;
        case 5122: // SHORT
        case 5123: // UNSIGNED_SHORT
            return 2;
        case 5125: // UNSIGNED_INT
        case 5126: // FLOAT
            return 4;
        default:
            return 0;
    }
}

} // namespace

Result<SkinnedMeshAsset> parse_gltf_skinned(
    std::string_view json_text,
    const std::filesystem::path& base_dir,
    std::span<const uint8_t> glb_bin_chunk) {

    JsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    const JsonValue& root = *root_res;
    if (root.type != JsonValue::Type::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF root must be a JSON object"));
    }

    const JsonValue* buffers_json = root.find("buffers");
    const JsonValue* buffer_views_json = root.find("bufferViews");
    const JsonValue* accessors_json = root.find("accessors");
    const JsonValue* meshes_json = root.find("meshes");
    const JsonValue* skins_json = root.find("skins");
    const JsonValue* nodes_json = root.find("nodes");

    const bool has_skins = (skins_json && skins_json->type == JsonValue::Type::Array && !skins_json->arr.empty());
    bool has_morph_targets = false;
    if (meshes_json && meshes_json->type == JsonValue::Type::Array) {
        for (const JsonValue& mesh_obj : meshes_json->arr) {
            const JsonValue* prims = mesh_obj.find("primitives");
            if (!prims || prims->type != JsonValue::Type::Array) continue;
            for (const JsonValue& prim : prims->arr) {
                const JsonValue* tj = prim.find("targets");
                if (tj && tj->type == JsonValue::Type::Array && !tj->arr.empty()) {
                    has_morph_targets = true;
                    break;
                }
            }
            if (has_morph_targets) break;
        }
    }

    if (!buffers_json || buffers_json->type != JsonValue::Type::Array || buffers_json->arr.empty() ||
        !buffer_views_json || buffer_views_json->type != JsonValue::Type::Array ||
        !accessors_json || accessors_json->type != JsonValue::Type::Array ||
        !meshes_json || meshes_json->type != JsonValue::Type::Array || meshes_json->arr.empty() ||
        (!has_skins && !has_morph_targets) ||
        !nodes_json || nodes_json->type != JsonValue::Type::Array || nodes_json->arr.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "glTF missing required buffers/bufferViews/accessors/meshes/skins/nodes sections"));
    }

    std::vector<std::vector<uint8_t>> buffers;
    buffers.reserve(buffers_json->arr.size());
    for (size_t b_idx = 0; b_idx < buffers_json->arr.size(); ++b_idx) {
        const JsonValue& buf_obj = buffers_json->arr[b_idx];
        const JsonValue* uri_j = buf_obj.find("uri");
        if (!uri_j || uri_j->type != JsonValue::Type::String) {
            if (b_idx == 0 && !glb_bin_chunk.empty()) {
                buffers.emplace_back(glb_bin_chunk.begin(), glb_bin_chunk.end());
                continue;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF buffer missing URI and no GLB BIN chunk"));
        }
        const std::string& uri = uri_j->str;
        if (uri.starts_with("data:")) {
            const size_t comma = uri.find(',');
            if (comma == std::string::npos) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF data URI"));
            }
            auto decoded = decode_base64(std::string_view(uri).substr(comma + 1));
            if (!decoded) return std::unexpected(decoded.error());
            buffers.push_back(std::move(*decoded));
        } else {
            const std::filesystem::path bin_path = base_dir.empty()
                ? std::filesystem::path(uri)
                : (base_dir / uri);
            auto bin = read_binary_file(bin_path);
            if (!bin) return std::unexpected(bin.error());
            buffers.push_back(std::move(*bin));
        }
    }

    struct AccessorSlice {
        const uint8_t* base = nullptr;
        size_t stride = 0;
        size_t count = 0;
        int component_type = 0;
        std::string type_name;
    };

    auto get_accessor = [&](size_t acc_idx) -> Result<AccessorSlice> {
        if (acc_idx >= accessors_json->arr.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor index out of range"));
        }
        const JsonValue& acc = accessors_json->arr[acc_idx];
        const JsonValue* bv_j = acc.find("bufferView");
        const JsonValue* count_j = acc.find("count");
        const JsonValue* ctype_j = acc.find("componentType");
        const JsonValue* type_j = acc.find("type");
        if (!bv_j || !count_j || !ctype_j || !type_j ||
            bv_j->type != JsonValue::Type::Number || count_j->type != JsonValue::Type::Number ||
            ctype_j->type != JsonValue::Type::Number || type_j->type != JsonValue::Type::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF accessor"));
        }

        auto bv_idx_res = parse_nonneg_size(bv_j->num, "accessor.bufferView");
        if (!bv_idx_res) return std::unexpected(bv_idx_res.error());
        const size_t bv_idx = *bv_idx_res;
        if (bv_idx >= buffer_views_json->arr.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView index out of range"));
        }

        const JsonValue& bv = buffer_views_json->arr[bv_idx];
        size_t buf_idx = 0;
        if (const JsonValue* buf_j = bv.find("buffer")) {
            if (buf_j->type != JsonValue::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF bufferView.buffer"));
            }
            auto buf_idx_res = parse_nonneg_size(buf_j->num, "bufferView.buffer");
            if (!buf_idx_res) return std::unexpected(buf_idx_res.error());
            buf_idx = *buf_idx_res;
        }
        if (buf_idx >= buffers.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF buffer index out of range"));
        }
        const auto& buf = buffers[buf_idx];

        size_t bv_offset = 0;
        if (const JsonValue* bv_off_j = bv.find("byteOffset")) {
            if (bv_off_j->type != JsonValue::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF bufferView.byteOffset"));
            }
            auto r = parse_nonneg_size(bv_off_j->num, "bufferView.byteOffset");
            if (!r) return std::unexpected(r.error());
            bv_offset = *r;
        }

        size_t acc_offset = 0;
        if (const JsonValue* acc_off_j = acc.find("byteOffset")) {
            if (acc_off_j->type != JsonValue::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF accessor.byteOffset"));
            }
            auto r = parse_nonneg_size(acc_off_j->num, "accessor.byteOffset");
            if (!r) return std::unexpected(r.error());
            acc_offset = *r;
        }

        auto count_res = parse_nonneg_size(count_j->num, "accessor.count");
        if (!count_res) return std::unexpected(count_res.error());
        const size_t count = *count_res;

        auto ctype_res = parse_nonneg_size(ctype_j->num, "accessor.componentType");
        if (!ctype_res) return std::unexpected(ctype_res.error());
        const int ctype = static_cast<int>(*ctype_res);
        const std::string& tname = type_j->str;

        const size_t comp_size = component_byte_size(ctype);
        if (comp_size == 0) {
            return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported glTF componentType"));
        }

        size_t num_comps = 0;
        if (tname == "SCALAR") num_comps = 1;
        else if (tname == "VEC2") num_comps = 2;
        else if (tname == "VEC3") num_comps = 3;
        else if (tname == "VEC4") num_comps = 4;
        else if (tname == "MAT4") num_comps = 16;
        else return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported glTF accessor type"));

        const size_t elem_size = comp_size * num_comps;
        size_t bv_stride = elem_size;
        if (const JsonValue* stride_j = bv.find("byteStride")) {
            if (stride_j->type != JsonValue::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF bufferView.byteStride"));
            }
            auto r = parse_nonneg_size(stride_j->num, "bufferView.byteStride");
            if (!r) return std::unexpected(r.error());
            bv_stride = *r;
        }
        const size_t stride = std::max(bv_stride, elem_size);

        size_t start = 0;
        if (!core::checked_add(bv_offset, acc_offset, start)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor offset overflow"));
        }
        if (start > buf.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor start exceeds buffer bounds"));
        }
        if (count > 0) {
            size_t span = 0;
            if (!core::checked_mul(count - 1, stride, span)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor stride overflow"));
            }
            size_t tail = 0;
            if (!core::checked_add(span, elem_size, tail)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor tail overflow"));
            }
            size_t last_end = 0;
            if (!core::checked_add(start, tail, last_end)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor end overflow"));
            }
            if (last_end > buf.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor exceeds buffer bounds"));
            }
        }

        return AccessorSlice{
            .base = buf.data() + start,
            .stride = stride,
            .count = count,
            .component_type = ctype,
            .type_name = tname
        };
    };

    // 1. Parse nodes & parent relationships
    struct NodeInfo {
        std::string name;
        int32_t parent_node = -1;
        Float3 pos{0.0f, 0.0f, 0.0f};
        Quat rot{Quat::identity()};
        Float3 scale{1.0f, 1.0f, 1.0f};
    };

    const size_t node_count = nodes_json->arr.size();
    std::vector<NodeInfo> nodes(node_count);
    for (size_t ni = 0; ni < node_count; ++ni) {
        const JsonValue& nj = nodes_json->arr[ni];
        if (nj.type != JsonValue::Type::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF node must be JSON object"));
        }
        if (const JsonValue* name_j = nj.find("name"); name_j && name_j->type == JsonValue::Type::String) {
            nodes[ni].name = name_j->str;
        }
        if (const JsonValue* mat_j = nj.find("matrix"); mat_j && mat_j->type == JsonValue::Type::Array) {
            if (mat_j->arr.size() != 16) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF node.matrix must have 16 elements"));
            }
            float m_vals[16]{};
            for (size_t k = 0; k < 16; ++k) {
                if (mat_j->arr[k].type != JsonValue::Type::Number) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF node.matrix element must be number"));
                }
                m_vals[k] = static_cast<float>(mat_j->arr[k].num);
            }
            Mat4 m;
            std::memcpy(&m.cols[0].x, m_vals, sizeof(m_vals));
            decompose_matrix_trs(m, nodes[ni].pos, nodes[ni].rot, nodes[ni].scale);
        } else {
            if (const JsonValue* t_j = nj.find("translation"); t_j && t_j->type == JsonValue::Type::Array) {
                if (t_j->arr.size() != 3) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF node.translation must have 3 elements"));
                }
                for (size_t k = 0; k < 3; ++k) {
                    if (t_j->arr[k].type != JsonValue::Type::Number) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid node.translation"));
                    }
                }
                nodes[ni].pos = Float3{
                    static_cast<float>(t_j->arr[0].num),
                    static_cast<float>(t_j->arr[1].num),
                    static_cast<float>(t_j->arr[2].num)
                };
            }
            if (const JsonValue* r_j = nj.find("rotation"); r_j && r_j->type == JsonValue::Type::Array) {
                if (r_j->arr.size() != 4) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF node.rotation must have 4 elements"));
                }
                for (size_t k = 0; k < 4; ++k) {
                    if (r_j->arr[k].type != JsonValue::Type::Number) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid node.rotation"));
                    }
                }
                nodes[ni].rot = Quat(
                    static_cast<float>(r_j->arr[0].num),
                    static_cast<float>(r_j->arr[1].num),
                    static_cast<float>(r_j->arr[2].num),
                    static_cast<float>(r_j->arr[3].num)
                ).normalized();
            }
            if (const JsonValue* s_j = nj.find("scale"); s_j && s_j->type == JsonValue::Type::Array) {
                if (s_j->arr.size() != 3) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF node.scale must have 3 elements"));
                }
                for (size_t k = 0; k < 3; ++k) {
                    if (s_j->arr[k].type != JsonValue::Type::Number) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid node.scale"));
                    }
                }
                nodes[ni].scale = Float3{
                    static_cast<float>(s_j->arr[0].num),
                    static_cast<float>(s_j->arr[1].num),
                    static_cast<float>(s_j->arr[2].num)
                };
            }
        }
        if (const JsonValue* ch_j = nj.find("children"); ch_j && ch_j->type == JsonValue::Type::Array) {
            for (const JsonValue& c : ch_j->arr) {
                if (c.type != JsonValue::Type::Number) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF node.children entry"));
                }
                auto c_idx_res = parse_nonneg_size(c.num, "node.children[]");
                if (!c_idx_res) return std::unexpected(c_idx_res.error());
                const size_t c_idx = *c_idx_res;
                if (c_idx >= node_count || c_idx == ni) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF node child index out of range"));
                }
                if (nodes[c_idx].parent_node != -1) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF node cannot have multiple parents"));
                }
                nodes[c_idx].parent_node = static_cast<int32_t>(ni);
            }
        }
    }

    // Reject cycles in the glTF node hierarchy (3-color DFS along parent links)
    {
        std::vector<uint8_t> node_color(node_count, 0u);
        for (size_t ni = 0; ni < node_count; ++ni) {
            if (node_color[ni] != 0u) {
                continue;
            }
            int32_t cur = static_cast<int32_t>(ni);
            while (cur >= 0) {
                const size_t u = static_cast<size_t>(cur);
                if (node_color[u] == 2u) {
                    break;
                }
                if (node_color[u] == 1u) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Cycle detected in glTF node hierarchy"));
                }
                node_color[u] = 1u;
                cur = nodes[u].parent_node;
            }
            cur = static_cast<int32_t>(ni);
            while (cur >= 0) {
                const size_t u = static_cast<size_t>(cur);
                if (node_color[u] != 1u) {
                    break;
                }
                node_color[u] = 2u;
                cur = nodes[u].parent_node;
            }
        }
    }

    // 2. Parse primary skin (skins[0]), or synthesize a 1-joint identity root for morph-only meshes
    SkinnedMeshAsset asset{};
    size_t joint_count = 1u;
    std::vector<int32_t> node_to_joint(node_count, -1);

    if (has_skins) {
        const JsonValue& skin_obj = skins_json->arr[0];
        if (skin_obj.type != JsonValue::Type::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF skin must be JSON object"));
        }
        const JsonValue* skin_joints_j = skin_obj.find("joints");
        if (!skin_joints_j || skin_joints_j->type != JsonValue::Type::Array || skin_joints_j->arr.empty()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF skin missing joints array"));
        }
        if (skin_joints_j->arr.size() > kMaxSkeletonJoints) {
            return std::unexpected(make_error(ErrorCode::Unsupported, "glTF skin exceeds 256 joint limit"));
        }

        if (const JsonValue* sname_j = skin_obj.find("name"); sname_j && sname_j->type == JsonValue::Type::String) {
            asset.skeleton.name = sname_j->str;
        }

        joint_count = skin_joints_j->arr.size();
        std::vector<size_t> joint_nodes(joint_count, 0);
        asset.skeleton.joints.resize(joint_count);

        for (size_t ji = 0; ji < joint_count; ++ji) {
            if (skin_joints_j->arr[ji].type != JsonValue::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF skin.joints entry"));
            }
            auto n_idx_res = parse_nonneg_size(skin_joints_j->arr[ji].num, "skin.joints[]");
            if (!n_idx_res) return std::unexpected(n_idx_res.error());
            const size_t n_idx = *n_idx_res;
            if (n_idx >= node_count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF skin joint node index out of range"));
            }
            if (node_to_joint[n_idx] != -1) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Duplicate joint node in glTF skin.joints"));
            }
            joint_nodes[ji] = n_idx;
            node_to_joint[n_idx] = static_cast<int32_t>(ji);

            Joint& j = asset.skeleton.joints[ji];
            j.name = nodes[n_idx].name.empty() ? ("joint_" + std::to_string(ji)) : nodes[n_idx].name;
            j.rest_pos = nodes[n_idx].pos;
            j.rest_rot = nodes[n_idx].rot;
            j.rest_scale = nodes[n_idx].scale;
        }

        for (size_t ji = 0; ji < joint_count; ++ji) {
            int32_t p_node = nodes[joint_nodes[ji]].parent_node;
            size_t guard = 0;
            while (p_node >= 0 && static_cast<size_t>(p_node) < node_count && guard < node_count) {
                if (node_to_joint[static_cast<size_t>(p_node)] >= 0) {
                    asset.skeleton.joints[ji].parent_index = node_to_joint[static_cast<size_t>(p_node)];
                    break;
                }
                p_node = nodes[static_cast<size_t>(p_node)].parent_node;
                ++guard;
            }
        }

        if (!asset.skeleton.is_valid()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid or cyclic glTF skeleton hierarchy"));
        }

        if (const JsonValue* ibm_j = skin_obj.find("inverseBindMatrices"); ibm_j && ibm_j->type == JsonValue::Type::Number) {
            auto ibm_acc_res = parse_nonneg_size(ibm_j->num, "skin.inverseBindMatrices");
            if (!ibm_acc_res) return std::unexpected(ibm_acc_res.error());
            auto ibm_slice = get_accessor(*ibm_acc_res);
            if (!ibm_slice) return std::unexpected(ibm_slice.error());
            if (ibm_slice->component_type != 5126 || ibm_slice->type_name != "MAT4" || ibm_slice->count != joint_count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF inverseBindMatrices accessor"));
            }
            for (size_t ji = 0; ji < joint_count; ++ji) {
                float raw[16]{};
                std::memcpy(raw, ibm_slice->base + ji * ibm_slice->stride, sizeof(raw));
                std::memcpy(&asset.skeleton.joints[ji].inverse_bind_matrix.cols[0].x, raw, sizeof(raw));
            }
        }
    } else {
        asset.skeleton.name = "MorphRootSkeleton";
        asset.skeleton.joints.resize(1u);
        asset.skeleton.joints[0].name = "MorphRoot";
        asset.skeleton.joints[0].parent_index = -1;
        asset.skeleton.joints[0].rest_pos = {0.0f, 0.0f, 0.0f};
        asset.skeleton.joints[0].rest_rot = Quat::identity();
        asset.skeleton.joints[0].rest_scale = {1.0f, 1.0f, 1.0f};
        asset.skeleton.joints[0].inverse_bind_matrix = Mat4::identity();
    }

    // 3. Parse mesh geometry + JOINTS_0 / WEIGHTS_0
    std::vector<Float3> positions;
    std::vector<Float3> normals;
    std::vector<Float3> tangents;
    std::vector<Float2> uvs;
    std::vector<uint32_t> indices;
    struct SkinWeightData {
        uint16_t joints[4]{0, 0, 0, 0};
        float weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
    };
    struct PrimMorphRecord {
        uint32_t base_vertex = 0;
        uint32_t vcount = 0;
        uint32_t target_idx = 0;
        std::vector<Float3> pos_deltas;
        std::vector<Float3> normal_deltas;
    };
    std::vector<SkinWeightData> skin_weights;
    std::vector<PrimMorphRecord> prim_morph_records;
    uint32_t max_morph_targets = 0;
    std::vector<float> mesh_default_morph_weights;
    std::vector<std::string> mesh_morph_target_names;
    bool all_have_normals = true;
    bool all_have_tangents = true;

    for (const JsonValue& mesh_obj : meshes_json->arr) {
        if (mesh_default_morph_weights.empty()) {
            if (const JsonValue* mw_j = mesh_obj.find("weights"); mw_j && mw_j->type == JsonValue::Type::Array) {
                for (const JsonValue& wv : mw_j->arr) {
                    if (wv.type == JsonValue::Type::Number && std::isfinite(wv.num)) {
                        mesh_default_morph_weights.push_back(static_cast<float>(wv.num));
                    } else {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF mesh.weights entry"));
                    }
                }
            }
        }
        if (mesh_morph_target_names.empty()) {
            if (const JsonValue* ex_j = mesh_obj.find("extras"); ex_j && ex_j->type == JsonValue::Type::Object) {
                if (const JsonValue* tn_j = ex_j->find("targetNames"); tn_j && tn_j->type == JsonValue::Type::Array) {
                    for (const JsonValue& nv : tn_j->arr) {
                        mesh_morph_target_names.push_back(nv.type == JsonValue::Type::String ? nv.str : std::string{});
                    }
                }
            }
        }

        const JsonValue* prims = mesh_obj.find("primitives");
        if (!prims || prims->type != JsonValue::Type::Array) continue;

        for (const JsonValue& prim : prims->arr) {
            const JsonValue* attrs = prim.find("attributes");
            if (!attrs || attrs->type != JsonValue::Type::Object) continue;
            const JsonValue* pos_j = attrs->find("POSITION");
            if (!pos_j || pos_j->type != JsonValue::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF primitive missing POSITION"));
            }

            auto pos_idx = parse_nonneg_size(pos_j->num, "attributes.POSITION");
            if (!pos_idx) return std::unexpected(pos_idx.error());
            auto pos_slice = get_accessor(*pos_idx);
            if (!pos_slice) return std::unexpected(pos_slice.error());
            if (pos_slice->component_type != 5126 || pos_slice->type_name != "VEC3") {
                return std::unexpected(make_error(ErrorCode::Unsupported, "glTF POSITION must be VEC3 FLOAT"));
            }

            const uint32_t base_vertex = static_cast<uint32_t>(positions.size());
            const size_t vcount = pos_slice->count;
            for (size_t i = 0; i < vcount; ++i) {
                float p[3]{};
                std::memcpy(p, pos_slice->base + i * pos_slice->stride, sizeof(p));
                positions.push_back({p[0], p[1], p[2]});
            }

            if (const JsonValue* norm_j = attrs->find("NORMAL"); norm_j && norm_j->type == JsonValue::Type::Number) {
                auto norm_idx = parse_nonneg_size(norm_j->num, "attributes.NORMAL");
                if (!norm_idx) return std::unexpected(norm_idx.error());
                auto norm_slice = get_accessor(*norm_idx);
                if (!norm_slice) return std::unexpected(norm_slice.error());
                if (norm_slice->component_type != 5126 || norm_slice->type_name != "VEC3" || norm_slice->count != vcount) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF NORMAL accessor"));
                }
                for (size_t i = 0; i < vcount; ++i) {
                    float n[3]{};
                    std::memcpy(n, norm_slice->base + i * norm_slice->stride, sizeof(n));
                    normals.push_back({n[0], n[1], n[2]});
                }
            } else {
                all_have_normals = false;
                normals.resize(positions.size(), {0.0f, 1.0f, 0.0f});
            }

            if (const JsonValue* tang_j = attrs->find("TANGENT"); tang_j && tang_j->type == JsonValue::Type::Number) {
                auto tang_idx = parse_nonneg_size(tang_j->num, "attributes.TANGENT");
                if (!tang_idx) return std::unexpected(tang_idx.error());
                auto tang_slice = get_accessor(*tang_idx);
                if (!tang_slice) return std::unexpected(tang_slice.error());
                if (tang_slice->component_type != 5126 ||
                    (tang_slice->type_name != "VEC4" && tang_slice->type_name != "VEC3") ||
                    tang_slice->count != vcount) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF TANGENT accessor"));
                }
                for (size_t i = 0; i < vcount; ++i) {
                    float t[3]{};
                    std::memcpy(t, tang_slice->base + i * tang_slice->stride, sizeof(t));
                    tangents.push_back({t[0], t[1], t[2]});
                }
            } else {
                all_have_tangents = false;
                tangents.resize(positions.size(), {1.0f, 0.0f, 0.0f});
            }

            if (const JsonValue* uv_j = attrs->find("TEXCOORD_0"); uv_j && uv_j->type == JsonValue::Type::Number) {
                auto uv_idx = parse_nonneg_size(uv_j->num, "attributes.TEXCOORD_0");
                if (!uv_idx) return std::unexpected(uv_idx.error());
                auto uv_slice = get_accessor(*uv_idx);
                if (!uv_slice) return std::unexpected(uv_slice.error());
                if (uv_slice->component_type != 5126 || uv_slice->type_name != "VEC2" || uv_slice->count != vcount) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF TEXCOORD_0 accessor"));
                }
                for (size_t i = 0; i < vcount; ++i) {
                    float uv[2]{};
                    std::memcpy(uv, uv_slice->base + i * uv_slice->stride, sizeof(uv));
                    uvs.push_back({uv[0], uv[1]});
                }
            } else {
                uvs.resize(positions.size(), {0.0f, 0.0f});
            }

            // JOINTS_0 & WEIGHTS_0
            std::vector<SkinWeightData> prim_sw(vcount);
            const JsonValue* j0_j = attrs->find("JOINTS_0");
            const JsonValue* w0_j = attrs->find("WEIGHTS_0");
            if (j0_j && j0_j->type == JsonValue::Type::Number) {
                auto j0_idx = parse_nonneg_size(j0_j->num, "attributes.JOINTS_0");
                if (!j0_idx) return std::unexpected(j0_idx.error());
                auto j0_slice = get_accessor(*j0_idx);
                if (!j0_slice) return std::unexpected(j0_slice.error());
                if (j0_slice->type_name != "VEC4" || j0_slice->count != vcount ||
                    (j0_slice->component_type != 5121 && j0_slice->component_type != 5123)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF JOINTS_0 accessor"));
                }
                for (size_t i = 0; i < vcount; ++i) {
                    const uint8_t* ptr = j0_slice->base + i * j0_slice->stride;
                    for (int k = 0; k < 4; ++k) {
                        uint16_t jid = 0;
                        if (j0_slice->component_type == 5121) {
                            jid = ptr[k];
                        } else {
                            std::memcpy(&jid, ptr + k * 2, sizeof(jid));
                        }
                        prim_sw[i].joints[k] = jid;
                    }
                }
            }
            if (w0_j && w0_j->type == JsonValue::Type::Number) {
                auto w0_idx = parse_nonneg_size(w0_j->num, "attributes.WEIGHTS_0");
                if (!w0_idx) return std::unexpected(w0_idx.error());
                auto w0_slice = get_accessor(*w0_idx);
                if (!w0_slice) return std::unexpected(w0_slice.error());
                if (w0_slice->type_name != "VEC4" || w0_slice->count != vcount ||
                    (w0_slice->component_type != 5126 && w0_slice->component_type != 5121 && w0_slice->component_type != 5123)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF WEIGHTS_0 accessor"));
                }
                const size_t csz = component_byte_size(w0_slice->component_type);
                for (size_t i = 0; i < vcount; ++i) {
                    const uint8_t* ptr = w0_slice->base + i * w0_slice->stride;
                    float sum = 0.0f;
                    for (size_t k = 0; k < 4u; ++k) {
                        const float w = std::max(0.0f, read_normalized_component(ptr + k * csz, w0_slice->component_type));
                        prim_sw[i].weights[k] = w;
                        sum += w;
                    }
                    if (sum > 1e-6f) {
                        const float inv = 1.0f / sum;
                        for (int k = 0; k < 4; ++k) {
                            prim_sw[i].weights[k] *= inv;
                        }
                    } else {
                        prim_sw[i].weights[0] = 1.0f;
                        prim_sw[i].weights[1] = 0.0f;
                        prim_sw[i].weights[2] = 0.0f;
                        prim_sw[i].weights[3] = 0.0f;
                    }
                }
            }
            for (size_t i = 0; i < vcount; ++i) {
                for (int k = 0; k < 4; ++k) {
                    if (prim_sw[i].joints[k] >= joint_count) {
                        if (prim_sw[i].weights[k] > 1e-6f) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "glTF JOINTS_0 index out of skin bounds"));
                        }
                        prim_sw[i].joints[k] = 0;
                    }
                }
            }
            skin_weights.insert(skin_weights.end(), prim_sw.begin(), prim_sw.end());

            // Morph targets (glTF 2.0 primitives[*].targets: POSITION and optional NORMAL VEC3 FLOAT deltas)
            if (const JsonValue* targets_j = prim.find("targets"); targets_j && targets_j->type == JsonValue::Type::Array) {
                if (targets_j->arr.size() > 256u) {
                    return std::unexpected(make_error(ErrorCode::Unsupported, "glTF morph target count exceeds 256"));
                }
                max_morph_targets = std::max<uint32_t>(max_morph_targets, static_cast<uint32_t>(targets_j->arr.size()));
                for (size_t ti = 0; ti < targets_j->arr.size(); ++ti) {
                    const JsonValue& tobj = targets_j->arr[ti];
                    if (tobj.type != JsonValue::Type::Object) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF morph target must be object"));
                    }
                    PrimMorphRecord rec{};
                    rec.base_vertex = base_vertex;
                    rec.vcount = static_cast<uint32_t>(vcount);
                    rec.target_idx = static_cast<uint32_t>(ti);
                    rec.pos_deltas.assign(vcount, Float3{0.0f, 0.0f, 0.0f});
                    rec.normal_deltas.assign(vcount, Float3{0.0f, 0.0f, 0.0f});

                    if (const JsonValue* tp_j = tobj.find("POSITION"); tp_j && tp_j->type == JsonValue::Type::Number) {
                        auto tp_acc = parse_nonneg_size(tp_j->num, "target.POSITION");
                        if (!tp_acc) return std::unexpected(tp_acc.error());
                        auto tp_slice = get_accessor(*tp_acc);
                        if (!tp_slice) return std::unexpected(tp_slice.error());
                        if (tp_slice->component_type != 5126 || tp_slice->type_name != "VEC3" || tp_slice->count != vcount) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF morph target POSITION accessor"));
                        }
                        for (size_t i = 0; i < vcount; ++i) {
                            float d[3]{};
                            std::memcpy(d, tp_slice->base + i * tp_slice->stride, sizeof(d));
                            rec.pos_deltas[i] = {d[0], d[1], d[2]};
                        }
                    }
                    if (const JsonValue* tn_j = tobj.find("NORMAL"); tn_j && tn_j->type == JsonValue::Type::Number) {
                        auto tn_acc = parse_nonneg_size(tn_j->num, "target.NORMAL");
                        if (!tn_acc) return std::unexpected(tn_acc.error());
                        auto tn_slice = get_accessor(*tn_acc);
                        if (!tn_slice) return std::unexpected(tn_slice.error());
                        if (tn_slice->component_type != 5126 || tn_slice->type_name != "VEC3" || tn_slice->count != vcount) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF morph target NORMAL accessor"));
                        }
                        for (size_t i = 0; i < vcount; ++i) {
                            float d[3]{};
                            std::memcpy(d, tn_slice->base + i * tn_slice->stride, sizeof(d));
                            rec.normal_deltas[i] = {d[0], d[1], d[2]};
                        }
                    }
                    prim_morph_records.push_back(std::move(rec));
                }
            }

            if (const JsonValue* idx_j = prim.find("indices"); idx_j && idx_j->type == JsonValue::Type::Number) {
                auto idx_acc = parse_nonneg_size(idx_j->num, "primitive.indices");
                if (!idx_acc) return std::unexpected(idx_acc.error());
                auto idx_slice = get_accessor(*idx_acc);
                if (!idx_slice) return std::unexpected(idx_slice.error());
                if (idx_slice->type_name != "SCALAR") {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF indices must be SCALAR"));
                }
                for (size_t i = 0; i < idx_slice->count; ++i) {
                    const uint8_t* ptr = idx_slice->base + i * idx_slice->stride;
                    uint32_t idx_val = 0;
                    if (idx_slice->component_type == 5121) {
                        idx_val = *ptr;
                    } else if (idx_slice->component_type == 5123) {
                        uint16_t u16 = 0;
                        std::memcpy(&u16, ptr, sizeof(u16));
                        idx_val = u16;
                    } else if (idx_slice->component_type == 5125) {
                        std::memcpy(&idx_val, ptr, sizeof(idx_val));
                    } else {
                        return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported glTF index componentType"));
                    }
                    if (idx_val >= vcount) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF index out of vertex bounds"));
                    }
                    indices.push_back(base_vertex + idx_val);
                }
            } else {
                for (uint32_t i = 0; i < static_cast<uint32_t>(vcount); ++i) {
                    indices.push_back(base_vertex + i);
                }
            }
        }
    }

    if (positions.empty() || indices.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF skinned mesh contains no geometry"));
    }

    compute_missing_normals_and_tangents(
        positions, normals, all_have_normals,
        tangents, all_have_tangents, uvs, indices);

    asset.rest_mesh.vertices.reserve(positions.size());
    asset.skinned_vertices.reserve(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        const assets::PackedVertex pv = assets::pack_vertex(positions[i], normals[i], tangents[i], uvs[i]);
        asset.rest_mesh.vertices.push_back(pv);

        SkinnedVertex sv{};
        sv.base = pv;
        for (int k = 0; k < 4; ++k) {
            sv.joints[k] = skin_weights[i].joints[k];
            sv.weights[k] = skin_weights[i].weights[k];
        }
        asset.skinned_vertices.push_back(sv);
    }
    asset.rest_mesh.indices = std::move(indices);
    assets::compute_mesh_bounds(asset.rest_mesh);

    // Assemble target-major MorphTargetData if any primitive declared morph targets
    if (max_morph_targets > 0u) {
        size_t total_deltas = 0;
        if (!core::checked_mul(static_cast<size_t>(max_morph_targets), positions.size(), total_deltas)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF morph target delta count overflow"));
        }
        asset.morph_targets.target_count = max_morph_targets;
        asset.morph_targets.vertex_count = static_cast<uint32_t>(positions.size());
        asset.morph_targets.default_weights.assign(max_morph_targets, 0.0f);
        for (uint32_t ti = 0; ti < std::min<uint32_t>(max_morph_targets, static_cast<uint32_t>(mesh_default_morph_weights.size())); ++ti) {
            asset.morph_targets.default_weights[ti] = mesh_default_morph_weights[ti];
        }
        asset.morph_targets.target_names.resize(max_morph_targets);
        for (uint32_t ti = 0; ti < max_morph_targets; ++ti) {
            if (ti < mesh_morph_target_names.size() && !mesh_morph_target_names[ti].empty()) {
                asset.morph_targets.target_names[ti] = mesh_morph_target_names[ti];
            } else {
                asset.morph_targets.target_names[ti] = "target_" + std::to_string(ti);
            }
        }
        asset.morph_targets.deltas.assign(total_deltas, MorphVertexDelta{});
        for (const PrimMorphRecord& rec : prim_morph_records) {
            const size_t t_base = static_cast<size_t>(rec.target_idx) * positions.size() + rec.base_vertex;
            for (uint32_t i = 0; i < rec.vcount; ++i) {
                asset.morph_targets.deltas[t_base + i].pos_delta = rec.pos_deltas[i];
                asset.morph_targets.deltas[t_base + i].normal_delta = rec.normal_deltas[i];
            }
        }
    }

    // 4. Parse animations
    if (const JsonValue* anims_j = root.find("animations"); anims_j && anims_j->type == JsonValue::Type::Array) {
        for (size_t ai = 0; ai < anims_j->arr.size(); ++ai) {
            const JsonValue& anim_obj = anims_j->arr[ai];
            if (anim_obj.type != JsonValue::Type::Object) {
                return std::unexpected(make_error(ErrorCode::ParseError, "glTF animation must be JSON object"));
            }

            const JsonValue* samplers_j = anim_obj.find("samplers");
            const JsonValue* channels_j = anim_obj.find("channels");
            if (!samplers_j || samplers_j->type != JsonValue::Type::Array ||
                !channels_j || channels_j->type != JsonValue::Type::Array) {
                continue;
            }

            AnimationClip clip{};
            if (const JsonValue* aname_j = anim_obj.find("name"); aname_j && aname_j->type == JsonValue::Type::String) {
                clip.name = aname_j->str;
            } else {
                clip.name = "clip_" + std::to_string(ai);
            }

            std::unordered_map<uint32_t, size_t> joint_to_track_idx;
            auto get_or_create_track = [&](uint32_t joint_idx) -> JointTrack& {
                auto it = joint_to_track_idx.find(joint_idx);
                if (it != joint_to_track_idx.end()) {
                    return clip.tracks[it->second];
                }
                const size_t tidx = clip.tracks.size();
                clip.tracks.push_back(JointTrack{});
                clip.tracks.back().joint_index = joint_idx;
                joint_to_track_idx.emplace(joint_idx, tidx);
                return clip.tracks.back();
            };

            for (const JsonValue& ch : channels_j->arr) {
                if (ch.type != JsonValue::Type::Object) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF animation channel must be object"));
                }
                const JsonValue* samp_idx_j = ch.find("sampler");
                const JsonValue* target_j = ch.find("target");
                if (!samp_idx_j || samp_idx_j->type != JsonValue::Type::Number ||
                    !target_j || target_j->type != JsonValue::Type::Object) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF animation channel"));
                }

                auto samp_idx_res = parse_nonneg_size(samp_idx_j->num, "channel.sampler");
                if (!samp_idx_res) return std::unexpected(samp_idx_res.error());
                const size_t samp_idx = *samp_idx_res;
                if (samp_idx >= samplers_j->arr.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF channel sampler index out of range"));
                }

                const JsonValue* node_j = target_j->find("node");
                const JsonValue* path_j = target_j->find("path");
                if (!node_j || node_j->type != JsonValue::Type::Number) {
                    continue; // Targetless channel is ignored per glTF 2.0 spec
                }
                if (!path_j || path_j->type != JsonValue::Type::String) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF animation target.path"));
                }

                auto target_node_res = parse_nonneg_size(node_j->num, "target.node");
                if (!target_node_res) return std::unexpected(target_node_res.error());
                const size_t target_node = *target_node_res;
                if (target_node >= node_count) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF animation target.node out of range"));
                }
                const std::string& path_str = path_j->str;
                const bool is_morph_weights = (path_str == "weights");
                const int32_t joint_idx = node_to_joint[target_node];
                if (!is_morph_weights && joint_idx < 0) {
                    continue; // Animation targets a non-joint node
                }

                const JsonValue& samp = samplers_j->arr[samp_idx];
                const JsonValue* in_j = samp.find("input");
                const JsonValue* out_j = samp.find("output");
                if (!in_j || in_j->type != JsonValue::Type::Number ||
                    !out_j || out_j->type != JsonValue::Type::Number) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF animation sampler"));
                }

                TrackInterpolation interp = TrackInterpolation::Linear;
                if (const JsonValue* interp_j = samp.find("interpolation"); interp_j && interp_j->type == JsonValue::Type::String) {
                    if (interp_j->str == "LINEAR") interp = TrackInterpolation::Linear;
                    else if (interp_j->str == "STEP") interp = TrackInterpolation::Step;
                    else if (interp_j->str == "CUBICSPLINE") interp = TrackInterpolation::CubicSpline;
                    else return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported glTF sampler interpolation"));
                }

                auto in_acc = parse_nonneg_size(in_j->num, "sampler.input");
                auto out_acc = parse_nonneg_size(out_j->num, "sampler.output");
                if (!in_acc) return std::unexpected(in_acc.error());
                if (!out_acc) return std::unexpected(out_acc.error());

                auto in_slice = get_accessor(*in_acc);
                auto out_slice = get_accessor(*out_acc);
                if (!in_slice) return std::unexpected(in_slice.error());
                if (!out_slice) return std::unexpected(out_slice.error());

                if (in_slice->component_type != 5126 || in_slice->type_name != "SCALAR" || in_slice->count == 0) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF sampler.input accessor"));
                }

                const size_t key_count = in_slice->count;
                if (is_morph_weights) {
                    if (asset.morph_targets.target_count == 0u) {
                        continue; // Mesh has no morph targets; ignore weights channel safely
                    }
                    if (out_slice->type_name != "SCALAR" ||
                        (out_slice->component_type != 5126 && out_slice->component_type != 5120 &&
                         out_slice->component_type != 5121 && out_slice->component_type != 5122 &&
                         out_slice->component_type != 5123)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF morph weights output accessor"));
                    }
                    const uint32_t tcount = asset.morph_targets.target_count;
                    size_t per_key = tcount;
                    if (interp == TrackInterpolation::CubicSpline) {
                        if (!core::checked_mul(per_key, size_t(3), per_key)) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "glTF morph CUBICSPLINE count overflow"));
                        }
                    }
                    size_t expected_out_count = 0;
                    if (!core::checked_mul(key_count, per_key, expected_out_count)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF morph weights count overflow"));
                    }
                    if (out_slice->count != expected_out_count) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF morph weights output count mismatch"));
                    }

                    MorphWeightTrack mt{};
                    mt.interp = interp;
                    mt.target_count = tcount;
                    mt.keys.resize(key_count);
                    for (size_t k = 0; k < key_count; ++k) {
                        float t = 0.0f;
                        std::memcpy(&t, in_slice->base + k * in_slice->stride, sizeof(t));
                        mt.keys[k].time_sec = t;
                        if (interp == TrackInterpolation::CubicSpline) {
                            mt.keys[k].in_tangent.resize(tcount);
                            mt.keys[k].values.resize(tcount);
                            mt.keys[k].out_tangent.resize(tcount);
                            const size_t base = k * 3u * tcount;
                            for (uint32_t ti = 0; ti < tcount; ++ti) {
                                mt.keys[k].in_tangent[ti] = read_normalized_component(
                                    out_slice->base + (base + ti) * out_slice->stride, out_slice->component_type);
                                mt.keys[k].values[ti] = read_normalized_component(
                                    out_slice->base + (base + tcount + ti) * out_slice->stride, out_slice->component_type);
                                mt.keys[k].out_tangent[ti] = read_normalized_component(
                                    out_slice->base + (base + 2u * tcount + ti) * out_slice->stride, out_slice->component_type);
                            }
                        } else {
                            mt.keys[k].values.resize(tcount);
                            const size_t base = k * tcount;
                            for (uint32_t ti = 0; ti < tcount; ++ti) {
                                mt.keys[k].values[ti] = read_normalized_component(
                                    out_slice->base + (base + ti) * out_slice->stride, out_slice->component_type);
                            }
                        }
                    }
                    clip.morph_tracks.push_back(std::move(mt));
                    continue;
                }

                size_t expected_out_count = key_count;
                if (interp == TrackInterpolation::CubicSpline) {
                    if (!core::checked_mul(key_count, size_t(3), expected_out_count)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF CUBICSPLINE count overflow"));
                    }
                }
                if (out_slice->count != expected_out_count) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "glTF sampler.output count mismatch"));
                }

                JointTrack& track = get_or_create_track(static_cast<uint32_t>(joint_idx));

                if (path_str == "translation" || path_str == "scale") {
                    if (out_slice->component_type != 5126 || out_slice->type_name != "VEC3") {
                        return std::unexpected(make_error(ErrorCode::ParseError, "glTF translation/scale output must be VEC3 FLOAT"));
                    }
                    auto read_v3 = [&](size_t idx) noexcept -> Float3 {
                        float v[3]{};
                        std::memcpy(v, out_slice->base + idx * out_slice->stride, sizeof(v));
                        return Float3{v[0], v[1], v[2]};
                    };
                    std::vector<KeyframeVec3> keys(key_count);
                    for (size_t k = 0; k < key_count; ++k) {
                        float t = 0.0f;
                        std::memcpy(&t, in_slice->base + k * in_slice->stride, sizeof(t));
                        keys[k].time_sec = t;
                        if (interp == TrackInterpolation::CubicSpline) {
                            keys[k].in_tangent = read_v3(k * 3 + 0);
                            keys[k].value = read_v3(k * 3 + 1);
                            keys[k].out_tangent = read_v3(k * 3 + 2);
                        } else {
                            keys[k].value = read_v3(k);
                        }
                    }
                    if (path_str == "translation") {
                        track.pos_interp = interp;
                        track.positions = std::move(keys);
                    } else {
                        track.scale_interp = interp;
                        track.scales = std::move(keys);
                    }
                } else if (path_str == "rotation") {
                    if (out_slice->type_name != "VEC4" ||
                        (out_slice->component_type != 5126 && out_slice->component_type != 5120 &&
                         out_slice->component_type != 5121 && out_slice->component_type != 5122 &&
                         out_slice->component_type != 5123)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid glTF rotation output accessor"));
                    }
                    const size_t csz = component_byte_size(out_slice->component_type);
                    auto read_q = [&](size_t idx, bool norm) noexcept -> Quat {
                        const uint8_t* ptr = out_slice->base + idx * out_slice->stride;
                        Quat q(
                            read_normalized_component(ptr + 0 * csz, out_slice->component_type),
                            read_normalized_component(ptr + 1 * csz, out_slice->component_type),
                            read_normalized_component(ptr + 2 * csz, out_slice->component_type),
                            read_normalized_component(ptr + 3 * csz, out_slice->component_type)
                        );
                        return norm ? q.normalized() : q;
                    };
                    std::vector<KeyframeQuat> keys(key_count);
                    for (size_t k = 0; k < key_count; ++k) {
                        float t = 0.0f;
                        std::memcpy(&t, in_slice->base + k * in_slice->stride, sizeof(t));
                        keys[k].time_sec = t;
                        if (interp == TrackInterpolation::CubicSpline) {
                            keys[k].in_tangent = read_q(k * 3 + 0, false);
                            keys[k].value = read_q(k * 3 + 1, true);
                            keys[k].out_tangent = read_q(k * 3 + 2, false);
                        } else {
                            keys[k].value = read_q(k, true);
                        }
                    }
                    track.rot_interp = interp;
                    track.rotations = std::move(keys);
                }
            }

            clip.sort_and_finalize();
            asset.clips.push_back(std::move(clip));
        }
    }

    return asset;
}

Result<SkinnedMeshAsset> load_gltf_skinned(const std::filesystem::path& path) {
    auto bytes_res = read_binary_file(path);
    if (!bytes_res) {
        return std::unexpected(bytes_res.error());
    }
    const std::vector<uint8_t>& bytes = *bytes_res;
    const std::filesystem::path base_dir = path.parent_path();

    // Check for GLB binary glTF 2.0 header ("glTF" = 0x46546C67)
    if (bytes.size() >= 12) {
        uint32_t magic = 0;
        std::memcpy(&magic, bytes.data(), 4);
        if (magic == 0x46546C67u) {
            uint32_t version = 0;
            uint32_t total_len = 0;
            std::memcpy(&version, bytes.data() + 4, 4);
            std::memcpy(&total_len, bytes.data() + 8, 4);
            if (version != 2u || total_len > bytes.size() || total_len < 20u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid GLB header"));
            }

            size_t cursor = 12;
            std::string_view json_view;
            std::span<const uint8_t> bin_span;
            bool found_json = false;

            while (cursor + 8 <= total_len) {
                uint32_t chunk_len = 0;
                uint32_t chunk_type = 0;
                std::memcpy(&chunk_len, bytes.data() + cursor, 4);
                std::memcpy(&chunk_type, bytes.data() + cursor + 4, 4);
                cursor += 8;

                size_t chunk_end = 0;
                if (!core::checked_add(cursor, static_cast<size_t>(chunk_len), chunk_end) ||
                    chunk_end > total_len) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "GLB chunk exceeds file length"));
                }

                if (chunk_type == 0x4E4F534Au && !found_json) { // "JSON"
                    json_view = std::string_view(reinterpret_cast<const char*>(bytes.data() + cursor), chunk_len);
                    found_json = true;
                } else if (chunk_type == 0x004E4942u && bin_span.empty()) { // "BIN\0"
                    bin_span = std::span<const uint8_t>(bytes.data() + cursor, chunk_len);
                }
                cursor = chunk_end;
            }

            if (!found_json) {
                return std::unexpected(make_error(ErrorCode::ParseError, "GLB missing JSON chunk"));
            }
            return parse_gltf_skinned(json_view, base_dir, bin_span);
        }
    }

    const std::string_view json_text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return parse_gltf_skinned(json_text, base_dir);
}

void apply_morph_and_skin_cpu(std::span<const SkinnedVertex> rest_vertices,
                              const MorphTargetData* morph_targets,
                              std::span<const float> morph_weights,
                              std::span<const Mat4> skin_matrices,
                              std::span<assets::PackedVertex> out_vertices) noexcept {
    const size_t vcount = std::min(rest_vertices.size(), out_vertices.size());
    const bool has_morphs = (morph_targets != nullptr && !morph_targets->empty() &&
                             morph_targets->vertex_count == rest_vertices.size());
    const uint32_t active_targets = has_morphs
        ? static_cast<uint32_t>(std::min<size_t>(morph_targets->target_count, morph_weights.size()))
        : 0u;

    for (size_t i = 0; i < vcount; ++i) {
        const SkinnedVertex& sv = rest_vertices[i];
        Vec3 pos_local(sv.base.pos[0], sv.base.pos[1], sv.base.pos[2]);
        Vec3 rest_n(assets::decode_oct_snorm16x2(sv.base.normal_oct));
        Vec3 rest_t(assets::decode_oct_snorm16x2(sv.base.tangent_oct));

        if (active_targets > 0u) {
            Vec3 dpos = Vec3::zero();
            Vec3 dnrm = Vec3::zero();
            for (uint32_t t = 0; t < active_targets; ++t) {
                const float mw = morph_weights[t];
                if (std::abs(mw) > 1e-6f) {
                    const MorphVertexDelta& d = morph_targets->delta(t, static_cast<uint32_t>(i));
                    dpos += Vec3(d.pos_delta) * mw;
                    dnrm += Vec3(d.normal_delta) * mw;
                }
            }
            pos_local += dpos;
            rest_n += dnrm;
            const float nlen = length(rest_n);
            rest_n = (nlen > 1e-8f) ? (rest_n * (1.0f / nlen)) : Vec3(0.0f, 1.0f, 0.0f);
        }

        // Weighted skinning matrix (falls back to identity if skin_matrices is empty)
        Mat4 skin = Mat4::zero();
        if (!skin_matrices.empty()) {
            for (int k = 0; k < 4; ++k) {
                const uint32_t j = (sv.joints[k] < skin_matrices.size()) ? sv.joints[k] : 0u;
                const float w = sv.weights[k];
                for (int c = 0; c < 4; ++c) {
                    skin.cols[c] += skin_matrices[j].cols[c] * w;
                }
            }
        } else {
            skin = Mat4::identity();
        }

        const Vec4 skinned_p4 = skin * Vec4(pos_local.x, pos_local.y, pos_local.z, 1.0f);
        const Vec3 skinned_pos(skinned_p4.x, skinned_p4.y, skinned_p4.z);

        // Upper-left 3x3 normal matrix = transpose(inverse(mat3(skin))) matching shaders/skinning.comp
        const Vec3 c0(skin.cols[0].x, skin.cols[0].y, skin.cols[0].z);
        const Vec3 c1(skin.cols[1].x, skin.cols[1].y, skin.cols[1].z);
        const Vec3 c2(skin.cols[2].x, skin.cols[2].y, skin.cols[2].z);
        const float det = dot(c0, cross(c1, c2));
        Vec3 skinned_n{};
        if (std::abs(det) > 1e-12f) {
            const float inv_det = 1.0f / det;
            const Vec3 inv_r0 = cross(c1, c2) * inv_det;
            const Vec3 inv_r1 = cross(c2, c0) * inv_det;
            const Vec3 inv_r2 = cross(c0, c1) * inv_det;
            // transpose(inverse(M)) * n == (inv_r0, inv_r1, inv_r2) as columns * n
            skinned_n = inv_r0 * rest_n.x + inv_r1 * rest_n.y + inv_r2 * rest_n.z;
        } else {
            skinned_n = c0 * rest_n.x + c1 * rest_n.y + c2 * rest_n.z;
        }
        const float sn_len = length(skinned_n);
        skinned_n = (sn_len > 1e-8f) ? (skinned_n * (1.0f / sn_len)) : Vec3(0.0f, 1.0f, 0.0f);

        Vec3 skinned_t = c0 * rest_t.x + c1 * rest_t.y + c2 * rest_t.z;
        skinned_t = skinned_t - skinned_n * dot(skinned_n, skinned_t);
        const float st_len = length(skinned_t);
        if (st_len <= 1e-8f) {
            const Vec3 up = (std::abs(skinned_n.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
            skinned_t = normalize(cross(up, skinned_n));
        } else {
            skinned_t *= (1.0f / st_len);
        }

        assets::PackedVertex pv{};
        pv.pos[0] = skinned_pos.x;
        pv.pos[1] = skinned_pos.y;
        pv.pos[2] = skinned_pos.z;
        pv.normal_oct = assets::encode_oct_snorm16x2(skinned_n.to_float3());
        pv.tangent_oct = assets::encode_oct_snorm16x2(skinned_t.to_float3());
        pv.uv[0] = sv.base.uv[0];
        pv.uv[1] = sv.base.uv[1];
        out_vertices[i] = pv;
    }
}

} // namespace stratum::animation
