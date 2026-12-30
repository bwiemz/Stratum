#include "stratum/assets/mesh.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"
#include "stratum/assets/gltf_scene.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stratum::assets {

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
        for (size_t i = 0; i < vcount; ++i) {
            const Vec3 n(normals[i]);
            Vec3 t(tangents[i]);
            // Gram-Schmidt orthogonalize
            t = t - n * dot(n, t);
            if (length_sq(t) <= 1e-12f) {
                tangents[i] = build_orthonormal_tangent(normals[i]);
            } else {
                tangents[i] = safe_normalize(t.to_float3(), build_orthonormal_tangent(normals[i]));
            }
        }
    } else {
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

Result<std::string> read_text_file(const std::filesystem::path& path) {
    auto bytes = read_binary_file(path);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size());
}

// --- Lightweight self-contained JSON parser for glTF 2.0 (keeps stratum_assets independent of stratum_scene) ---

struct GltfJsonEntry;

struct GltfJson {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<GltfJson> arr;
    std::vector<GltfJsonEntry> obj;

    GltfJson() = default;
    ~GltfJson();
    GltfJson(const GltfJson&);
    GltfJson(GltfJson&&) noexcept;
    GltfJson& operator=(const GltfJson&);
    GltfJson& operator=(GltfJson&&) noexcept;

    const GltfJson* find(std::string_view key) const noexcept;
};

struct GltfJsonEntry {
    std::string first;
    GltfJson second;
};

GltfJson::~GltfJson() = default;
GltfJson::GltfJson(const GltfJson&) = default;
GltfJson::GltfJson(GltfJson&&) noexcept = default;
GltfJson& GltfJson::operator=(const GltfJson&) = default;
GltfJson& GltfJson::operator=(GltfJson&&) noexcept = default;

const GltfJson* GltfJson::find(std::string_view key) const noexcept {
    if (type != Type::Object) return nullptr;
    for (const auto& [k, v] : obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

class GltfJsonParser {
public:
    static constexpr uint32_t kMaxJsonDepth = 512;

    explicit GltfJsonParser(std::string_view src) : src_(src) {}

    Result<GltfJson> parse() {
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

    Result<GltfJson> parse_value() {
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
            GltfJson v;
            v.type = GltfJson::Type::String;
            v.str = std::move(*s);
            return v;
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4;
            GltfJson v;
            v.type = GltfJson::Type::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5;
            GltfJson v;
            v.type = GltfJson::Type::Bool;
            v.b = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4;
            return GltfJson{};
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

    Result<GltfJson> parse_number() {
        const char* begin = src_.data() + pos_;
        const char* end = src_.data() + src_.size();
        double val = 0.0;
        auto [ptr, ec] = stratum::core::from_chars_fp(begin, end, val);
        if (ec != std::errc{} || ptr == begin) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in glTF JSON"));
        }
        pos_ = static_cast<size_t>(ptr - src_.data());
        GltfJson j;
        j.type = GltfJson::Type::Number;
        j.num = val;
        return j;
    }

    Result<GltfJson> parse_array() {
        if (depth_ >= kMaxJsonDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF JSON nesting exceeds maximum depth"));
        }
        ++depth_;
        struct DepthGuard {
            uint32_t& d;
            ~DepthGuard() { --d; }
        } guard{depth_};

        ++pos_; // '['
        GltfJson out;
        out.type = GltfJson::Type::Array;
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

    Result<GltfJson> parse_object() {
        if (depth_ >= kMaxJsonDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF JSON nesting exceeds maximum depth"));
        }
        ++depth_;
        struct DepthGuard {
            uint32_t& d;
            ~DepthGuard() { --d; }
        } guard{depth_};

        ++pos_; // '{'
        GltfJson out;
        out.type = GltfJson::Type::Object;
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
        if (val == -2) break; // '=' padding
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

} // namespace

uint16_t float_to_f16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
        if (nan_mant == 0) {
            nan_mant = 1;
        }
        return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign); // Underflow -> +/-0
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    uint32_t half_exp = static_cast<uint32_t>(new_exp) << 10;
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            half_exp += 0x400u;
            if (half_exp >= 0x7C00u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | half_exp | half_mant);
}

float f16_to_float(uint16_t half) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(half) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(half) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(half) & 0x3FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t new_exp = exp + (127 - 15);
        out = sign | (new_exp << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

uint32_t encode_oct_snorm16x2(Float3 v) noexcept {
    const Float3 n = safe_normalize(v, Float3{0.0f, 1.0f, 0.0f});
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float ox = n.x / l1;
    float oy = n.y / l1;
    if (n.z < 0.0f) {
        const float px = ox;
        const float py = oy;
        ox = (1.0f - std::abs(py)) * (px >= 0.0f ? 1.0f : -1.0f);
        oy = (1.0f - std::abs(px)) * (py >= 0.0f ? 1.0f : -1.0f);
    }
    const auto to_snorm16 = [](float f) noexcept -> uint16_t {
        const float clamped = std::clamp(f, -1.0f, 1.0f);
        const int32_t s = static_cast<int32_t>(std::lround(clamped * 32767.0f));
        return static_cast<uint16_t>(static_cast<int16_t>(std::clamp(s, -32767, 32767)));
    };
    const uint32_t lo = to_snorm16(ox);
    const uint32_t hi = to_snorm16(oy);
    return lo | (hi << 16);
}

Float3 decode_oct_snorm16x2(uint32_t packed) noexcept {
    const int16_t sx = static_cast<int16_t>(packed & 0xFFFFu);
    const int16_t sy = static_cast<int16_t>((packed >> 16) & 0xFFFFu);
    const float ox = std::clamp(static_cast<float>(sx) / 32767.0f, -1.0f, 1.0f);
    const float oy = std::clamp(static_cast<float>(sy) / 32767.0f, -1.0f, 1.0f);

    float vx = ox;
    float vy = oy;
    const float vz = 1.0f - std::abs(ox) - std::abs(oy);
    if (vz < 0.0f) {
        vx = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        vy = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    }
    return safe_normalize(Float3{vx, vy, vz}, Float3{0.0f, 1.0f, 0.0f});
}

PackedVertex pack_vertex(Float3 pos, Float3 normal, Float3 tangent, Float2 uv) noexcept {
    PackedVertex pv{};
    pv.pos[0] = pos.x;
    pv.pos[1] = pos.y;
    pv.pos[2] = pos.z;
    pv.normal_oct = encode_oct_snorm16x2(normal);
    pv.tangent_oct = encode_oct_snorm16x2(tangent);
    pv.uv[0] = float_to_f16(uv.x);
    pv.uv[1] = float_to_f16(uv.y);
    return pv;
}

void compute_mesh_bounds(MeshData& mesh) noexcept {
    if (mesh.vertices.empty()) {
        mesh.aabb_min = {0.0f, 0.0f, 0.0f};
        mesh.aabb_max = {0.0f, 0.0f, 0.0f};
        mesh.bounding_sphere = {0.0f, 0.0f, 0.0f, 0.0f};
        return;
    }

    Vec3 bmin(std::numeric_limits<float>::max());
    Vec3 bmax(std::numeric_limits<float>::lowest());
    for (const PackedVertex& v : mesh.vertices) {
        const Vec3 p(v.pos[0], v.pos[1], v.pos[2]);
        bmin = min(bmin, p);
        bmax = max(bmax, p);
    }
    mesh.aabb_min = bmin.to_float3();
    mesh.aabb_max = bmax.to_float3();

    const Vec3 center = (bmin + bmax) * 0.5f;
    float max_r_sq = 0.0f;
    for (const PackedVertex& v : mesh.vertices) {
        const Vec3 p(v.pos[0], v.pos[1], v.pos[2]);
        max_r_sq = std::max(max_r_sq, length_sq(p - center));
    }
    mesh.bounding_sphere = Float4{center.x, center.y, center.z, std::sqrt(max_r_sq)};
}

MeshData make_cube_mesh() {
    MeshData mesh;
    mesh.vertices.reserve(24);
    mesh.indices.reserve(36);

    struct FaceSpec {
        Float3 n;
        Float3 t;
        Float3 b;
    };
    constexpr FaceSpec kFaces[6] = {
        {{ 0,  0,  1}, { 1,  0,  0}, { 0,  1,  0}}, // +Z
        {{ 0,  0, -1}, {-1,  0,  0}, { 0,  1,  0}}, // -Z
        {{ 1,  0,  0}, { 0,  0, -1}, { 0,  1,  0}}, // +X
        {{-1,  0,  0}, { 0,  0,  1}, { 0,  1,  0}}, // -X
        {{ 0,  1,  0}, { 1,  0,  0}, { 0,  0, -1}}, // +Y
        {{ 0, -1,  0}, { 1,  0,  0}, { 0,  0,  1}}, // -Y
    };

    for (const FaceSpec& f : kFaces) {
        const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
        const Vec3 n(f.n);
        const Vec3 t(f.t);
        const Vec3 b(f.b);
        const Vec3 c = n * 0.5f;

        const Vec3 p0 = c - t * 0.5f - b * 0.5f;
        const Vec3 p1 = c + t * 0.5f - b * 0.5f;
        const Vec3 p2 = c + t * 0.5f + b * 0.5f;
        const Vec3 p3 = c - t * 0.5f + b * 0.5f;

        mesh.vertices.push_back(pack_vertex(p0.to_float3(), f.n, f.t, {0.0f, 0.0f}));
        mesh.vertices.push_back(pack_vertex(p1.to_float3(), f.n, f.t, {1.0f, 0.0f}));
        mesh.vertices.push_back(pack_vertex(p2.to_float3(), f.n, f.t, {1.0f, 1.0f}));
        mesh.vertices.push_back(pack_vertex(p3.to_float3(), f.n, f.t, {0.0f, 1.0f}));

        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 1);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 3);
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_sphere_mesh(uint32_t stacks, uint32_t slices) {
    stacks = std::max<uint32_t>(stacks, 4);
    slices = std::max<uint32_t>(slices, 8);
    constexpr float kRadius = 0.5f;

    MeshData mesh;
    mesh.vertices.reserve(static_cast<size_t>(stacks + 1) * (slices + 1));
    mesh.indices.reserve(static_cast<size_t>(stacks) * slices * 6);

    for (uint32_t i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi; // 0 (top +Y) -> pi (bottom -Y)
        const float sin_phi = std::sin(phi);
        const float cos_phi = std::cos(phi);

        for (uint32_t j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * kTwoPi;
            const float sin_theta = std::sin(theta);
            const float cos_theta = std::cos(theta);

            const Float3 normal{
                sin_phi * cos_theta,
                cos_phi,
                sin_phi * sin_theta
            };
            const Float3 pos{
                normal.x * kRadius,
                normal.y * kRadius,
                normal.z * kRadius
            };
            const Float3 tangent = safe_normalize(Float3{-sin_theta, 0.0f, cos_theta}, Float3{1.0f, 0.0f, 0.0f});
            mesh.vertices.push_back(pack_vertex(pos, normal, tangent, {u, 1.0f - v}));
        }
    }

    const uint32_t ring = slices + 1;
    for (uint32_t i = 0; i < stacks; ++i) {
        for (uint32_t j = 0; j < slices; ++j) {
            const uint32_t a = i * ring + j;
            const uint32_t b = (i + 1) * ring + j;
            const uint32_t c = (i + 1) * ring + (j + 1);
            const uint32_t d = i * ring + (j + 1);
            mesh.indices.push_back(a);
            mesh.indices.push_back(c);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a);
            mesh.indices.push_back(d);
            mesh.indices.push_back(c);
        }
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_plane_mesh(float size, uint32_t subdivisions) {
    subdivisions = std::max<uint32_t>(subdivisions, 1);
    const float half = size * 0.5f;

    MeshData mesh;
    mesh.vertices.reserve(static_cast<size_t>(subdivisions + 1) * (subdivisions + 1));
    mesh.indices.reserve(static_cast<size_t>(subdivisions) * subdivisions * 6);

    const Float3 n{0.0f, 1.0f, 0.0f};
    const Float3 t{1.0f, 0.0f, 0.0f};
    for (uint32_t z = 0; z <= subdivisions; ++z) {
        const float v = static_cast<float>(z) / static_cast<float>(subdivisions);
        const float pz = -half + v * size;
        for (uint32_t x = 0; x <= subdivisions; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(subdivisions);
            const float px = -half + u * size;
            mesh.vertices.push_back(pack_vertex({px, 0.0f, pz}, n, t, {u, v}));
        }
    }

    const uint32_t stride = subdivisions + 1;
    for (uint32_t z = 0; z < subdivisions; ++z) {
        for (uint32_t x = 0; x < subdivisions; ++x) {
            const uint32_t a = z * stride + x;
            const uint32_t b = (z + 1) * stride + x;
            const uint32_t c = (z + 1) * stride + (x + 1);
            const uint32_t d = z * stride + (x + 1);
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(c);
            mesh.indices.push_back(a);
            mesh.indices.push_back(c);
            mesh.indices.push_back(d);
        }
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_capsule_mesh(float radius, float half_height, uint32_t slices, uint32_t hemi_rings) {
    slices = std::max<uint32_t>(slices, 8);
    hemi_rings = std::max<uint32_t>(hemi_rings, 3);

    MeshData mesh;
    const uint32_t total_rings = hemi_rings * 2 + 2;
    mesh.vertices.reserve(static_cast<size_t>(total_rings) * (slices + 1));

    struct RingDef {
        float y;
        float r;
        float ny;
        float nr;
        float v;
    };
    std::vector<RingDef> rings;
    rings.reserve(total_rings);

    // Top hemisphere: phi from 0 to pi/2
    for (uint32_t i = 0; i <= hemi_rings; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(hemi_rings);
        const float phi = t * kHalfPi;
        const float sin_p = std::sin(phi);
        const float cos_p = std::cos(phi);
        rings.push_back(RingDef{
            .y = half_height + radius * cos_p,
            .r = radius * sin_p,
            .ny = cos_p,
            .nr = sin_p,
            .v = 1.0f - 0.35f * t
        });
    }
    // Bottom hemisphere: phi from pi/2 to pi
    for (uint32_t i = 0; i <= hemi_rings; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(hemi_rings);
        const float phi = kHalfPi + t * kHalfPi;
        const float sin_p = std::sin(phi);
        const float cos_p = std::cos(phi);
        rings.push_back(RingDef{
            .y = -half_height + radius * cos_p,
            .r = radius * sin_p,
            .ny = cos_p,
            .nr = sin_p,
            .v = 0.35f * (1.0f - t)
        });
    }

    for (const RingDef& ring_def : rings) {
        for (uint32_t j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * kTwoPi;
            const float ct = std::cos(theta);
            const float st = std::sin(theta);

            const Float3 pos{ring_def.r * ct, ring_def.y, ring_def.r * st};
            const Float3 n = safe_normalize({ring_def.nr * ct, ring_def.ny, ring_def.nr * st});
            const Float3 tang = safe_normalize({-st, 0.0f, ct}, {1.0f, 0.0f, 0.0f});
            mesh.vertices.push_back(pack_vertex(pos, n, tang, {u, ring_def.v}));
        }
    }

    const uint32_t row_stride = slices + 1;
    for (size_t i = 0; i + 1 < rings.size(); ++i) {
        for (uint32_t j = 0; j < slices; ++j) {
            const uint32_t a = static_cast<uint32_t>(i) * row_stride + j;
            const uint32_t b = static_cast<uint32_t>(i + 1) * row_stride + j;
            const uint32_t c = static_cast<uint32_t>(i + 1) * row_stride + (j + 1);
            const uint32_t d = static_cast<uint32_t>(i) * row_stride + (j + 1);
            mesh.indices.push_back(a);
            mesh.indices.push_back(c);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a);
            mesh.indices.push_back(d);
            mesh.indices.push_back(c);
        }
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_cylinder_mesh(float radius, float height, uint32_t slices) {
    slices = std::max<uint32_t>(slices, 8);
    const float half_h = height * 0.5f;

    MeshData mesh;
    // Side wall
    const uint32_t side_base = 0;
    for (uint32_t r = 0; r < 2; ++r) {
        const float y = (r == 0) ? half_h : -half_h;
        const float v = (r == 0) ? 1.0f : 0.0f;
        for (uint32_t j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * kTwoPi;
            const float ct = std::cos(theta);
            const float st = std::sin(theta);
            const Float3 pos{radius * ct, y, radius * st};
            const Float3 n{ct, 0.0f, st};
            const Float3 tang{-st, 0.0f, ct};
            mesh.vertices.push_back(pack_vertex(pos, n, tang, {u, v}));
        }
    }
    const uint32_t row = slices + 1;
    for (uint32_t j = 0; j < slices; ++j) {
        const uint32_t a = side_base + j;
        const uint32_t b = side_base + row + j;
        const uint32_t c = side_base + row + j + 1;
        const uint32_t d = side_base + j + 1;
        mesh.indices.push_back(a);
        mesh.indices.push_back(c);
        mesh.indices.push_back(b);
        mesh.indices.push_back(a);
        mesh.indices.push_back(d);
        mesh.indices.push_back(c);
    }

    // Top cap (+Y)
    const uint32_t top_center = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(pack_vertex({0.0f, half_h, 0.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.5f, 0.5f}));
    for (uint32_t j = 0; j <= slices; ++j) {
        const float theta = (static_cast<float>(j) / static_cast<float>(slices)) * kTwoPi;
        const float ct = std::cos(theta);
        const float st = std::sin(theta);
        mesh.vertices.push_back(pack_vertex(
            {radius * ct, half_h, radius * st},
            {0.0f, 1.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
            {0.5f + 0.5f * ct, 0.5f + 0.5f * st}));
    }
    for (uint32_t j = 0; j < slices; ++j) {
        mesh.indices.push_back(top_center);
        mesh.indices.push_back(top_center + 1 + j + 1);
        mesh.indices.push_back(top_center + 1 + j);
    }

    // Bottom cap (-Y)
    const uint32_t bot_center = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(pack_vertex({0.0f, -half_h, 0.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.5f, 0.5f}));
    for (uint32_t j = 0; j <= slices; ++j) {
        const float theta = (static_cast<float>(j) / static_cast<float>(slices)) * kTwoPi;
        const float ct = std::cos(theta);
        const float st = std::sin(theta);
        mesh.vertices.push_back(pack_vertex(
            {radius * ct, -half_h, radius * st},
            {0.0f, -1.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
            {0.5f + 0.5f * ct, 0.5f - 0.5f * st}));
    }
    for (uint32_t j = 0; j < slices; ++j) {
        mesh.indices.push_back(bot_center);
        mesh.indices.push_back(bot_center + 1 + j);
        mesh.indices.push_back(bot_center + 1 + j + 1);
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_torus_mesh(float major_radius, float minor_radius,
                         uint32_t major_segments, uint32_t minor_segments) {
    major_segments = std::max<uint32_t>(major_segments, 8);
    minor_segments = std::max<uint32_t>(minor_segments, 6);

    MeshData mesh;
    mesh.vertices.reserve(static_cast<size_t>(major_segments + 1) * (minor_segments + 1));
    mesh.indices.reserve(static_cast<size_t>(major_segments) * minor_segments * 6);

    for (uint32_t i = 0; i <= major_segments; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(major_segments);
        const float theta = u * kTwoPi;
        const float ct = std::cos(theta);
        const float st = std::sin(theta);

        const Float3 tangent = safe_normalize({-st, 0.0f, ct}, {1.0f, 0.0f, 0.0f});
        for (uint32_t j = 0; j <= minor_segments; ++j) {
            const float v = static_cast<float>(j) / static_cast<float>(minor_segments);
            const float phi = v * kTwoPi;
            const float cp = std::cos(phi);
            const float sp = std::sin(phi);

            const float ring_r = major_radius + minor_radius * cp;
            const Float3 pos{ring_r * ct, minor_radius * sp, ring_r * st};
            const Float3 normal = safe_normalize({cp * ct, sp, cp * st});
            mesh.vertices.push_back(pack_vertex(pos, normal, tangent, {u, v}));
        }
    }

    const uint32_t ring = minor_segments + 1;
    for (uint32_t i = 0; i < major_segments; ++i) {
        for (uint32_t j = 0; j < minor_segments; ++j) {
            const uint32_t a = i * ring + j;
            const uint32_t b = (i + 1) * ring + j;
            const uint32_t c = (i + 1) * ring + (j + 1);
            const uint32_t d = i * ring + (j + 1);
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(c);
            mesh.indices.push_back(a);
            mesh.indices.push_back(c);
            mesh.indices.push_back(d);
        }
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_grass_tuft_mesh(float width, float height) {
    width = (std::isfinite(width) && width > 0.05f) ? width : 0.75f;
    height = (std::isfinite(height) && height > 0.05f) ? height : 0.95f;

    MeshData mesh;
    // 5 curved tapered grass blades arranged radially with roots strictly at y == 0.0f
    // and 100% outward-CCW triangle winding matching vertex normals.
    constexpr uint32_t kBlades = 5u;
    constexpr uint32_t kSegs = 3u;
    mesh.vertices.reserve(static_cast<size_t>(kBlades) * (kSegs * 2u + 1u));
    mesh.indices.reserve(static_cast<size_t>(kBlades) * ((kSegs - 1u) * 6u + 3u));

    for (uint32_t b = 0u; b < kBlades; ++b) {
        const float angle = (static_cast<float>(b) / static_cast<float>(kBlades)) * kTwoPi +
                            static_cast<float>(b % 2u) * 0.22f;
        const float ca = std::cos(angle);
        const float sa = std::sin(angle);
        const Float3 lean_dir{ca, 0.0f, sa};
        const Float3 side_dir{-sa, 0.0f, ca};
        const float blade_h = height * (0.82f + 0.18f * static_cast<float>((b * 3u) % kBlades) /
                                                  static_cast<float>(kBlades - 1u));
        const float base_half_w = width * (0.14f + 0.02f * static_cast<float>(b % 2u));
        const float offset_r = width * 0.14f;
        const float arch = width * (0.18f + 0.04f * static_cast<float>(b % 3u));

        const uint32_t base_v = static_cast<uint32_t>(mesh.vertices.size());
        for (uint32_t s = 0u; s < kSegs; ++s) {
            const float t = static_cast<float>(s) / static_cast<float>(kSegs);
            const float y = blade_h * t;
            const float r_out = offset_r + arch * (t * (1.25f - 0.35f * t));
            const float hw = base_half_w * (1.0f - 0.65f * t);
            const Float3 center{lean_dir.x * r_out, y, lean_dir.z * r_out};
            // Outward+upward normal consistent with CCW outer face (cross(up_tangent, side_dir) points +lean)
            const Float3 nrm = safe_normalize({lean_dir.x * 0.72f, 0.69f, lean_dir.z * 0.72f}, {0.0f, 1.0f, 0.0f});
            const Float3 tan = side_dir;

            const Float3 p_l{center.x - side_dir.x * hw, center.y, center.z - side_dir.z * hw};
            const Float3 p_r{center.x + side_dir.x * hw, center.y, center.z + side_dir.z * hw};
            mesh.vertices.push_back(pack_vertex(p_l, nrm, tan, {0.0f, t}));
            mesh.vertices.push_back(pack_vertex(p_r, nrm, tan, {1.0f, t}));
        }
        // Tapered tip vertex at t = 1.0
        const float tip_r = offset_r + arch * 0.90f;
        const Float3 tip_pos{lean_dir.x * tip_r, blade_h, lean_dir.z * tip_r};
        const Float3 tip_nrm = safe_normalize({lean_dir.x * 0.68f, 0.73f, lean_dir.z * 0.68f}, {0.0f, 1.0f, 0.0f});
        mesh.vertices.push_back(pack_vertex(tip_pos, tip_nrm, side_dir, {0.5f, 1.0f}));

        // Outward CCW winding: (i0, i3, i1), (i0, i2, i3), and (top_l, tip_v, top_r)
        for (uint32_t s = 0u; s + 1u < kSegs; ++s) {
            const uint32_t i0 = base_v + s * 2u;
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = i0 + 2u;
            const uint32_t i3 = i0 + 3u;
            mesh.indices.push_back(i0);
            mesh.indices.push_back(i3);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i0);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i3);
        }
        const uint32_t top_l = base_v + (kSegs - 1u) * 2u;
        const uint32_t top_r = top_l + 1u;
        const uint32_t tip_v = base_v + kSegs * 2u;
        mesh.indices.push_back(top_l);
        mesh.indices.push_back(tip_v);
        mesh.indices.push_back(top_r);
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_pine_tree_mesh(float trunk_radius, float height) {
    trunk_radius = (std::isfinite(trunk_radius) && trunk_radius > 0.02f) ? trunk_radius : 0.22f;
    height = (std::isfinite(height) && height > 0.5f) ? height : 4.2f;

    MeshData mesh;
    constexpr uint32_t kSlices = 10u;

    auto append_frustum = [&](float y0, float y1, float r0, float r1, float v0, float v1) {
        const uint32_t base_v = static_cast<uint32_t>(mesh.vertices.size());
        const float dy = std::max(y1 - y0, 1e-4f);
        const float dr = r0 - r1;
        const float slope_len = std::sqrt(dy * dy + dr * dr);
        const float ny = (slope_len > 1e-5f) ? (dr / slope_len) : 0.0f;
        const float nr = (slope_len > 1e-5f) ? (dy / slope_len) : 1.0f;

        for (uint32_t i = 0u; i <= kSlices; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(kSlices);
            const float theta = u * kTwoPi;
            const float ct = std::cos(theta);
            const float st = std::sin(theta);
            const Float3 nrm = safe_normalize({ct * nr, ny, st * nr}, {0.0f, 1.0f, 0.0f});
            const Float3 tan = safe_normalize({-st, 0.0f, ct}, {1.0f, 0.0f, 0.0f});
            mesh.vertices.push_back(pack_vertex({r0 * ct, y0, r0 * st}, nrm, tan, {u, v0}));
            mesh.vertices.push_back(pack_vertex({r1 * ct, y1, r1 * st}, nrm, tan, {u, v1}));
        }
        // Outward CCW winding: cross(b - a, c - a) = (+0, +dy, 0) x (-st, 0, ct) = (+ct, 0, +st)
        for (uint32_t i = 0u; i < kSlices; ++i) {
            const uint32_t a = base_v + i * 2u;
            const uint32_t b = a + 1u;
            const uint32_t c = a + 2u;
            const uint32_t d = a + 3u;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(c);
            mesh.indices.push_back(c);
            mesh.indices.push_back(b);
            mesh.indices.push_back(d);
        }
    };

    // Outward -Y bottom cap disk so single-sided canopy undersides render closed from below
    auto append_bottom_cap = [&](float y, float radius, float v_uv) {
        const uint32_t center_v = static_cast<uint32_t>(mesh.vertices.size());
        const Float3 down{0.0f, -1.0f, 0.0f};
        const Float3 tan{1.0f, 0.0f, 0.0f};
        mesh.vertices.push_back(pack_vertex({0.0f, y, 0.0f}, down, tan, {0.5f, v_uv}));
        for (uint32_t i = 0u; i <= kSlices; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(kSlices);
            const float theta = u * kTwoPi;
            const float ct = std::cos(theta);
            const float st = std::sin(theta);
            mesh.vertices.push_back(pack_vertex({radius * ct, y, radius * st}, down, tan, {0.5f + 0.5f * ct, v_uv}));
        }
        // cross(ring_i - center, ring_{i+1} - center) = (ct, 0, st) x (-st, 0, ct) = (0, -1, 0)
        for (uint32_t i = 0u; i < kSlices; ++i) {
            mesh.indices.push_back(center_v);
            mesh.indices.push_back(center_v + 1u + i);
            mesh.indices.push_back(center_v + 2u + i);
        }
    };

    // Tapered trunk pinned at y == 0.0f
    append_frustum(0.0f, height * 0.32f, trunk_radius, trunk_radius * 0.65f, 0.0f, 0.25f);
    // 3 stacked conifer canopy tiers with closed outward -Y undersides
    const float crown_r = height * 0.34f;
    append_frustum(height * 0.24f, height * 0.60f, crown_r,         crown_r * 0.16f, 0.25f, 0.55f);
    append_bottom_cap(height * 0.24f, crown_r, 0.25f);
    append_frustum(height * 0.46f, height * 0.82f, crown_r * 0.78f, crown_r * 0.12f, 0.50f, 0.80f);
    append_bottom_cap(height * 0.46f, crown_r * 0.78f, 0.50f);
    append_frustum(height * 0.68f, height,         crown_r * 0.54f, 0.01f,           0.75f, 1.00f);
    append_bottom_cap(height * 0.68f, crown_r * 0.54f, 0.75f);

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_shrub_mesh(float radius, float height) {
    radius = (std::isfinite(radius) && radius > 0.05f) ? radius : 0.85f;
    height = (std::isfinite(height) && height > 0.05f) ? height : 1.25f;

    MeshData mesh;
    // Multi-lobe alpine shrub cluster with each ellipsoid lobe resting cleanly at y == 0.0f
    // (center.y == ry => 100% outward-CCW triangles, zero squashed/inverted bottom faces).
    struct Lobe {
        Float3 center;
        float rx;
        float ry;
        float rz;
    };
    const Lobe lobes[4] = {
        {{0.0f,            height * 0.50f, 0.0f},            radius * 0.72f, height * 0.50f, radius * 0.72f},
        {{radius * 0.38f,  height * 0.36f, radius * 0.22f},  radius * 0.48f, height * 0.36f, radius * 0.48f},
        {{-radius * 0.36f, height * 0.38f, radius * 0.26f},  radius * 0.50f, height * 0.38f, radius * 0.46f},
        {{0.04f,           height * 0.34f, -radius * 0.38f}, radius * 0.48f, height * 0.34f, radius * 0.50f},
    };
    constexpr uint32_t kStacks = 6u;
    constexpr uint32_t kSlices = 10u;

    for (const Lobe& lb : lobes) {
        const uint32_t base_v = static_cast<uint32_t>(mesh.vertices.size());
        for (uint32_t s = 0u; s <= kStacks; ++s) {
            const float v = static_cast<float>(s) / static_cast<float>(kStacks);
            const float phi = v * kPi;
            const float sp = std::sin(phi);
            const float cp = std::cos(phi);
            for (uint32_t i = 0u; i <= kSlices; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(kSlices);
                const float theta = u * kTwoPi;
                const float ct = std::cos(theta);
                const float st = std::sin(theta);
                const float px = lb.center.x + lb.rx * sp * ct;
                const float py = std::max(0.0f, lb.center.y + lb.ry * cp);
                const float pz = lb.center.z + lb.rz * sp * st;
                const Float3 nrm = safe_normalize(
                    {sp * ct / lb.rx, cp / lb.ry, sp * st / lb.rz},
                    {0.0f, cp >= 0.0f ? 1.0f : -1.0f, 0.0f});
                const Float3 tan = safe_normalize({-st, 0.0f, ct}, {1.0f, 0.0f, 0.0f});
                mesh.vertices.push_back(pack_vertex({px, py, pz}, nrm, tan, {u, std::clamp(py / height, 0.0f, 1.0f)}));
            }
        }
        // Outward CCW winding matching make_sphere_mesh: (a, c, b) and (c, d, b)
        const uint32_t ring = kSlices + 1u;
        for (uint32_t s = 0u; s < kStacks; ++s) {
            for (uint32_t i = 0u; i < kSlices; ++i) {
                const uint32_t a = base_v + s * ring + i;
                const uint32_t b = a + ring;
                const uint32_t c = a + 1u;
                const uint32_t d = b + 1u;
                if (s > 0u) {
                    mesh.indices.push_back(a);
                    mesh.indices.push_back(c);
                    mesh.indices.push_back(b);
                }
                if (s + 1u < kStacks) {
                    mesh.indices.push_back(c);
                    mesh.indices.push_back(d);
                    mesh.indices.push_back(b);
                }
            }
        }
    }

    compute_mesh_bounds(mesh);
    return mesh;
}

MeshData make_sculpted_monolith_mesh(uint32_t height_segments,
                                     uint32_t radial_segments,
                                     float base_radius,
                                     float height) {
    height_segments = std::clamp(height_segments, 8u, 512u);
    radial_segments = std::clamp(radial_segments, 12u, 512u);
    base_radius = (std::isfinite(base_radius) && base_radius > 0.05f) ? base_radius : 0.85f;
    height = (std::isfinite(height) && height > 0.2f) ? height : 4.4f;

    // Single-index closed 2-manifold sculpted architectural obelisk/monolith:
    // fluted vertical columns, stepped citadel plinths, carved horizontal bands, and spiral relief.
    const uint32_t ring_count = height_segments + 1u;
    const uint32_t side_vcount = ring_count * radial_segments;
    const uint32_t bot_center_idx = side_vcount;
    const uint32_t top_center_idx = side_vcount + 1u;
    const uint32_t total_verts = side_vcount + 2u;

    std::vector<Float3> positions(total_verts);
    std::vector<Float2> uvs(total_verts);

    for (uint32_t r = 0u; r < ring_count; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(height_segments);
        const float y = v * height;
        // Architectural stepped taper + sculpted fluting + carved relief bands
        const float taper = 1.0f - 0.34f * v - 0.14f * (v * v);
        const float plinth = (v < 0.12f) ? (0.14f * std::cos(v / 0.12f * (kPi * 0.5f))) : 0.0f;
        const float crown = (v > 0.86f) ? (0.09f * std::sin((v - 0.86f) / 0.14f * kPi)) : 0.0f;
        const float bands = 0.045f * std::sin(v * kTwoPi * 7.0f) +
                            0.018f * std::cos(v * kTwoPi * 21.0f);
        // Smoothly attenuate lateral relief near the exact bottom/top cap rims for clean caps
        const float rim_fade = std::sin(std::clamp(v, 0.0f, 1.0f) * kPi);
        const float cap_atten = std::clamp(rim_fade * 5.0f, 0.0f, 1.0f);

        for (uint32_t j = 0u; j < radial_segments; ++j) {
            const float s = static_cast<float>(j) / static_cast<float>(radial_segments);
            const float theta = s * kTwoPi;
            // Octagonal chamfered base + 12 vertical flutes + fine spiral chiseled ridge
            const float octagon = 0.06f * std::cos(theta * 8.0f);
            const float flutes = 0.055f * std::cos(theta * 12.0f + 0.35f * std::sin(v * kTwoPi * 2.0f));
            const float chisel = 0.020f * std::sin(theta * 24.0f + v * kTwoPi * 6.0f);
            const float rad = base_radius * std::max(0.22f, taper + plinth + crown +
                                                     cap_atten * (bands + octagon + flutes + chisel));

            const uint32_t idx = r * radial_segments + j;
            positions[idx] = Float3{rad * std::cos(theta), y, rad * std::sin(theta)};
            // Continuous mirrored U avoids any UV seam jump across theta = 0 / 2*pi
            const float u_cont = 1.0f - std::abs(2.0f * s - 1.0f);
            uvs[idx] = Float2{u_cont * 2.0f, v * 3.0f};
        }
    }

    positions[bot_center_idx] = Float3{0.0f, 0.0f, 0.0f};
    uvs[bot_center_idx] = Float2{0.5f, 0.0f};
    positions[top_center_idx] = Float3{0.0f, height, 0.0f};
    uvs[top_center_idx] = Float2{0.5f, 3.0f};

    MeshData mesh;
    mesh.indices.reserve(static_cast<size_t>(height_segments) * radial_segments * 6u +
                         static_cast<size_t>(radial_segments) * 6u);

    // Side quads with outward CCW winding: (a, b, c) and (b, d, c)
    for (uint32_t r = 0u; r < height_segments; ++r) {
        const uint32_t r0 = r * radial_segments;
        const uint32_t r1 = (r + 1u) * radial_segments;
        for (uint32_t j = 0u; j < radial_segments; ++j) {
            const uint32_t j1 = (j + 1u) % radial_segments;
            const uint32_t a = r0 + j;
            const uint32_t b = r1 + j;
            const uint32_t c = r0 + j1;
            const uint32_t d = r1 + j1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(c);
            mesh.indices.push_back(b);
            mesh.indices.push_back(d);
            mesh.indices.push_back(c);
        }
    }

    // Bottom cap (-Y outward CCW) sharing opposite directed edge with bottom side row
    for (uint32_t j = 0u; j < radial_segments; ++j) {
        const uint32_t j1 = (j + 1u) % radial_segments;
        mesh.indices.push_back(bot_center_idx);
        mesh.indices.push_back(j);
        mesh.indices.push_back(j1);
    }

    // Top cap (+Y outward CCW) sharing opposite directed edge with top side row
    const uint32_t top_row = height_segments * radial_segments;
    for (uint32_t j = 0u; j < radial_segments; ++j) {
        const uint32_t j1 = (j + 1u) % radial_segments;
        mesh.indices.push_back(top_center_idx);
        mesh.indices.push_back(top_row + j1);
        mesh.indices.push_back(top_row + j);
    }

    std::vector<Float3> normals;
    std::vector<Float3> tangents;
    compute_missing_normals_and_tangents(positions, normals, false, tangents, false, uvs, mesh.indices);

    mesh.vertices.resize(total_verts);
    for (uint32_t i = 0u; i < total_verts; ++i) {
        mesh.vertices[i] = pack_vertex(positions[i], normals[i], tangents[i], uvs[i]);
    }
    compute_mesh_bounds(mesh);
    return mesh;
}

bool is_supported_procedural_uri(std::string_view uri) noexcept {
    return uri == "proc://cube" ||
           uri == "proc://sphere" ||
           uri == "proc://plane" ||
           uri == "proc://capsule" ||
           uri == "proc://cylinder" ||
           uri == "proc://torus" ||
           uri == "proc://grass_tuft" ||
           uri == "proc://pine_tree" ||
           uri == "proc://shrub" ||
           uri == "proc://monolith" ||
           uri == "proc://monolith_hd";
}

Result<MeshData> generate_procedural_mesh(std::string_view uri) {
    if (uri == "proc://cube") return make_cube_mesh();
    if (uri == "proc://sphere") return make_sphere_mesh();
    if (uri == "proc://plane") return make_plane_mesh();
    if (uri == "proc://capsule") return make_capsule_mesh();
    if (uri == "proc://cylinder") return make_cylinder_mesh();
    if (uri == "proc://torus") return make_torus_mesh();
    if (uri == "proc://grass_tuft") return make_grass_tuft_mesh();
    if (uri == "proc://pine_tree") return make_pine_tree_mesh();
    if (uri == "proc://shrub") return make_shrub_mesh();
    if (uri == "proc://monolith") return make_sculpted_monolith_mesh(160u, 160u);
    if (uri == "proc://monolith_hd") return make_sculpted_monolith_mesh(240u, 240u);
    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Unknown procedural mesh URI: " + std::string(uri)));
}

Result<MeshData> parse_obj(std::string_view obj_text) {
    std::vector<Float3> raw_pos;
    std::vector<Float2> raw_uv;
    std::vector<Float3> raw_norm;

    struct VertexKey {
        int32_t v = -1;
        int32_t vt = -1;
        int32_t vn = -1;
        bool operator==(const VertexKey&) const = default;
    };
    struct VertexKeyHash {
        size_t operator()(const VertexKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](int32_t val) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(val));
                h *= 1099511628211ULL;
            };
            mix(k.v);
            mix(k.vt);
            mix(k.vn);
            return static_cast<size_t>(h);
        }
    };

    std::unordered_map<VertexKey, uint32_t, VertexKeyHash> dedup;
    std::vector<Float3> positions;
    std::vector<Float3> normals;
    std::vector<Float2> uvs;
    std::vector<uint32_t> indices;
    bool any_normal = false;
    bool all_have_normals = true;

    auto resolve_index = [](int32_t idx, size_t count) -> Result<int32_t> {
        if (idx > 0) {
            const size_t zero_based = static_cast<size_t>(idx - 1);
            if (zero_based >= count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "OBJ index out of range"));
            }
            return static_cast<int32_t>(zero_based);
        }
        if (idx < 0) {
            const int64_t resolved = static_cast<int64_t>(count) + idx;
            if (resolved < 0 || static_cast<size_t>(resolved) >= count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Negative OBJ index out of range"));
            }
            return static_cast<int32_t>(resolved);
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "OBJ index cannot be 0"));
    };

    std::istringstream iss{std::string(obj_text)};
    std::string line;
    while (std::getline(iss, line)) {
        // Strip CR & comments
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (const size_t comment = line.find('#'); comment != std::string::npos) {
            line.resize(comment);
        }
        std::istringstream ls(line);
        std::string cmd;
        if (!(ls >> cmd)) {
            continue;
        }

        if (cmd == "v") {
            Float3 p{};
            if (!(ls >> p.x >> p.y >> p.z)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid OBJ vertex position"));
            }
            raw_pos.push_back(p);
        } else if (cmd == "vt") {
            Float2 uv{};
            if (!(ls >> uv.x >> uv.y)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid OBJ texcoord"));
            }
            raw_uv.push_back(uv);
        } else if (cmd == "vn") {
            Float3 n{};
            if (!(ls >> n.x >> n.y >> n.z)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid OBJ normal"));
            }
            raw_norm.push_back(n);
        } else if (cmd == "f") {
            std::vector<uint32_t> face_verts;
            std::string tok;
            while (ls >> tok) {
                VertexKey key{};
                const size_t s1 = tok.find('/');
                const std::string_view v_str = (s1 == std::string::npos)
                    ? std::string_view(tok)
                    : std::string_view(tok).substr(0, s1);
                int32_t parsed_v = 0;
                auto [pv_ptr, pv_ec] = std::from_chars(v_str.data(), v_str.data() + v_str.size(), parsed_v);
                if (pv_ec != std::errc{} || pv_ptr != v_str.data() + v_str.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid OBJ face vertex index"));
                }
                auto rv = resolve_index(parsed_v, raw_pos.size());
                if (!rv) return std::unexpected(rv.error());
                key.v = *rv;

                if (s1 != std::string::npos) {
                    const size_t s2 = tok.find('/', s1 + 1);
                    const std::string_view vt_str = (s2 == std::string::npos)
                        ? std::string_view(tok).substr(s1 + 1)
                        : std::string_view(tok).substr(s1 + 1, s2 - (s1 + 1));
                    if (!vt_str.empty()) {
                        int32_t parsed_vt = 0;
                        auto [pt_ptr, pt_ec] = std::from_chars(vt_str.data(), vt_str.data() + vt_str.size(), parsed_vt);
                        if (pt_ec != std::errc{} || pt_ptr != vt_str.data() + vt_str.size()) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid OBJ face texcoord index"));
                        }
                        auto rvt = resolve_index(parsed_vt, raw_uv.size());
                        if (!rvt) return std::unexpected(rvt.error());
                        key.vt = *rvt;
                    }
                    if (s2 != std::string::npos) {
                        const std::string_view vn_str = std::string_view(tok).substr(s2 + 1);
                        if (!vn_str.empty()) {
                            int32_t parsed_vn = 0;
                            auto [pn_ptr, pn_ec] = std::from_chars(vn_str.data(), vn_str.data() + vn_str.size(), parsed_vn);
                            if (pn_ec != std::errc{} || pn_ptr != vn_str.data() + vn_str.size()) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid OBJ face normal index"));
                            }
                            auto rvn = resolve_index(parsed_vn, raw_norm.size());
                            if (!rvn) return std::unexpected(rvn.error());
                            key.vn = *rvn;
                        }
                    }
                }

                if (key.vn >= 0) {
                    any_normal = true;
                } else {
                    all_have_normals = false;
                }

                auto it = dedup.find(key);
                if (it != dedup.end()) {
                    face_verts.push_back(it->second);
                } else {
                    const uint32_t new_idx = static_cast<uint32_t>(positions.size());
                    dedup.emplace(key, new_idx);
                    positions.push_back(raw_pos[static_cast<size_t>(key.v)]);
                    uvs.push_back(key.vt >= 0 ? raw_uv[static_cast<size_t>(key.vt)] : Float2{0.0f, 0.0f});
                    normals.push_back(key.vn >= 0 ? raw_norm[static_cast<size_t>(key.vn)] : Float3{0.0f, 1.0f, 0.0f});
                    face_verts.push_back(new_idx);
                }
            }

            if (face_verts.size() < 3) {
                return std::unexpected(make_error(ErrorCode::ParseError, "OBJ face must have at least 3 vertices"));
            }
            for (size_t i = 1; i + 1 < face_verts.size(); ++i) {
                indices.push_back(face_verts[0]);
                indices.push_back(face_verts[i]);
                indices.push_back(face_verts[i + 1]);
            }
        }
    }

    if (positions.empty() || indices.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "OBJ contains no geometry"));
    }

    std::vector<Float3> tangents;
    compute_missing_normals_and_tangents(
        positions, normals, any_normal && all_have_normals,
        tangents, false, uvs, indices);

    MeshData mesh;
    mesh.vertices.reserve(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        mesh.vertices.push_back(pack_vertex(positions[i], normals[i], tangents[i], uvs[i]));
    }
    mesh.indices = std::move(indices);
    compute_mesh_bounds(mesh);
    return mesh;
}

Result<MeshData> load_obj(const std::filesystem::path& path) {
    auto text = read_text_file(path);
    if (!text) {
        return std::unexpected(text.error());
    }
    return parse_obj(*text);
}

Result<MeshData> load_gltf(const std::filesystem::path& path) {
    // Handle binary .glb containers via full glTF 2.0 / GLB loader
    {
        std::string ext = path.extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        bool is_glb = (ext == ".glb");
        if (!is_glb) {
            std::ifstream probe(path, std::ios::binary);
            uint32_t magic = 0;
            if (probe.is_open() && probe.read(reinterpret_cast<char*>(&magic), 4) && magic == kGlbMagic) {
                is_glb = true;
            }
        }
        if (is_glb) {
            auto scene_res = load_gltf_scene(path);
            if (!scene_res) {
                return std::unexpected(scene_res.error());
            }
            MeshData merged{};
            for (const GltfMesh& gm : scene_res->meshes) {
                for (const GltfPrimitive& prim : gm.primitives) {
                    const uint32_t base_v = static_cast<uint32_t>(merged.vertices.size());
                    merged.vertices.insert(merged.vertices.end(),
                                           prim.mesh.vertices.begin(),
                                           prim.mesh.vertices.end());
                    merged.indices.reserve(merged.indices.size() + prim.mesh.indices.size());
                    for (uint32_t idx : prim.mesh.indices) {
                        merged.indices.push_back(base_v + idx);
                    }
                }
            }
            if (merged.vertices.empty() || merged.indices.empty()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "GLB contains no mesh geometry"));
            }
            compute_mesh_bounds(merged);
            return merged;
        }
    }

    auto text = read_text_file(path);
    if (!text) {
        return std::unexpected(text.error());
    }
    GltfJsonParser parser(*text);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    const GltfJson& root = *root_res;
    if (root.type != GltfJson::Type::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF root must be JSON object"));
    }

    const GltfJson* buffers_json = root.find("buffers");
    const GltfJson* buffer_views_json = root.find("bufferViews");
    const GltfJson* accessors_json = root.find("accessors");
    const GltfJson* meshes_json = root.find("meshes");
    if (!buffers_json || buffers_json->type != GltfJson::Type::Array || buffers_json->arr.empty() ||
        !buffer_views_json || buffer_views_json->type != GltfJson::Type::Array ||
        !accessors_json || accessors_json->type != GltfJson::Type::Array ||
        !meshes_json || meshes_json->type != GltfJson::Type::Array || meshes_json->arr.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF missing required mesh/buffer sections"));
    }

    std::vector<std::vector<uint8_t>> buffers;
    buffers.reserve(buffers_json->arr.size());
    const std::filesystem::path parent_dir = path.parent_path();
    for (const GltfJson& buf_obj : buffers_json->arr) {
        const GltfJson* uri_j = buf_obj.find("uri");
        if (!uri_j || uri_j->type != GltfJson::Type::String) {
            return std::unexpected(make_error(ErrorCode::Unsupported, "glTF buffer missing URI (GLB not supported via load_gltf)"));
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
            const std::filesystem::path bin_path = parent_dir / uri;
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

    auto parse_nonneg_size = [](double val, std::string_view field) -> Result<size_t> {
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
    };

    auto get_accessor = [&](size_t acc_idx) -> Result<AccessorSlice> {
        if (acc_idx >= accessors_json->arr.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF accessor index out of range"));
        }
        const GltfJson& acc = accessors_json->arr[acc_idx];
        const GltfJson* bv_j = acc.find("bufferView");
        const GltfJson* count_j = acc.find("count");
        const GltfJson* ctype_j = acc.find("componentType");
        const GltfJson* type_j = acc.find("type");
        if (!bv_j || !count_j || !ctype_j || !type_j ||
            bv_j->type != GltfJson::Type::Number || count_j->type != GltfJson::Type::Number ||
            ctype_j->type != GltfJson::Type::Number || type_j->type != GltfJson::Type::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF accessor"));
        }
        auto bv_idx_res = parse_nonneg_size(bv_j->num, "accessor.bufferView");
        if (!bv_idx_res) return std::unexpected(bv_idx_res.error());
        const size_t bv_idx = *bv_idx_res;
        if (bv_idx >= buffer_views_json->arr.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF bufferView index out of range"));
        }
        const GltfJson& bv = buffer_views_json->arr[bv_idx];
        size_t buf_idx = 0;
        if (const GltfJson* buf_j = bv.find("buffer")) {
            if (buf_j->type != GltfJson::Type::Number) {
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
        if (const GltfJson* bv_off_j = bv.find("byteOffset")) {
            if (bv_off_j->type != GltfJson::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Malformed glTF bufferView.byteOffset"));
            }
            auto r = parse_nonneg_size(bv_off_j->num, "bufferView.byteOffset");
            if (!r) return std::unexpected(r.error());
            bv_offset = *r;
        }

        size_t acc_offset = 0;
        if (const GltfJson* acc_off_j = acc.find("byteOffset")) {
            if (acc_off_j->type != GltfJson::Type::Number) {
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

        size_t comp_size = 0;
        if (ctype == 5121) comp_size = 1;       // UNSIGNED_BYTE
        else if (ctype == 5123) comp_size = 2;  // UNSIGNED_SHORT
        else if (ctype == 5125) comp_size = 4;  // UNSIGNED_INT
        else if (ctype == 5126) comp_size = 4;  // FLOAT
        else return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported glTF componentType"));

        size_t num_comps = 0;
        if (tname == "SCALAR") num_comps = 1;
        else if (tname == "VEC2") num_comps = 2;
        else if (tname == "VEC3") num_comps = 3;
        else if (tname == "VEC4") num_comps = 4;
        else return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported glTF accessor type"));

        const size_t elem_size = comp_size * num_comps;
        size_t bv_stride = elem_size;
        if (const GltfJson* stride_j = bv.find("byteStride")) {
            if (stride_j->type != GltfJson::Type::Number) {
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

    std::vector<Float3> positions;
    std::vector<Float3> normals;
    std::vector<Float3> tangents;
    std::vector<Float2> uvs;
    std::vector<uint32_t> indices;
    bool all_have_normals = true;
    bool all_have_tangents = true;

    for (const GltfJson& mesh_obj : meshes_json->arr) {
        const GltfJson* prims = mesh_obj.find("primitives");
        if (!prims || prims->type != GltfJson::Type::Array) continue;

        for (const GltfJson& prim : prims->arr) {
            const GltfJson* attrs = prim.find("attributes");
            if (!attrs || attrs->type != GltfJson::Type::Object) continue;
            const GltfJson* pos_j = attrs->find("POSITION");
            if (!pos_j || pos_j->type != GltfJson::Type::Number) {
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

            if (const GltfJson* norm_j = attrs->find("NORMAL"); norm_j && norm_j->type == GltfJson::Type::Number) {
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

            if (const GltfJson* tang_j = attrs->find("TANGENT"); tang_j && tang_j->type == GltfJson::Type::Number) {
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

            if (const GltfJson* uv_j = attrs->find("TEXCOORD_0"); uv_j && uv_j->type == GltfJson::Type::Number) {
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

            if (const GltfJson* idx_j = prim.find("indices"); idx_j && idx_j->type == GltfJson::Type::Number) {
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
        return std::unexpected(make_error(ErrorCode::ParseError, "glTF contains no mesh geometry"));
    }

    compute_missing_normals_and_tangents(
        positions, normals, all_have_normals,
        tangents, all_have_tangents, uvs, indices);

    MeshData mesh;
    mesh.vertices.reserve(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        mesh.vertices.push_back(pack_vertex(positions[i], normals[i], tangents[i], uvs[i]));
    }
    mesh.indices = std::move(indices);
    compute_mesh_bounds(mesh);
    return mesh;
}

Status save_stmesh(const std::filesystem::path& path, const MeshData& mesh) {
    if (mesh.vertices.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot save empty mesh"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for stmesh: " + ec.message()));
        }
    }

    MeshData bounded = mesh;
    compute_mesh_bounds(bounded);

    StMeshHeader hdr{};
    hdr.magic = kStMeshMagic;
    hdr.version = kStMeshVersion;
    hdr.vertex_count = static_cast<uint32_t>(bounded.vertices.size());
    hdr.index_count = static_cast<uint32_t>(bounded.indices.size());
    hdr.flags = 0;
    hdr.reserved = 0;
    hdr.aabb_min[0] = bounded.aabb_min.x;
    hdr.aabb_min[1] = bounded.aabb_min.y;
    hdr.aabb_min[2] = bounded.aabb_min.z;
    hdr.aabb_max[0] = bounded.aabb_max.x;
    hdr.aabb_max[1] = bounded.aabb_max.y;
    hdr.aabb_max[2] = bounded.aabb_max.z;
    hdr.sphere[0] = bounded.bounding_sphere.x;
    hdr.sphere[1] = bounded.bounding_sphere.y;
    hdr.sphere[2] = bounded.bounding_sphere.z;
    hdr.sphere[3] = bounded.bounding_sphere.w;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open stmesh for writing: " + path.string()));
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(bounded.vertices.data()),
              static_cast<std::streamsize>(bounded.vertices.size() * sizeof(PackedVertex)));
    if (!bounded.indices.empty()) {
        ofs.write(reinterpret_cast<const char*>(bounded.indices.data()),
                  static_cast<std::streamsize>(bounded.indices.size() * sizeof(uint32_t)));
    }
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed while writing stmesh: " + path.string()));
    }
    return {};
}

Result<MeshData> load_stmesh(const std::filesystem::path& path) {
    auto bytes = read_binary_file(path);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    if (bytes->size() < sizeof(StMeshHeader)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "stmesh file truncated"));
    }

    StMeshHeader hdr{};
    std::memcpy(&hdr, bytes->data(), sizeof(hdr));
    if (hdr.magic != kStMeshMagic) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid stmesh magic header"));
    }
    if (hdr.version != kStMeshVersion) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported stmesh version"));
    }

    const size_t vert_bytes = static_cast<size_t>(hdr.vertex_count) * sizeof(PackedVertex);
    const size_t idx_bytes = static_cast<size_t>(hdr.index_count) * sizeof(uint32_t);
    const size_t expected_size = sizeof(StMeshHeader) + vert_bytes + idx_bytes;
    if (bytes->size() != expected_size) {
        return std::unexpected(make_error(ErrorCode::ParseError, "stmesh size mismatch"));
    }

    MeshData mesh;
    mesh.vertices.resize(hdr.vertex_count);
    mesh.indices.resize(hdr.index_count);
    if (vert_bytes > 0) {
        std::memcpy(mesh.vertices.data(), bytes->data() + sizeof(StMeshHeader), vert_bytes);
    }
    if (idx_bytes > 0) {
        std::memcpy(mesh.indices.data(), bytes->data() + sizeof(StMeshHeader) + vert_bytes, idx_bytes);
    }
    mesh.aabb_min = {hdr.aabb_min[0], hdr.aabb_min[1], hdr.aabb_min[2]};
    mesh.aabb_max = {hdr.aabb_max[0], hdr.aabb_max[1], hdr.aabb_max[2]};
    mesh.bounding_sphere = {hdr.sphere[0], hdr.sphere[1], hdr.sphere[2], hdr.sphere[3]};
    return mesh;
}

} // namespace stratum::assets
