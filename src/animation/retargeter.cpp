#include "stratum/animation/retargeter.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::animation {

namespace {

[[nodiscard]] bool is_finite_f(float v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] Vec3 mat4_translation(const Mat4& m) noexcept {
    return Vec3(m.cols[3].x, m.cols[3].y, m.cols[3].z);
}

[[nodiscard]] Vec3 orthogonal_unit(Vec3 n) noexcept {
    const Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    const Vec3 c = cross(ref, n);
    const float l2 = length_sq(c);
    if (!std::isfinite(l2) || l2 <= 1e-12f) {
        return Vec3(1.0f, 0.0f, 0.0f);
    }
    return c * (1.0f / std::sqrt(l2));
}

[[nodiscard]] Vec3 normalize_safe(Vec3 v, Vec3 fallback) noexcept {
    const float l2 = length_sq(v);
    if (!std::isfinite(l2) || l2 <= 1e-12f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

[[nodiscard]] Quat normalize_quat_safe(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return Quat::identity();
    }
    const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!std::isfinite(l2) || l2 <= 1e-24f) {
        return Quat::identity();
    }
    const float inv = 1.0f / std::sqrt(l2);
    return Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

[[nodiscard]] Quat mat4_to_rotation_quat(const Mat4& m) noexcept {
    Vec3 c0 = normalize_safe(Vec3(m.cols[0].x, m.cols[0].y, m.cols[0].z), Vec3(1.0f, 0.0f, 0.0f));
    Vec3 c1 = normalize_safe(Vec3(m.cols[1].x, m.cols[1].y, m.cols[1].z), Vec3(0.0f, 1.0f, 0.0f));
    c1 = normalize_safe(c1 - c0 * dot(c0, c1), orthogonal_unit(c0));
    const Vec3 c2 = normalize_safe(cross(c0, c1), Vec3(0.0f, 0.0f, 1.0f));

    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;
    const float trace = m00 + m11 + m22;
    Quat q{};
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
    return normalize_quat_safe(q);
}

[[nodiscard]] Quat quat_from_to_unit(Vec3 from, Vec3 to) noexcept {
    const float d = std::clamp(dot(from, to), -1.0f, 1.0f);
    if (d >= 0.999999f) {
        return Quat::identity();
    }
    if (d <= -0.999999f) {
        return Quat::from_axis_angle(orthogonal_unit(from), std::numbers::pi_v<float>).normalized();
    }
    const Vec3 c = cross(from, to);
    const float s = std::sqrt((1.0f + d) * 2.0f);
    const float inv_s = 1.0f / std::max(s, 1e-8f);
    return normalize_quat_safe(Quat(c.x * inv_s, c.y * inv_s, c.z * inv_s, s * 0.5f));
}

// --- Strict JSON parser (rejects duplicate keys, trailing data, non-finite numbers, deep nesting) ---

class StrictRetargetJsonParser {
public:
    static constexpr uint32_t kMaxDepth = 64u;

    explicit StrictRetargetJsonParser(std::string_view src) noexcept : src_(src) {}

    [[nodiscard]] Result<scene::JsonValue> parse() {
        skip_ws();
        auto val = parse_value();
        if (!val) {
            return val;
        }
        skip_ws();
        if (pos_ < src_.size()) {
            return fail("Unexpected trailing character");
        }
        return val;
    }

private:
    [[nodiscard]] char peek() const noexcept {
        return (pos_ < src_.size()) ? src_[pos_] : '\0';
    }

    char advance() noexcept {
        const char c = src_[pos_++];
        if (c == '\n') {
            ++line_;
            col_ = 1u;
        } else {
            ++col_;
        }
        return c;
    }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                advance();
            } else {
                break;
            }
        }
    }

    [[nodiscard]] std::unexpected<Error> fail(std::string_view msg) const {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format(".stretarget JSON error at line {}, col {}: {}", line_, col_, msg)));
    }

    [[nodiscard]] Result<scene::JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) {
            return fail("Unexpected end of input");
        }
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            return scene::JsonValue(std::move(*s));
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            for (int i = 0; i < 4; ++i) advance();
            return scene::JsonValue(true);
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            for (int i = 0; i < 5; ++i) advance();
            return scene::JsonValue(false);
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            for (int i = 0; i < 4; ++i) advance();
            return scene::JsonValue(nullptr);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return fail("Unexpected token");
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    [[nodiscard]] Result<uint32_t> parse_hex4() {
        if (pos_ + 4u > src_.size()) {
            return fail("Incomplete \\uXXXX escape");
        }
        uint32_t val = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = advance();
            val <<= 4u;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("Invalid hex digit");
        }
        return val;
    }

    [[nodiscard]] Result<std::string> parse_string() {
        if (peek() != '"') {
            return fail("Expected '\"'");
        }
        advance();
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(peek());
            if (uc == '"') {
                advance();
                return out;
            }
            if (uc < 0x20u) {
                return fail("Unescaped control character in string");
            }
            if (uc == '\\') {
                advance();
                if (pos_ >= src_.size()) return fail("Unterminated escape");
                const char esc = advance();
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
                        auto cp1 = parse_hex4();
                        if (!cp1) return std::unexpected(cp1.error());
                        uint32_t cp = *cp1;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1u] == 'u') {
                                advance();
                                advance();
                                auto cp2 = parse_hex4();
                                if (!cp2) return std::unexpected(cp2.error());
                                if (*cp2 < 0xDC00u || *cp2 > 0xDFFFu) return fail("Invalid low surrogate");
                                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (*cp2 - 0xDC00u));
                            } else {
                                return fail("Unpaired high surrogate");
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return fail("Invalid escape character");
                }
            } else {
                out.push_back(advance());
            }
        }
        return fail("Unterminated string");
    }

    [[nodiscard]] Result<scene::JsonValue> parse_number() {
        const size_t start = pos_;
        if (peek() == '-') advance();
        if (pos_ >= src_.size()) return fail("Incomplete number");
        if (peek() == '0') {
            advance();
            if (pos_ < src_.size() && peek() >= '0' && peek() <= '9') {
                return fail("Leading zeros not allowed");
            }
        } else if (peek() >= '1' && peek() <= '9') {
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') advance();
        } else {
            return fail("Expected digit");
        }
        if (pos_ < src_.size() && peek() == '.') {
            advance();
            if (pos_ >= src_.size() || peek() < '0' || peek() > '9') return fail("Expected fractional digit");
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') advance();
        }
        if (pos_ < src_.size() && (peek() == 'e' || peek() == 'E')) {
            advance();
            if (pos_ < src_.size() && (peek() == '+' || peek() == '-')) advance();
            if (pos_ >= src_.size() || peek() < '0' || peek() > '9') return fail("Expected exponent digit");
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') advance();
        }
        double val = 0.0;
        const char* first = src_.data() + start;
        const char* last = src_.data() + pos_;
        auto [ptr, ec] = core::from_chars_fp(first, last, val);
        if (ec != std::errc{} || ptr != last || !std::isfinite(val)) {
            return fail("Invalid or non-finite numeric literal");
        }
        return scene::JsonValue(val);
    }

    [[nodiscard]] Result<scene::JsonValue> parse_array() {
        if (depth_ >= kMaxDepth) return fail("Maximum JSON nesting depth exceeded");
        ++depth_;
        struct Guard { uint32_t& d; ~Guard() { --d; } } guard{depth_};
        advance();
        scene::JsonValue arr = scene::JsonValue::make_array();
        skip_ws();
        if (peek() == ']') {
            advance();
            return arr;
        }
        while (true) {
            auto elem = parse_value();
            if (!elem) return elem;
            arr.array_val.push_back(std::move(*elem));
            skip_ws();
            if (pos_ >= src_.size()) return fail("Unterminated array");
            if (peek() == ']') {
                advance();
                return arr;
            }
            if (peek() != ',') return fail("Expected ',' or ']' in array");
            advance();
        }
    }

    [[nodiscard]] Result<scene::JsonValue> parse_object() {
        if (depth_ >= kMaxDepth) return fail("Maximum JSON nesting depth exceeded");
        ++depth_;
        struct Guard { uint32_t& d; ~Guard() { --d; } } guard{depth_};
        advance();
        scene::JsonValue obj = scene::JsonValue::make_object();
        std::unordered_set<std::string> seen_keys;
        skip_ws();
        if (peek() == '}') {
            advance();
            return obj;
        }
        while (true) {
            skip_ws();
            if (peek() != '"') return fail("Expected string key");
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            if (!seen_keys.insert(*key).second) {
                return fail(std::format("Duplicate key '{}'", *key));
            }
            skip_ws();
            if (peek() != ':') return fail("Expected ':' after key");
            advance();
            auto val = parse_value();
            if (!val) return val;
            obj.object_val.emplace_back(std::move(*key), std::move(*val));
            skip_ws();
            if (pos_ >= src_.size()) return fail("Unterminated object");
            if (peek() == '}') {
                advance();
                return obj;
            }
            if (peek() != ',') return fail("Expected ',' or '}' in object");
            advance();
        }
    }

    std::string_view src_;
    size_t pos_ = 0u;
    size_t line_ = 1u;
    size_t col_ = 1u;
    uint32_t depth_ = 0u;
};

[[nodiscard]] Status check_allowed_keys(const scene::JsonValue& obj,
                                        std::span<const std::string_view> allowed,
                                        std::string_view ctx) {
    if (!obj.is_object()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            std::format("Expected JSON object for {}", ctx)));
    }
    for (const auto& [k, v] : obj.object_val) {
        (void)v;
        bool ok = false;
        for (std::string_view a : allowed) {
            if (k == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Unknown key '{}' in {}", k, ctx)));
        }
    }
    return {};
}

[[nodiscard]] bool read_json_float(const scene::JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) {
        return false;
    }
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    if (v->number_val < -max_f || v->number_val > max_f) {
        return false;
    }
    const float f = static_cast<float>(v->number_val);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

[[nodiscard]] bool read_json_float3(const scene::JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) {
        return false;
    }
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (!read_json_float(&v->array_val[0], x) ||
        !read_json_float(&v->array_val[1], y) ||
        !read_json_float(&v->array_val[2], z)) {
        return false;
    }
    out = Float3{x, y, z};
    return true;
}

[[nodiscard]] bool read_json_string_array(const scene::JsonValue* v,
                                          std::vector<std::string>& out,
                                          size_t max_count) {
    if (!v || !v->is_array() || v->array_val.size() > max_count) {
        return false;
    }
    out.clear();
    out.reserve(v->array_val.size());
    for (const scene::JsonValue& elem : v->array_val) {
        if (!elem.is_string() || elem.string_val.empty()) {
            return false;
        }
        out.push_back(elem.string_val);
    }
    return true;
}

[[nodiscard]] scene::JsonValue float3_to_json(Float3 v) {
    scene::JsonValue arr = scene::JsonValue::make_array();
    arr.push_back(v.x);
    arr.push_back(v.y);
    arr.push_back(v.z);
    return arr;
}

// --- Humanoid bone name classifier for heterogeneous skeleton auto-mapping ---

enum class BoneSide : uint8_t {
    Center = 0,
    Left = 1,
    Right = 2,
};

enum class BoneSlot : uint8_t {
    Unknown = 0,
    Root,
    Pelvis,
    Spine,
    Neck,
    Head,
    Clavicle,
    UpperArm,
    LowerArm,
    Hand,
    Thigh,
    Calf,
    Foot,
};

struct ClassifiedJoint {
    uint32_t index = 0u;
    uint32_t depth = 0u;
    BoneSide side = BoneSide::Center;
    BoneSlot slot = BoneSlot::Unknown;
    bool from_shoulder_keyword = false;
};

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

[[nodiscard]] std::string strip_rig_prefixes(std::string_view raw) {
    std::string s = to_lower_ascii(raw);
    // Strip namespace before ':' or '|' (e.g., "mixamorig:LeftArm", "Armature|Hips")
    if (const size_t colon = s.rfind(':'); colon != std::string::npos) {
        s = s.substr(colon + 1u);
    }
    if (const size_t pipe = s.rfind('|'); pipe != std::string::npos) {
        s = s.substr(pipe + 1u);
    }
    constexpr std::array<std::string_view, 10> kPrefixes = {
        "mixamorig_", "def-", "def_", "org-", "org_", "mch-", "mch_", "bip01_", "bip001_", "valvebiped."
    };
    bool stripped = true;
    while (stripped) {
        stripped = false;
        for (std::string_view p : kPrefixes) {
            if (s.starts_with(p)) {
                s = s.substr(p.size());
                stripped = true;
                break;
            }
        }
    }
    return s;
}

[[nodiscard]] std::vector<std::string> tokenize_bone_name(std::string_view norm) {
    std::vector<std::string> tokens;
    std::string cur;
    for (char c : norm) {
        if (c == '_' || c == '-' || c == '.' || c == ' ' || c == '/') {
            if (!cur.empty()) {
                tokens.push_back(std::move(cur));
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        tokens.push_back(std::move(cur));
    }
    return tokens;
}

[[nodiscard]] BoneSide detect_bone_side(std::string_view raw,
                                        const std::string& norm,
                                        const std::vector<std::string>& tokens) {
    // Check explicit tokens first ("l", "r", "left", "right")
    for (const std::string& t : tokens) {
        if (t == "left" || t == "l") return BoneSide::Left;
        if (t == "right" || t == "r") return BoneSide::Right;
    }
    // Check prefix/suffix words ("leftarm", "rightleg", "armleft", "leg_r")
    if (norm.starts_with("left") || norm.ends_with("left")) return BoneSide::Left;
    if (norm.starts_with("right") || norm.ends_with("right")) return BoneSide::Right;
    // Check CamelCase trailing single letter 'L'/'R' in original name (e.g. "ShoulderL", "FootR", "HipL")
    if (raw.size() >= 3u) {
        const char last = raw.back();
        const char prev = raw[raw.size() - 2u];
        const bool prev_lower = (prev >= 'a' && prev <= 'z');
        if (prev_lower && last == 'L') return BoneSide::Left;
        if (prev_lower && last == 'R') return BoneSide::Right;
    }
    return BoneSide::Center;
}

[[nodiscard]] std::string strip_side_markers(std::string_view raw,
                                             const std::string& norm,
                                             BoneSide side) {
    std::string s = norm;
    if (side == BoneSide::Left) {
        if (s.starts_with("left_")) s = s.substr(5u);
        else if (s.starts_with("left")) s = s.substr(4u);
        if (s.ends_with("_left") || s.ends_with(".left") || s.ends_with("-left")) s.resize(s.size() - 5u);
        else if (s.ends_with("left") && s.size() > 4u) s.resize(s.size() - 4u);
        else if (s.ends_with("_l") || s.ends_with(".l") || s.ends_with("-l")) s.resize(s.size() - 2u);
        else if (raw.size() >= 3u && raw.back() == 'L' && raw[raw.size() - 2u] >= 'a' && raw[raw.size() - 2u] <= 'z') {
            s.pop_back();
        }
        if (s.starts_with("l_")) s = s.substr(2u);
    } else if (side == BoneSide::Right) {
        if (s.starts_with("right_")) s = s.substr(6u);
        else if (s.starts_with("right")) s = s.substr(5u);
        if (s.ends_with("_right") || s.ends_with(".right") || s.ends_with("-right")) s.resize(s.size() - 6u);
        else if (s.ends_with("right") && s.size() > 5u) s.resize(s.size() - 5u);
        else if (s.ends_with("_r") || s.ends_with(".r") || s.ends_with("-r")) s.resize(s.size() - 2u);
        else if (raw.size() >= 3u && raw.back() == 'R' && raw[raw.size() - 2u] >= 'a' && raw[raw.size() - 2u] <= 'z') {
            s.pop_back();
        }
        if (s.starts_with("r_")) s = s.substr(2u);
    }
    // Collapse separators for uniform matching
    std::string compact;
    compact.reserve(s.size());
    for (char c : s) {
        if (c != '_' && c != '-' && c != '.' && c != ' ') {
            compact.push_back(c);
        }
    }
    return compact;
}

[[nodiscard]] uint32_t joint_depth(const Skeleton& skel, uint32_t idx) noexcept {
    uint32_t depth = 0u;
    int32_t cur = skel.joints[idx].parent_index;
    uint32_t guard = 0u;
    while (cur >= 0 && static_cast<uint32_t>(cur) < skel.joints.size() && guard < kMaxSkeletonJoints) {
        ++depth;
        cur = skel.joints[static_cast<uint32_t>(cur)].parent_index;
        ++guard;
    }
    return depth;
}

[[nodiscard]] std::vector<ClassifiedJoint> classify_skeleton_joints(const Skeleton& skel) {
    std::vector<ClassifiedJoint> out;
    out.reserve(skel.joints.size());
    for (uint32_t i = 0u; i < skel.joint_count(); ++i) {
        const std::string& raw = skel.joints[i].name;
        const std::string norm = strip_rig_prefixes(raw);
        const auto tokens = tokenize_bone_name(norm);
        const BoneSide side = detect_bone_side(raw, norm, tokens);
        const std::string core = strip_side_markers(raw, norm, side);

        ClassifiedJoint cj{};
        cj.index = i;
        cj.depth = joint_depth(skel, i);
        cj.side = side;

        // Ignore twist/helper/crest/finger/toe secondary bones for core humanoid auto-mapping
        if (core.find("twist") != std::string::npos ||
            core.find("crest") != std::string::npos ||
            core.find("cape") != std::string::npos ||
            core.find("hair") != std::string::npos ||
            core.find("thumb") != std::string::npos ||
            core.find("index") != std::string::npos ||
            core.find("middle") != std::string::npos ||
            core.find("ring") != std::string::npos ||
            core.find("pinky") != std::string::npos ||
            core.find("finger") != std::string::npos ||
            core.find("toe") != std::string::npos ||
            core.find("ball") != std::string::npos) {
            out.push_back(cj);
            continue;
        }

        if (side == BoneSide::Center) {
            if (core == "root" || core == "armature" || core == "reference") {
                cj.slot = BoneSlot::Root;
            } else if (core == "pelvis" || core == "hips" || core == "hip" || core == "cog") {
                cj.slot = BoneSlot::Pelvis;
            } else if (core.starts_with("spine") || core == "chest" || core == "upperchest" || core == "torso") {
                cj.slot = BoneSlot::Spine;
            } else if (core.starts_with("neck")) {
                cj.slot = BoneSlot::Neck;
            } else if (core == "head") {
                cj.slot = BoneSlot::Head;
            }
        } else {
            if (core == "clavicle" || core == "collar") {
                cj.slot = BoneSlot::Clavicle;
            } else if (core == "shoulder") {
                cj.slot = BoneSlot::Clavicle;
                cj.from_shoulder_keyword = true;
            } else if (core == "upperarm" || core == "arm" || core == "uarm" || core == "bicep") {
                cj.slot = BoneSlot::UpperArm;
            } else if (core == "forearm" || core == "lowerarm" || core == "elbow" || core == "farm") {
                cj.slot = BoneSlot::LowerArm;
            } else if (core == "hand" || core == "wrist") {
                cj.slot = BoneSlot::Hand;
            } else if (core == "thigh" || core == "upleg" || core == "upperleg" || core == "hip") {
                cj.slot = BoneSlot::Thigh;
            } else if (core == "calf" || core == "shin" || core == "leg" || core == "lowerleg" || core == "knee") {
                cj.slot = BoneSlot::Calf;
            } else if (core == "foot" || core == "ankle") {
                cj.slot = BoneSlot::Foot;
            }
        }
        out.push_back(cj);
    }

    // Disambiguate "ShoulderL/R": if a side has no explicit UpperArm, promote "shoulder" to UpperArm!
    for (BoneSide s : {BoneSide::Left, BoneSide::Right}) {
        bool has_upper = false;
        for (const ClassifiedJoint& cj : out) {
            if (cj.side == s && cj.slot == BoneSlot::UpperArm) {
                has_upper = true;
                break;
            }
        }
        if (!has_upper) {
            for (ClassifiedJoint& cj : out) {
                if (cj.side == s && cj.slot == BoneSlot::Clavicle && cj.from_shoulder_keyword) {
                    cj.slot = BoneSlot::UpperArm;
                    break;
                }
            }
        }
    }
    return out;
}

[[nodiscard]] std::vector<uint32_t> build_skeleton_topo_order(const Skeleton& skel) {
    const uint32_t n = skel.joint_count();
    std::vector<uint32_t> order;
    order.reserve(n);
    std::vector<uint8_t> state(n, 0u);
    auto visit = [&](auto&& self, uint32_t idx) -> void {
        if (state[idx] != 0u) return;
        state[idx] = 1u;
        const int32_t p = skel.joints[idx].parent_index;
        if (p >= 0 && static_cast<uint32_t>(p) < n && static_cast<uint32_t>(p) != idx) {
            self(self, static_cast<uint32_t>(p));
        }
        state[idx] = 2u;
        order.push_back(idx);
    };
    for (uint32_t i = 0u; i < n; ++i) {
        visit(visit, i);
    }
    return order;
}

[[nodiscard]] float compute_chain_bind_length(const std::vector<uint32_t>& joints,
                                              const std::vector<Vec3>& bind_pos) noexcept {
    float total = 0.0f;
    for (size_t i = 0u; i + 1u < joints.size(); ++i) {
        total += length(bind_pos[joints[i + 1u]] - bind_pos[joints[i]]);
    }
    return total;
}

void mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ULL;
}

void mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (unsigned s = 0u; s < 32u; s += 8u) {
        mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

void mix_f32(uint64_t& h, float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) v = 0.0f;
    mix_u32(h, std::bit_cast<uint32_t>(v));
}

void mix_str(uint64_t& h, std::string_view sv) noexcept {
    mix_u32(h, static_cast<uint32_t>(sv.size()));
    for (char c : sv) mix_u8(h, static_cast<uint8_t>(c));
}

} // namespace

std::string_view retarget_translation_mode_name(RetargetTranslationMode mode) noexcept {
    switch (mode) {
        case RetargetTranslationMode::Animation: return "Animation";
        case RetargetTranslationMode::Skeleton: return "Skeleton";
        case RetargetTranslationMode::GloballyScaled: return "GloballyScaled";
    }
    return "Skeleton";
}

bool parse_retarget_translation_mode(std::string_view sv, RetargetTranslationMode& out) noexcept {
    if (sv == "Animation") {
        out = RetargetTranslationMode::Animation;
        return true;
    }
    if (sv == "Skeleton") {
        out = RetargetTranslationMode::Skeleton;
        return true;
    }
    if (sv == "GloballyScaled") {
        out = RetargetTranslationMode::GloballyScaled;
        return true;
    }
    return false;
}

uint64_t compute_retarget_profile_hash(const RetargetProfile& profile) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u32(h, profile.version);
    mix_str(h, profile.name);
    mix_str(h, profile.src_root_bone);
    mix_str(h, profile.dst_root_bone);
    mix_str(h, profile.src_pelvis_bone);
    mix_str(h, profile.dst_pelvis_bone);
    mix_f32(h, profile.height_scale_override);
    mix_f32(h, profile.stride_scale);
    mix_u8(h, profile.auto_align_bind_pose ? 1u : 0u);
    mix_u8(h, profile.retarget_root_motion ? 1u : 0u);
    mix_f32(h, profile.floor_height);
    mix_u32(h, static_cast<uint32_t>(profile.bone_maps.size()));
    for (const RetargetBoneMapping& bm : profile.bone_maps) {
        mix_str(h, bm.src_bone);
        mix_str(h, bm.dst_bone);
        mix_u8(h, static_cast<uint8_t>(bm.translation_mode));
        mix_f32(h, bm.rotation_weight);
    }
    mix_u32(h, static_cast<uint32_t>(profile.chains.size()));
    for (const RetargetChainMap& ch : profile.chains) {
        mix_str(h, ch.name);
        mix_u32(h, static_cast<uint32_t>(ch.src_bones.size()));
        for (const std::string& b : ch.src_bones) mix_str(h, b);
        mix_u32(h, static_cast<uint32_t>(ch.dst_bones.size()));
        for (const std::string& b : ch.dst_bones) mix_str(h, b);
        mix_u8(h, static_cast<uint8_t>(ch.translation_mode));
        mix_f32(h, ch.rotation_weight);
        mix_u8(h, ch.enable_ik ? 1u : 0u);
        mix_f32(h, ch.ik_blend);
        mix_f32(h, ch.ik_pole_weight);
        mix_f32(h, ch.pole_offset_local.x);
        mix_f32(h, ch.pole_offset_local.y);
        mix_f32(h, ch.pole_offset_local.z);
        mix_u8(h, ch.floor_clamp ? 1u : 0u);
        mix_f32(h, ch.floor_height);
        mix_f32(h, ch.ik_reach_scale);
    }
    return h;
}

Status validate_retarget_profile(const RetargetProfile& profile,
                                 const Skeleton* src_skel,
                                 const Skeleton* dst_skel) {
    if (profile.version != kCurrentRetargetProfileVersion) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            std::format("Unsupported RetargetProfile version {}", profile.version)));
    }
    if (profile.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "RetargetProfile name must not be empty"));
    }
    if (!is_finite_f(profile.height_scale_override) || profile.height_scale_override < 0.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid height_scale_override"));
    }
    if (!is_finite_f(profile.stride_scale) || profile.stride_scale <= 0.0f || profile.stride_scale > 10.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid stride_scale"));
    }
    if (!is_finite_f(profile.floor_height)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid floor_height"));
    }
    if (profile.src_root_bone.empty() != profile.dst_root_bone.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "src_root_bone and dst_root_bone must either both be set or both be empty"));
    }
    if (profile.src_pelvis_bone.empty() != profile.dst_pelvis_bone.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "src_pelvis_bone and dst_pelvis_bone must either both be set or both be empty"));
    }
    if (profile.bone_maps.size() > kMaxRetargetBoneMaps) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many bone_maps"));
    }
    if (profile.chains.size() > kMaxRetargetChains) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many chains"));
    }
    if (profile.bone_maps.empty() && profile.chains.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "RetargetProfile must define at least one bone_map or chain"));
    }

    auto check_src_bone = [&](std::string_view bone, std::string_view ctx) -> Status {
        if (bone.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Empty source bone name in {}", ctx)));
        }
        if (src_skel != nullptr && src_skel->find_joint(bone) < 0) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Source bone '{}' not found in source skeleton ({})", bone, ctx)));
        }
        return {};
    };
    auto check_dst_bone = [&](std::string_view bone, std::string_view ctx) -> Status {
        if (bone.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Empty target bone name in {}", ctx)));
        }
        if (dst_skel != nullptr && dst_skel->find_joint(bone) < 0) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Target bone '{}' not found in target skeleton ({})", bone, ctx)));
        }
        return {};
    };

    if (!profile.src_root_bone.empty()) {
        if (auto st = check_src_bone(profile.src_root_bone, "src_root_bone"); !st) return st;
        if (auto st = check_dst_bone(profile.dst_root_bone, "dst_root_bone"); !st) return st;
    }
    if (!profile.src_pelvis_bone.empty()) {
        if (auto st = check_src_bone(profile.src_pelvis_bone, "src_pelvis_bone"); !st) return st;
        if (auto st = check_dst_bone(profile.dst_pelvis_bone, "dst_pelvis_bone"); !st) return st;
    }

    std::unordered_set<std::string> mapped_dst_bones;
    for (size_t i = 0u; i < profile.bone_maps.size(); ++i) {
        const RetargetBoneMapping& bm = profile.bone_maps[i];
        const std::string ctx = std::format("bone_maps[{}]", i);
        if (auto st = check_src_bone(bm.src_bone, ctx); !st) return st;
        if (auto st = check_dst_bone(bm.dst_bone, ctx); !st) return st;
        if (!is_finite_f(bm.rotation_weight) || bm.rotation_weight < 0.0f || bm.rotation_weight > 1.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Invalid rotation_weight in {}", ctx)));
        }
        if (!mapped_dst_bones.insert(bm.dst_bone).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Duplicate target bone mapping '{}'", bm.dst_bone)));
        }
    }

    std::unordered_set<std::string> chain_names;
    for (size_t ci = 0u; ci < profile.chains.size(); ++ci) {
        const RetargetChainMap& ch = profile.chains[ci];
        const std::string ctx = std::format("chains[{}]", ci);
        if (ch.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Empty chain name in {}", ctx)));
        }
        if (!chain_names.insert(ch.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Duplicate chain name '{}'", ch.name)));
        }
        if (ch.src_bones.empty() || ch.dst_bones.empty() ||
            ch.src_bones.size() > kMaxRetargetChainJoints ||
            ch.dst_bones.size() > kMaxRetargetChainJoints) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Invalid chain bone count in chain '{}'", ch.name)));
        }
        if (!is_finite_f(ch.rotation_weight) || ch.rotation_weight < 0.0f || ch.rotation_weight > 1.0f ||
            !is_finite_f(ch.ik_blend) || ch.ik_blend < 0.0f || ch.ik_blend > 1.0f ||
            !is_finite_f(ch.ik_pole_weight) || ch.ik_pole_weight < 0.0f || ch.ik_pole_weight > 1.0f ||
            !is_finite_f3(ch.pole_offset_local) || !is_finite_f(ch.floor_height) ||
            !is_finite_f(ch.ik_reach_scale) || ch.ik_reach_scale <= 0.0f || ch.ik_reach_scale > 10.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Invalid numeric parameter in chain '{}'", ch.name)));
        }
        std::unordered_set<std::string> src_seen;
        for (const std::string& sb : ch.src_bones) {
            if (auto st = check_src_bone(sb, ch.name); !st) return st;
            if (!src_seen.insert(sb).second) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    std::format("Duplicate source bone '{}' in chain '{}'", sb, ch.name)));
            }
        }
        std::unordered_set<std::string> dst_seen;
        for (const std::string& db : ch.dst_bones) {
            if (auto st = check_dst_bone(db, ch.name); !st) return st;
            if (!dst_seen.insert(db).second) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    std::format("Duplicate target bone '{}' in chain '{}'", db, ch.name)));
            }
            if (!mapped_dst_bones.insert(db).second) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    std::format("Target bone '{}' mapped multiple times (chain '{}')", db, ch.name)));
            }
        }
    }
    return {};
}

RetargetProfile auto_build_retarget_profile(const Skeleton& src_skel,
                                            const Skeleton& dst_skel,
                                            std::string_view name) {
    RetargetProfile prof{};
    prof.version = kCurrentRetargetProfileVersion;
    prof.name = name.empty() ? "AutoRetargetProfile" : std::string(name);
    prof.auto_align_bind_pose = true;
    prof.retarget_root_motion = true;

    const auto src_cls = classify_skeleton_joints(src_skel);
    const auto dst_cls = classify_skeleton_joints(dst_skel);

    auto find_single = [](const std::vector<ClassifiedJoint>& list,
                          BoneSide side,
                          BoneSlot slot) -> int32_t {
        int32_t best = -1;
        uint32_t best_depth = UINT32_MAX;
        for (const ClassifiedJoint& cj : list) {
            if (cj.side == side && cj.slot == slot && cj.depth < best_depth) {
                best = static_cast<int32_t>(cj.index);
                best_depth = cj.depth;
            }
        }
        return best;
    };

    auto collect_sorted = [](const std::vector<ClassifiedJoint>& list,
                             const Skeleton& skel,
                             BoneSide side,
                             std::initializer_list<BoneSlot> slots) -> std::vector<std::string> {
        std::vector<ClassifiedJoint> matched;
        for (const ClassifiedJoint& cj : list) {
            if (cj.side != side) continue;
            for (BoneSlot s : slots) {
                if (cj.slot == s) {
                    matched.push_back(cj);
                    break;
                }
            }
        }
        std::sort(matched.begin(), matched.end(),
                  [](const ClassifiedJoint& a, const ClassifiedJoint& b) noexcept {
                      if (a.depth != b.depth) return a.depth < b.depth;
                      return a.index < b.index;
                  });
        std::vector<std::string> names;
        names.reserve(matched.size());
        for (const ClassifiedJoint& m : matched) {
            names.push_back(skel.joints[m.index].name);
        }
        return names;
    };

    // 1. Root & Pelvis
    const int32_t src_root = find_single(src_cls, BoneSide::Center, BoneSlot::Root);
    const int32_t dst_root = find_single(dst_cls, BoneSide::Center, BoneSlot::Root);
    if (src_root >= 0 && dst_root >= 0) {
        prof.src_root_bone = src_skel.joints[static_cast<size_t>(src_root)].name;
        prof.dst_root_bone = dst_skel.joints[static_cast<size_t>(dst_root)].name;
        prof.bone_maps.push_back(RetargetBoneMapping{
            prof.src_root_bone, prof.dst_root_bone, RetargetTranslationMode::GloballyScaled, 1.0f
        });
    }

    const int32_t src_pelvis = find_single(src_cls, BoneSide::Center, BoneSlot::Pelvis);
    const int32_t dst_pelvis = find_single(dst_cls, BoneSide::Center, BoneSlot::Pelvis);
    if (src_pelvis >= 0 && dst_pelvis >= 0) {
        prof.src_pelvis_bone = src_skel.joints[static_cast<size_t>(src_pelvis)].name;
        prof.dst_pelvis_bone = dst_skel.joints[static_cast<size_t>(dst_pelvis)].name;
        prof.bone_maps.push_back(RetargetBoneMapping{
            prof.src_pelvis_bone, prof.dst_pelvis_bone, RetargetTranslationMode::GloballyScaled, 1.0f
        });
    }

    // 2. Spine chain (handles 1 vs 2 vs 3+ spine segments seamlessly!)
    {
        auto src_spine = collect_sorted(src_cls, src_skel, BoneSide::Center, {BoneSlot::Spine});
        auto dst_spine = collect_sorted(dst_cls, dst_skel, BoneSide::Center, {BoneSlot::Spine});
        if (!src_spine.empty() && !dst_spine.empty()) {
            RetargetChainMap ch{};
            ch.name = "Spine";
            ch.src_bones = std::move(src_spine);
            ch.dst_bones = std::move(dst_spine);
            ch.translation_mode = RetargetTranslationMode::Skeleton;
            prof.chains.push_back(std::move(ch));
        }
    }

    // 3. Neck/Head chain
    {
        auto src_head = collect_sorted(src_cls, src_skel, BoneSide::Center, {BoneSlot::Neck, BoneSlot::Head});
        auto dst_head = collect_sorted(dst_cls, dst_skel, BoneSide::Center, {BoneSlot::Neck, BoneSlot::Head});
        if (!src_head.empty() && !dst_head.empty()) {
            RetargetChainMap ch{};
            ch.name = "Head";
            ch.src_bones = std::move(src_head);
            ch.dst_bones = std::move(dst_head);
            ch.translation_mode = RetargetTranslationMode::Skeleton;
            prof.chains.push_back(std::move(ch));
        }
    }

    // 4. Optional Clavicles (only mapped if BOTH source and target have explicit clavicles)
    for (BoneSide s : {BoneSide::Left, BoneSide::Right}) {
        const int32_t sc = find_single(src_cls, s, BoneSlot::Clavicle);
        const int32_t dc = find_single(dst_cls, s, BoneSlot::Clavicle);
        if (sc >= 0 && dc >= 0) {
            prof.bone_maps.push_back(RetargetBoneMapping{
                src_skel.joints[static_cast<size_t>(sc)].name,
                dst_skel.joints[static_cast<size_t>(dc)].name,
                RetargetTranslationMode::Skeleton,
                1.0f
            });
        }
    }

    // 5. Left & Right Arm chains (UpperArm -> LowerArm -> Hand)
    for (BoneSide s : {BoneSide::Left, BoneSide::Right}) {
        auto src_arm = collect_sorted(src_cls, src_skel, s, {BoneSlot::UpperArm, BoneSlot::LowerArm, BoneSlot::Hand});
        auto dst_arm = collect_sorted(dst_cls, dst_skel, s, {BoneSlot::UpperArm, BoneSlot::LowerArm, BoneSlot::Hand});
        if (!src_arm.empty() && !dst_arm.empty()) {
            RetargetChainMap ch{};
            ch.name = (s == BoneSide::Left) ? "LeftArm" : "RightArm";
            ch.src_bones = std::move(src_arm);
            ch.dst_bones = std::move(dst_arm);
            ch.translation_mode = RetargetTranslationMode::Skeleton;
            ch.enable_ik = false;
            ch.pole_offset_local = Float3{0.0f, -0.3f, -1.0f};
            prof.chains.push_back(std::move(ch));
        }
    }

    // 6. Left & Right Leg chains (Thigh -> Calf -> Foot) with floor-clamped IK enabled when 3+ joints!
    for (BoneSide s : {BoneSide::Left, BoneSide::Right}) {
        auto src_leg = collect_sorted(src_cls, src_skel, s, {BoneSlot::Thigh, BoneSlot::Calf, BoneSlot::Foot});
        auto dst_leg = collect_sorted(dst_cls, dst_skel, s, {BoneSlot::Thigh, BoneSlot::Calf, BoneSlot::Foot});
        if (!src_leg.empty() && !dst_leg.empty()) {
            RetargetChainMap ch{};
            ch.name = (s == BoneSide::Left) ? "LeftLeg" : "RightLeg";
            ch.src_bones = std::move(src_leg);
            ch.dst_bones = std::move(dst_leg);
            ch.translation_mode = RetargetTranslationMode::Skeleton;
            ch.enable_ik = (ch.src_bones.size() >= 3u && ch.dst_bones.size() >= 3u);
            ch.ik_blend = 1.0f;
            ch.pole_offset_local = Float3{0.0f, 0.0f, 1.0f};
            ch.floor_clamp = ch.enable_ik;
            ch.floor_height = prof.floor_height;
            prof.chains.push_back(std::move(ch));
        }
    }

    // Fallback: if neither bone_maps nor chains matched via humanoid slots, match identical joint names!
    if (prof.bone_maps.empty() && prof.chains.empty()) {
        for (const Joint& sj : src_skel.joints) {
            if (dst_skel.find_joint(sj.name) >= 0) {
                prof.bone_maps.push_back(RetargetBoneMapping{
                    sj.name, sj.name,
                    (sj.parent_index < 0) ? RetargetTranslationMode::GloballyScaled : RetargetTranslationMode::Skeleton,
                    1.0f
                });
            }
        }
    }

    return prof;
}

Result<CompiledRetargetMapping> compile_retarget_profile(const RetargetProfile& profile,
                                                         const Skeleton& src_skel,
                                                         const Skeleton& dst_skel) {
    if (!src_skel.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Source skeleton is invalid"));
    }
    if (!dst_skel.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Target skeleton is invalid"));
    }
    if (auto st = validate_retarget_profile(profile, &src_skel, &dst_skel); !st) {
        return std::unexpected(st.error());
    }

    CompiledRetargetMapping out{};
    out.profile_hash = compute_retarget_profile_hash(profile);
    out.name = profile.name;
    out.src_joint_count = src_skel.joint_count();
    out.dst_joint_count = dst_skel.joint_count();
    out.stride_scale = profile.stride_scale;
    out.floor_height = profile.floor_height;
    out.auto_align_bind_pose = profile.auto_align_bind_pose;
    out.retarget_root_motion = profile.retarget_root_motion;

    // Precompute bind-pose global rotations and positions for both skeletons
    std::vector<PoseTrs> src_rest(out.src_joint_count);
    src_skel.fill_rest_pose(src_rest);
    std::vector<Mat4> src_globals(out.src_joint_count, Mat4::identity());
    compute_global_transforms(src_skel, src_rest, src_globals);
    out.src_bind_global_rot.resize(out.src_joint_count);
    out.src_bind_global_pos.resize(out.src_joint_count);
    float src_min_y = 1e30f;
    for (uint32_t i = 0u; i < out.src_joint_count; ++i) {
        out.src_bind_global_rot[i] = mat4_to_rotation_quat(src_globals[i]);
        out.src_bind_global_pos[i] = mat4_translation(src_globals[i]);
        src_min_y = std::min(src_min_y, out.src_bind_global_pos[i].y);
    }

    std::vector<PoseTrs> dst_rest(out.dst_joint_count);
    dst_skel.fill_rest_pose(dst_rest);
    std::vector<Mat4> dst_globals(out.dst_joint_count, Mat4::identity());
    compute_global_transforms(dst_skel, dst_rest, dst_globals);
    out.dst_bind_global_rot.resize(out.dst_joint_count);
    out.dst_bind_global_pos.resize(out.dst_joint_count);
    float dst_min_y = 1e30f;
    for (uint32_t i = 0u; i < out.dst_joint_count; ++i) {
        out.dst_bind_global_rot[i] = mat4_to_rotation_quat(dst_globals[i]);
        out.dst_bind_global_pos[i] = mat4_translation(dst_globals[i]);
        dst_min_y = std::min(dst_min_y, out.dst_bind_global_pos[i].y);
    }

    out.dst_topo_order = build_skeleton_topo_order(dst_skel);
    out.src_root_joint = profile.src_root_bone.empty() ? -1 : src_skel.find_joint(profile.src_root_bone);
    out.dst_root_joint = profile.dst_root_bone.empty() ? -1 : dst_skel.find_joint(profile.dst_root_bone);
    out.src_pelvis_joint = profile.src_pelvis_bone.empty() ? -1 : src_skel.find_joint(profile.src_pelvis_bone);
    out.dst_pelvis_joint = profile.dst_pelvis_bone.empty() ? -1 : dst_skel.find_joint(profile.dst_pelvis_bone);

    // Compute pelvis heights relative to lowest bind joint (feet/floor) so height_scale is invariant to origin offset.
    // Guard zero/degenerate/non-finite heights safely by falling back to height_scale = 1.0f (never 1000x blowup!).
    float src_h = 0.0f;
    float dst_h = 0.0f;
    if (out.src_pelvis_joint >= 0 && out.dst_pelvis_joint >= 0) {
        src_h = out.src_bind_global_pos[static_cast<size_t>(out.src_pelvis_joint)].y - src_min_y;
        dst_h = out.dst_bind_global_pos[static_cast<size_t>(out.dst_pelvis_joint)].y - dst_min_y;
        if (!std::isfinite(src_h) || src_h <= 1e-4f) {
            src_h = std::abs(out.src_bind_global_pos[static_cast<size_t>(out.src_pelvis_joint)].y);
        }
        if (!std::isfinite(dst_h) || dst_h <= 1e-4f) {
            dst_h = std::abs(out.dst_bind_global_pos[static_cast<size_t>(out.dst_pelvis_joint)].y);
        }
    } else {
        float src_max_y = -1e30f;
        float dst_max_y = -1e30f;
        for (const Vec3& p : out.src_bind_global_pos) src_max_y = std::max(src_max_y, p.y);
        for (const Vec3& p : out.dst_bind_global_pos) dst_max_y = std::max(dst_max_y, p.y);
        src_h = src_max_y - src_min_y;
        dst_h = dst_max_y - dst_min_y;
    }
    const bool valid_heights =
        std::isfinite(src_h) && std::isfinite(dst_h) && src_h > 1e-4f && dst_h > 1e-4f;
    out.src_pelvis_height = (std::isfinite(src_h) && src_h > 1e-4f) ? src_h : 1.0f;
    out.dst_pelvis_height = (std::isfinite(dst_h) && dst_h > 1e-4f) ? dst_h : 1.0f;
    if (profile.height_scale_override > 0.0f && std::isfinite(profile.height_scale_override)) {
        out.height_scale = profile.height_scale_override;
    } else if (valid_heights) {
        out.height_scale = dst_h / src_h;
    } else {
        out.height_scale = 1.0f;
    }

    out.dst_to_bone_op.assign(out.dst_joint_count, -1);
    out.dst_to_chain_index.assign(out.dst_joint_count, -1);
    out.dst_to_chain_op_index.assign(out.dst_joint_count, -1);

    // Compile explicit single-bone mappings
    out.bone_ops.reserve(profile.bone_maps.size());
    for (const RetargetBoneMapping& bm : profile.bone_maps) {
        const uint32_t sj = static_cast<uint32_t>(src_skel.find_joint(bm.src_bone));
        const uint32_t dj = static_cast<uint32_t>(dst_skel.find_joint(bm.dst_bone));
        CompiledRetargetBoneOp op{};
        op.src_joint = sj;
        op.dst_joint = dj;
        op.translation_mode = bm.translation_mode;
        op.rotation_weight = std::clamp(bm.rotation_weight, 0.0f, 1.0f);
        op.bind_align_rot = Quat::identity();
        op.is_root_motion_joint = (static_cast<int32_t>(dj) == out.dst_root_joint ||
                                   static_cast<int32_t>(dj) == out.dst_pelvis_joint);
        out.dst_to_bone_op[dj] = static_cast<int32_t>(out.bone_ops.size());
        out.bone_ops.push_back(op);
    }

    // Compile chains (supports arbitrary differing bone counts + T-pose <-> A-pose bind alignment!)
    out.chains.reserve(profile.chains.size());
    for (const RetargetChainMap& ch : profile.chains) {
        CompiledRetargetChain cc{};
        cc.name = ch.name;
        cc.enable_ik = ch.enable_ik;
        cc.ik_blend = std::clamp(ch.ik_blend, 0.0f, 1.0f);
        cc.ik_pole_weight = std::clamp(ch.ik_pole_weight, 0.0f, 1.0f);
        cc.pole_offset_local = ch.pole_offset_local;
        cc.floor_clamp = ch.floor_clamp;
        cc.floor_height = ch.floor_height;
        cc.ik_reach_scale = ch.ik_reach_scale;

        cc.src_joints.reserve(ch.src_bones.size());
        for (const std::string& sb : ch.src_bones) {
            cc.src_joints.push_back(static_cast<uint32_t>(src_skel.find_joint(sb)));
        }
        cc.dst_joints.reserve(ch.dst_bones.size());
        for (const std::string& db : ch.dst_bones) {
            cc.dst_joints.push_back(static_cast<uint32_t>(dst_skel.find_joint(db)));
        }
        cc.src_chain_length = compute_chain_bind_length(cc.src_joints, out.src_bind_global_pos);
        cc.dst_chain_length = compute_chain_bind_length(cc.dst_joints, out.dst_bind_global_pos);
        cc.src_tip_bind_y = out.src_bind_global_pos[cc.src_joints.back()].y;
        cc.dst_tip_bind_y = out.dst_bind_global_pos[cc.dst_joints.back()].y;

        const size_t n_src = cc.src_joints.size();
        const size_t n_dst = cc.dst_joints.size();
        cc.bone_ops.resize(n_dst);

        for (size_t k = 0u; k < n_dst; ++k) {
            CompiledRetargetChainBoneOp bop{};
            bop.dst_joint = cc.dst_joints[k];
            bop.translation_mode = ch.translation_mode;
            bop.rotation_weight = std::clamp(ch.rotation_weight, 0.0f, 1.0f);

            if (n_src == 1u) {
                bop.src_joint_a = cc.src_joints[0];
                bop.src_joint_b = cc.src_joints[0];
                bop.src_blend = 0.0f;
            } else if (n_dst == n_src) {
                bop.src_joint_a = cc.src_joints[k];
                bop.src_joint_b = cc.src_joints[k];
                bop.src_blend = 0.0f;
            } else {
                const float u = (n_dst > 1u)
                    ? (static_cast<float>(k) / static_cast<float>(n_dst - 1u))
                    : 0.0f;
                const float sf = u * static_cast<float>(n_src - 1u);
                const size_t s0 = std::min(static_cast<size_t>(std::floor(sf)), n_src - 1u);
                const size_t s1 = std::min(s0 + 1u, n_src - 1u);
                bop.src_joint_a = cc.src_joints[s0];
                bop.src_joint_b = cc.src_joints[s1];
                bop.src_blend = sf - static_cast<float>(s0);
            }

            // Compute bind-pose orientation alignment quaternion (aligns A-pose <-> T-pose segment axes)
            bop.bind_align_rot = Quat::identity();
            if (profile.auto_align_bind_pose && n_src >= 2u && n_dst >= 2u) {
                if (k + 1u < n_dst) {
                    const Vec3 dst_seg = out.dst_bind_global_pos[cc.dst_joints[k + 1u]] -
                                         out.dst_bind_global_pos[cc.dst_joints[k]];
                    const size_t seg_idx = (n_dst - 1u == n_src - 1u)
                        ? k
                        : std::min(
                              static_cast<size_t>(std::round(
                                  (static_cast<float>(k) / static_cast<float>(n_dst - 1u)) *
                                  static_cast<float>(n_src - 2u))),
                              n_src - 2u);
                    const Vec3 src_seg = out.src_bind_global_pos[cc.src_joints[seg_idx + 1u]] -
                                         out.src_bind_global_pos[cc.src_joints[seg_idx]];
                    if (length_sq(dst_seg) > 1e-8f && length_sq(src_seg) > 1e-8f) {
                        bop.bind_align_rot = quat_from_to_unit(normalize(dst_seg), normalize(src_seg));
                    }
                } else if (k > 0u) {
                    // Leaf bone inherits preceding segment's bind alignment so wrist/ankle stay straight
                    bop.bind_align_rot = cc.bone_ops[k - 1u].bind_align_rot;
                }
            }

            cc.bone_ops[k] = bop;
            out.dst_to_chain_index[bop.dst_joint] = static_cast<int32_t>(out.chains.size());
            out.dst_to_chain_op_index[bop.dst_joint] = static_cast<int32_t>(k);
        }

        out.chains.push_back(std::move(cc));
    }

    return out;
}

RetargetPoseStats retarget_pose(const CompiledRetargetMapping& mapping,
                                const Skeleton& src_skel,
                                std::span<const PoseTrs> src_local_pose,
                                const Skeleton& dst_skel,
                                std::span<PoseTrs> out_dst_local_pose) {
    RetargetPoseStats stats{};
    if (!mapping.is_valid() ||
        src_skel.joint_count() != mapping.src_joint_count ||
        dst_skel.joint_count() != mapping.dst_joint_count ||
        src_local_pose.size() < mapping.src_joint_count ||
        out_dst_local_pose.size() < mapping.dst_joint_count) {
        return stats;
    }

    const uint32_t n_src = mapping.src_joint_count;
    const uint32_t n_dst = mapping.dst_joint_count;

    // Sanitize source pose (never propagate NaN/Inf!)
    std::array<PoseTrs, kMaxSkeletonJoints> safe_src{};
    for (uint32_t i = 0u; i < n_src; ++i) {
        PoseTrs p = src_local_pose[i];
        if (!is_finite_f3(p.position)) p.position = src_skel.joints[i].rest_pos;
        p.rotation = normalize_quat_safe(p.rotation);
        if (!is_finite_f3(p.scale)) p.scale = src_skel.joints[i].rest_scale;
        safe_src[i] = p;
    }

    std::array<Mat4, kMaxSkeletonJoints> src_globals{};
    compute_global_transforms(src_skel, std::span<const PoseTrs>(safe_src.data(), n_src),
                              std::span<Mat4>(src_globals.data(), n_src));

    std::array<Quat, kMaxSkeletonJoints> src_anim_rot{};
    std::array<Vec3, kMaxSkeletonJoints> src_anim_pos{};
    std::array<Quat, kMaxSkeletonJoints> src_delta_rot{};
    for (uint32_t i = 0u; i < n_src; ++i) {
        src_anim_rot[i] = mat4_to_rotation_quat(src_globals[i]);
        src_anim_pos[i] = mat4_translation(src_globals[i]);
        // Exact model/component-space orientation delta from source bind pose:
        // R_delta = R_src_anim * R_src_bind^-1
        src_delta_rot[i] = normalize_quat_safe(src_anim_rot[i] * mapping.src_bind_global_rot[i].conjugate());
    }

    // Start target pose from exact rest pose
    dst_skel.fill_rest_pose(out_dst_local_pose);
    std::array<Mat4, kMaxSkeletonJoints> dst_globals{};
    std::array<Quat, kMaxSkeletonJoints> dst_global_rot{};

    // Topological parent-before-child pass over target skeleton
    for (uint32_t dj : mapping.dst_topo_order) {
        if (dj >= n_dst) continue;
        const Joint& j = dst_skel.joints[dj];
        const int32_t p_idx = j.parent_index;
        const bool has_parent = (p_idx >= 0 && static_cast<uint32_t>(p_idx) < n_dst);
        const Mat4 parent_mat = has_parent ? dst_globals[static_cast<uint32_t>(p_idx)] : Mat4::identity();
        const Quat parent_rot = has_parent ? dst_global_rot[static_cast<uint32_t>(p_idx)] : Quat::identity();

        PoseTrs local_out = j.rest_trs();
        if (!is_finite_f3(local_out.position)) local_out.position = Float3{0.0f, 0.0f, 0.0f};
        local_out.rotation = normalize_quat_safe(local_out.rotation);
        if (!is_finite_f3(local_out.scale)) local_out.scale = Float3{1.0f, 1.0f, 1.0f};
        const Quat safe_rest_rot = normalize_quat_safe(j.rest_rot);
        const int32_t bone_op_idx = mapping.dst_to_bone_op[dj];
        const int32_t chain_idx = mapping.dst_to_chain_index[dj];

        if (bone_op_idx >= 0 && static_cast<size_t>(bone_op_idx) < mapping.bone_ops.size()) {
            const CompiledRetargetBoneOp& op = mapping.bone_ops[static_cast<size_t>(bone_op_idx)];
            if (op.src_joint < n_src) {
                const Quat delta_m = src_delta_rot[op.src_joint];
                const Quat target_global_r = normalize_quat_safe(
                    delta_m * op.bind_align_rot * mapping.dst_bind_global_rot[dj]);
                const Quat solved_local_r = normalize_quat_safe(parent_rot.conjugate() * target_global_r);
                local_out.rotation = (op.rotation_weight < 0.9999f)
                    ? normalize_quat_safe(Quat::slerp(safe_rest_rot, solved_local_r, op.rotation_weight))
                    : solved_local_r;

                if (op.translation_mode == RetargetTranslationMode::Animation) {
                    local_out.position = safe_src[op.src_joint].position;
                } else if (op.translation_mode == RetargetTranslationMode::GloballyScaled) {
                    const bool apply_rm = !op.is_root_motion_joint || mapping.retarget_root_motion;
                    if (apply_rm) {
                        const Vec3 src_disp = src_anim_pos[op.src_joint] - mapping.src_bind_global_pos[op.src_joint];
                        const float hs = mapping.height_scale;
                        const float xz_s = hs * mapping.stride_scale;
                        const Vec3 dst_target_pos = mapping.dst_bind_global_pos[dj] +
                            Vec3(src_disp.x * xz_s, src_disp.y * hs, src_disp.z * xz_s);
                        const Vec3 local_p = has_parent
                            ? parent_mat.inverse().transform_point(dst_target_pos)
                            : dst_target_pos;
                        if (is_finite_vec3(local_p)) {
                            local_out.position = local_p.to_float3();
                        }
                    }
                }
                ++stats.bones_retargeted;
            }
        } else if (chain_idx >= 0 && static_cast<size_t>(chain_idx) < mapping.chains.size()) {
            const CompiledRetargetChain& ch = mapping.chains[static_cast<size_t>(chain_idx)];
            const int32_t cop_idx = mapping.dst_to_chain_op_index[dj];
            if (cop_idx >= 0 && static_cast<size_t>(cop_idx) < ch.bone_ops.size()) {
                const CompiledRetargetChainBoneOp& bop = ch.bone_ops[static_cast<size_t>(cop_idx)];
                if (bop.src_joint_a < n_src && bop.src_joint_b < n_src) {
                    const Quat delta_a = src_delta_rot[bop.src_joint_a];
                    const Quat delta_b = src_delta_rot[bop.src_joint_b];
                    const Quat delta_m = (bop.src_joint_a == bop.src_joint_b || bop.src_blend <= 1e-6f)
                        ? delta_a
                        : normalize_quat_safe(Quat::slerp(delta_a, delta_b, bop.src_blend));

                    const Quat target_global_r = normalize_quat_safe(
                        delta_m * bop.bind_align_rot * mapping.dst_bind_global_rot[dj]);
                    const Quat solved_local_r = normalize_quat_safe(parent_rot.conjugate() * target_global_r);
                    local_out.rotation = (bop.rotation_weight < 0.9999f)
                        ? normalize_quat_safe(Quat::slerp(safe_rest_rot, solved_local_r, bop.rotation_weight))
                        : solved_local_r;

                    if (bop.translation_mode == RetargetTranslationMode::Animation) {
                        local_out.position = safe_src[bop.src_joint_a].position;
                    } else if (bop.translation_mode == RetargetTranslationMode::GloballyScaled) {
                        const Vec3 src_disp = src_anim_pos[bop.src_joint_a] - mapping.src_bind_global_pos[bop.src_joint_a];
                        const Vec3 dst_target_pos = mapping.dst_bind_global_pos[dj] + src_disp * mapping.height_scale;
                        const Vec3 local_p = has_parent
                            ? parent_mat.inverse().transform_point(dst_target_pos)
                            : dst_target_pos;
                        if (is_finite_vec3(local_p)) {
                            local_out.position = local_p.to_float3();
                        }
                    }
                    ++stats.bones_retargeted;
                }
            }
        }

        out_dst_local_pose[dj] = local_out;
        dst_globals[dj] = parent_mat * local_out.to_mat4();
        dst_global_rot[dj] = mat4_to_rotation_quat(dst_globals[dj]);
    }

    // Optional Chain End-Effector IK Goal Transfer pass
    const auto dst_gspan = std::span<Mat4>(dst_globals.data(), n_dst);
    for (const CompiledRetargetChain& ch : mapping.chains) {
        if (!ch.enable_ik || ch.ik_blend <= 1e-6f || ch.dst_joints.size() < 3u || ch.src_joints.size() < 2u) {
            continue;
        }
        compute_global_transforms(dst_skel, out_dst_local_pose, dst_gspan);

        const uint32_t src_root = ch.src_joints.front();
        const uint32_t src_tip = ch.src_joints.back();
        const uint32_t dst_root = ch.dst_joints.front();
        const uint32_t dst_tip = ch.dst_joints.back();

        const Vec3 p_src_root = src_anim_pos[src_root];
        const Vec3 p_src_tip = src_anim_pos[src_tip];
        const Vec3 p_dst_root = mat4_translation(dst_globals[dst_root]);
        const Quat tip_fk_global_rot = mat4_to_rotation_quat(dst_globals[dst_tip]);

        const float ratio = (ch.src_chain_length > 1e-5f)
            ? ((ch.dst_chain_length / ch.src_chain_length) * ch.ik_reach_scale)
            : (mapping.height_scale * ch.ik_reach_scale);

        Vec3 goal = p_dst_root + (p_src_tip - p_src_root) * ratio;
        if (ch.floor_clamp) {
            const float src_lift = p_src_tip.y - ch.src_tip_bind_y;
            const float dst_floor_base = std::max(ch.floor_height, ch.dst_tip_bind_y);
            goal.y = std::max(ch.floor_height, dst_floor_base + src_lift * ratio);
        }

        // Compute pole vector from source mid-joint bend direction blended with target FK mid-joint bend
        Vec3 pole_dir = Vec3(ch.pole_offset_local);
        if (ch.dst_joints.size() >= 3u) {
            const Vec3 dst_mid = mat4_translation(dst_globals[ch.dst_joints[1u]]);
            const Vec3 dst_tip_p = mat4_translation(dst_globals[dst_tip]);
            const Vec3 chord = normalize_safe(dst_tip_p - p_dst_root, Vec3(0.0f, -1.0f, 0.0f));
            Vec3 fk_bend = (dst_mid - p_dst_root) - chord * dot(dst_mid - p_dst_root, chord);
            if (ch.src_joints.size() >= 3u && ch.ik_pole_weight > 1e-4f) {
                const Vec3 s_mid = src_anim_pos[ch.src_joints[1u]];
                const Vec3 s_chord = normalize_safe(p_src_tip - p_src_root, chord);
                const Vec3 s_bend = (s_mid - p_src_root) - s_chord * dot(s_mid - p_src_root, s_chord);
                if (length_sq(s_bend) > 1e-8f) {
                    const Vec3 s_u = normalize(s_bend);
                    if (length_sq(fk_bend) > 1e-8f) {
                        fk_bend = lerp(normalize(fk_bend), s_u, ch.ik_pole_weight);
                    } else {
                        fk_bend = s_u;
                    }
                }
            }
            if (length_sq(fk_bend) > 1e-8f) {
                pole_dir = normalize(fk_bend);
            }
        }
        const Vec3 pole_target = p_dst_root + normalize_safe(pole_dir, Vec3(0.0f, 0.0f, 1.0f)) *
                                 std::max(ch.dst_chain_length, 0.25f);

        if (ch.dst_joints.size() == 3u) {
            TwoBoneIkParams ikp{};
            ikp.root_joint = ch.dst_joints[0u];
            ikp.mid_joint = ch.dst_joints[1u];
            ikp.end_joint = ch.dst_joints[2u];
            ikp.target_pos = goal;
            ikp.pole_target = pole_target;
            ikp.use_pole_target = true;
            ikp.weight = ch.ik_blend;
            ikp.max_extension_ratio = 0.999f;
            const TwoBoneIkResult r = solve_two_bone_ik(dst_skel, out_dst_local_pose, ikp);
            if (r.valid) {
                ++stats.ik_chains_solved;
                stats.max_ik_error = std::max(stats.max_ik_error, r.final_error);
            }
        } else {
            FabrikIkParams fp{};
            fp.chain_joints = ch.dst_joints;
            fp.target_pos = goal;
            fp.tolerance = 1e-4f;
            fp.max_iterations = 24u;
            fp.weight = ch.ik_blend;
            const FabrikIkResult r = solve_fabrik_ik(dst_skel, out_dst_local_pose, fp);
            if (r.valid) {
                ++stats.ik_chains_solved;
                stats.max_ik_error = std::max(stats.max_ik_error, r.final_error);
            }
        }

        // Preserve FK tip global orientation after IK solves limb positioning
        compute_global_transforms(dst_skel, out_dst_local_pose, dst_gspan);
        const int32_t tip_parent = dst_skel.joints[dst_tip].parent_index;
        const Quat tip_parent_rot = (tip_parent >= 0 && static_cast<uint32_t>(tip_parent) < n_dst)
            ? mat4_to_rotation_quat(dst_globals[static_cast<uint32_t>(tip_parent)])
            : Quat::identity();
        const Quat desired_tip_local = normalize_quat_safe(tip_parent_rot.conjugate() * tip_fk_global_rot);
        out_dst_local_pose[dst_tip].rotation = (ch.ik_blend < 0.9999f)
            ? normalize_quat_safe(Quat::slerp(out_dst_local_pose[dst_tip].rotation, desired_tip_local, ch.ik_blend))
            : desired_tip_local;
    }

    stats.valid = true;
    stats.applied_height_scale = mapping.height_scale;
    return stats;
}

Result<RetargetPoseStats> retarget_pose(const RetargetProfile& profile,
                                        const Skeleton& src_skel,
                                        std::span<const PoseTrs> src_local_pose,
                                        const Skeleton& dst_skel,
                                        std::span<PoseTrs> out_dst_local_pose) {
    auto compiled = compile_retarget_profile(profile, src_skel, dst_skel);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    return retarget_pose(*compiled, src_skel, src_local_pose, dst_skel, out_dst_local_pose);
}

Result<AnimationClip> retarget_clip(const CompiledRetargetMapping& mapping,
                                    const Skeleton& src_skel,
                                    const AnimationClip& src_clip,
                                    const Skeleton& dst_skel,
                                    float sample_rate_hz) {
    if (!mapping.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid CompiledRetargetMapping"));
    }
    if (!src_skel.is_valid() || !dst_skel.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid source or target skeleton"));
    }
    if (!is_finite_f(sample_rate_hz) || sample_rate_hz <= 0.0f || sample_rate_hz > 1000.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid sample_rate_hz"));
    }
    if (!is_finite_f(src_clip.duration_sec) || src_clip.duration_sec < 0.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid source clip duration"));
    }

    AnimationClip dst_clip{};
    dst_clip.name = src_clip.name.empty() ? "RetargetedClip" : src_clip.name;
    dst_clip.duration_sec = src_clip.duration_sec;
    dst_clip.events = src_clip.events;

    const float duration = src_clip.duration_sec;
    uint32_t sample_count = 1u;
    if (duration > 1e-6f) {
        const double raw_intervals = std::ceil(static_cast<double>(duration) * static_cast<double>(sample_rate_hz));
        const double clamped_intervals = std::isfinite(raw_intervals)
            ? std::clamp(raw_intervals, 1.0, 16383.0)
            : 16383.0;
        sample_count = static_cast<uint32_t>(clamped_intervals) + 1u;
    }

    const uint32_t n_src = src_skel.joint_count();
    const uint32_t n_dst = dst_skel.joint_count();
    std::vector<PoseTrs> src_pose(n_src);
    std::vector<PoseTrs> dst_pose(n_dst);

    dst_clip.tracks.resize(n_dst);
    for (uint32_t j = 0u; j < n_dst; ++j) {
        dst_clip.tracks[j].joint_index = j;
        dst_clip.tracks[j].positions.reserve(sample_count);
        dst_clip.tracks[j].rotations.reserve(sample_count);
        dst_clip.tracks[j].scales.reserve(sample_count);
    }

    for (uint32_t s = 0u; s < sample_count; ++s) {
        const float t = (sample_count > 1u)
            ? (duration * static_cast<float>(s) / static_cast<float>(sample_count - 1u))
            : 0.0f;
        src_skel.fill_rest_pose(src_pose);
        // Sample non-looping at exact endpoints so t == duration_sec preserves final keyframe!
        src_clip.sample_pose(t, false, src_pose);
        const RetargetPoseStats st = retarget_pose(mapping, src_skel, src_pose, dst_skel, dst_pose);
        if (!st.valid) {
            return std::unexpected(make_error(ErrorCode::Internal, "Pose retargeting failed during clip bake"));
        }
        for (uint32_t j = 0u; j < n_dst; ++j) {
            dst_clip.tracks[j].positions.push_back(KeyframeVec3{t, dst_pose[j].position, {}, {}});
            dst_clip.tracks[j].rotations.push_back(KeyframeQuat{t, dst_pose[j].rotation, {}, {}});
            dst_clip.tracks[j].scales.push_back(KeyframeVec3{t, dst_pose[j].scale, {}, {}});
        }
    }

    dst_clip.sort_and_finalize();
    return dst_clip;
}

Result<AnimationClip> retarget_clip(const RetargetProfile& profile,
                                    const Skeleton& src_skel,
                                    const AnimationClip& src_clip,
                                    const Skeleton& dst_skel,
                                    float sample_rate_hz) {
    auto compiled = compile_retarget_profile(profile, src_skel, dst_skel);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    return retarget_clip(*compiled, src_skel, src_clip, dst_skel, sample_rate_hz);
}

// --- Strict .stretarget JSON Codec ---

scene::JsonValue retarget_profile_to_json(const RetargetProfile& profile) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("version", profile.version);
    root.set("name", profile.name);
    if (!profile.src_root_bone.empty()) {
        root.set("src_root_bone", profile.src_root_bone);
        root.set("dst_root_bone", profile.dst_root_bone);
    }
    if (!profile.src_pelvis_bone.empty()) {
        root.set("src_pelvis_bone", profile.src_pelvis_bone);
        root.set("dst_pelvis_bone", profile.dst_pelvis_bone);
    }
    root.set("height_scale_override", profile.height_scale_override);
    root.set("stride_scale", profile.stride_scale);
    root.set("auto_align_bind_pose", profile.auto_align_bind_pose);
    root.set("retarget_root_motion", profile.retarget_root_motion);
    root.set("floor_height", profile.floor_height);

    scene::JsonValue bms = scene::JsonValue::make_array();
    for (const RetargetBoneMapping& bm : profile.bone_maps) {
        scene::JsonValue o = scene::JsonValue::make_object();
        o.set("src_bone", bm.src_bone);
        o.set("dst_bone", bm.dst_bone);
        o.set("translation_mode", std::string(retarget_translation_mode_name(bm.translation_mode)));
        o.set("rotation_weight", bm.rotation_weight);
        bms.push_back(std::move(o));
    }
    root.set("bone_maps", std::move(bms));

    scene::JsonValue chs = scene::JsonValue::make_array();
    for (const RetargetChainMap& ch : profile.chains) {
        scene::JsonValue o = scene::JsonValue::make_object();
        o.set("name", ch.name);
        scene::JsonValue sb = scene::JsonValue::make_array();
        for (const std::string& s : ch.src_bones) sb.push_back(s);
        o.set("src_bones", std::move(sb));
        scene::JsonValue db = scene::JsonValue::make_array();
        for (const std::string& d : ch.dst_bones) db.push_back(d);
        o.set("dst_bones", std::move(db));
        o.set("translation_mode", std::string(retarget_translation_mode_name(ch.translation_mode)));
        o.set("rotation_weight", ch.rotation_weight);
        o.set("enable_ik", ch.enable_ik);
        o.set("ik_blend", ch.ik_blend);
        o.set("ik_pole_weight", ch.ik_pole_weight);
        o.set("pole_offset_local", float3_to_json(ch.pole_offset_local));
        o.set("floor_clamp", ch.floor_clamp);
        o.set("floor_height", ch.floor_height);
        o.set("ik_reach_scale", ch.ik_reach_scale);
        chs.push_back(std::move(o));
    }
    root.set("chains", std::move(chs));
    return root;
}

std::string format_stretarget(const RetargetProfile& profile) {
    return scene::dump_json(retarget_profile_to_json(profile), 2);
}

Result<RetargetProfile> parse_stretarget(std::string_view src) {
    StrictRetargetJsonParser parser(src);
    auto jres = parser.parse();
    if (!jres) {
        return std::unexpected(jres.error());
    }
    const scene::JsonValue& root = *jres;
    static constexpr std::array<std::string_view, 13> kRootKeys = {
        "version", "name", "src_root_bone", "dst_root_bone",
        "src_pelvis_bone", "dst_pelvis_bone", "height_scale_override",
        "stride_scale", "auto_align_bind_pose", "retarget_root_motion",
        "floor_height", "bone_maps", "chains"
    };
    if (auto st = check_allowed_keys(root, kRootKeys, "RetargetProfile"); !st) {
        return std::unexpected(st.error());
    }

    RetargetProfile prof{};
    if (const scene::JsonValue* jv = root.find("version")) {
        if (!jv->is_number() || !std::isfinite(jv->number_val) ||
            jv->number_val < 1.0 || jv->number_val > 4294967295.0 ||
            std::floor(jv->number_val) != jv->number_val) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'version' field"));
        }
        prof.version = static_cast<uint32_t>(jv->number_val);
    } else {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing required 'version' field"));
    }

    if (const scene::JsonValue* jn = root.find("name")) {
        if (!jn->is_string() || jn->string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'name' field"));
        }
        prof.name = jn->string_val;
    } else {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing required 'name' field"));
    }

    auto read_opt_str = [&](std::string_view key, std::string& dst) -> Status {
        if (const scene::JsonValue* j = root.find(key)) {
            if (!j->is_string()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    std::format("Field '{}' must be a string", key)));
            }
            dst = j->string_val;
        }
        return {};
    };
    if (auto st = read_opt_str("src_root_bone", prof.src_root_bone); !st) return std::unexpected(st.error());
    if (auto st = read_opt_str("dst_root_bone", prof.dst_root_bone); !st) return std::unexpected(st.error());
    if (auto st = read_opt_str("src_pelvis_bone", prof.src_pelvis_bone); !st) return std::unexpected(st.error());
    if (auto st = read_opt_str("dst_pelvis_bone", prof.dst_pelvis_bone); !st) return std::unexpected(st.error());

    if (const scene::JsonValue* j = root.find("height_scale_override")) {
        if (!read_json_float(j, prof.height_scale_override)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'height_scale_override'"));
        }
    }
    if (const scene::JsonValue* j = root.find("stride_scale")) {
        if (!read_json_float(j, prof.stride_scale)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'stride_scale'"));
        }
    }
    if (const scene::JsonValue* j = root.find("auto_align_bind_pose")) {
        if (!j->is_bool()) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'auto_align_bind_pose'"));
        prof.auto_align_bind_pose = j->bool_val;
    }
    if (const scene::JsonValue* j = root.find("retarget_root_motion")) {
        if (!j->is_bool()) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'retarget_root_motion'"));
        prof.retarget_root_motion = j->bool_val;
    }
    if (const scene::JsonValue* j = root.find("floor_height")) {
        if (!read_json_float(j, prof.floor_height)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'floor_height'"));
        }
    }

    if (const scene::JsonValue* jbms = root.find("bone_maps")) {
        if (!jbms->is_array() || jbms->array_val.size() > kMaxRetargetBoneMaps) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'bone_maps' array"));
        }
        static constexpr std::array<std::string_view, 4> kBmKeys = {
            "src_bone", "dst_bone", "translation_mode", "rotation_weight"
        };
        prof.bone_maps.reserve(jbms->array_val.size());
        for (const scene::JsonValue& elem : jbms->array_val) {
            if (auto st = check_allowed_keys(elem, kBmKeys, "RetargetBoneMapping"); !st) {
                return std::unexpected(st.error());
            }
            RetargetBoneMapping bm{};
            const scene::JsonValue* js = elem.find("src_bone");
            const scene::JsonValue* jd = elem.find("dst_bone");
            if (!js || !js->is_string() || !jd || !jd->is_string()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "RetargetBoneMapping requires string 'src_bone' and 'dst_bone'"));
            }
            bm.src_bone = js->string_val;
            bm.dst_bone = jd->string_val;
            if (const scene::JsonValue* jm = elem.find("translation_mode")) {
                if (!jm->is_string() || !parse_retarget_translation_mode(jm->string_val, bm.translation_mode)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'translation_mode'"));
                }
            }
            if (const scene::JsonValue* jw = elem.find("rotation_weight")) {
                if (!read_json_float(jw, bm.rotation_weight)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'rotation_weight'"));
                }
            }
            prof.bone_maps.push_back(std::move(bm));
        }
    }

    if (const scene::JsonValue* jchs = root.find("chains")) {
        if (!jchs->is_array() || jchs->array_val.size() > kMaxRetargetChains) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'chains' array"));
        }
        static constexpr std::array<std::string_view, 12> kChKeys = {
            "name", "src_bones", "dst_bones", "translation_mode", "rotation_weight",
            "enable_ik", "ik_blend", "ik_pole_weight", "pole_offset_local",
            "floor_clamp", "floor_height", "ik_reach_scale"
        };
        prof.chains.reserve(jchs->array_val.size());
        for (const scene::JsonValue& elem : jchs->array_val) {
            if (auto st = check_allowed_keys(elem, kChKeys, "RetargetChainMap"); !st) {
                return std::unexpected(st.error());
            }
            RetargetChainMap ch{};
            const scene::JsonValue* jn = elem.find("name");
            if (!jn || !jn->is_string()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "RetargetChainMap requires 'name'"));
            }
            ch.name = jn->string_val;
            if (!read_json_string_array(elem.find("src_bones"), ch.src_bones, kMaxRetargetChainJoints) ||
                !read_json_string_array(elem.find("dst_bones"), ch.dst_bones, kMaxRetargetChainJoints)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    std::format("Invalid src_bones/dst_bones in chain '{}'", ch.name)));
            }
            if (const scene::JsonValue* jm = elem.find("translation_mode")) {
                if (!jm->is_string() || !parse_retarget_translation_mode(jm->string_val, ch.translation_mode)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid chain 'translation_mode'"));
                }
            }
            if (const scene::JsonValue* j = elem.find("rotation_weight"); j && !read_json_float(j, ch.rotation_weight)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid chain 'rotation_weight'"));
            }
            if (const scene::JsonValue* j = elem.find("enable_ik")) {
                if (!j->is_bool()) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'enable_ik'"));
                ch.enable_ik = j->bool_val;
            }
            if (const scene::JsonValue* j = elem.find("ik_blend"); j && !read_json_float(j, ch.ik_blend)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'ik_blend'"));
            }
            if (const scene::JsonValue* j = elem.find("ik_pole_weight"); j && !read_json_float(j, ch.ik_pole_weight)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'ik_pole_weight'"));
            }
            if (const scene::JsonValue* j = elem.find("pole_offset_local"); j && !read_json_float3(j, ch.pole_offset_local)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'pole_offset_local'"));
            }
            if (const scene::JsonValue* j = elem.find("floor_clamp")) {
                if (!j->is_bool()) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'floor_clamp'"));
                ch.floor_clamp = j->bool_val;
            }
            if (const scene::JsonValue* j = elem.find("floor_height"); j && !read_json_float(j, ch.floor_height)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'floor_height'"));
            }
            if (const scene::JsonValue* j = elem.find("ik_reach_scale"); j && !read_json_float(j, ch.ik_reach_scale)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'ik_reach_scale'"));
            }
            prof.chains.push_back(std::move(ch));
        }
    }

    if (auto st = validate_retarget_profile(prof); !st) {
        return std::unexpected(st.error());
    }
    return prof;
}

Result<RetargetProfile> load_stretarget(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("Failed to open .stretarget file '{}'", path.string())));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parse_stretarget(ss.str());
}

Status save_stretarget(const std::filesystem::path& path, const RetargetProfile& profile) {
    if (auto st = validate_retarget_profile(profile); !st) {
        return st;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("Failed to write .stretarget file '{}'", path.string())));
    }
    const std::string text = format_stretarget(profile);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("I/O error writing .stretarget file '{}'", path.string())));
    }
    return {};
}

} // namespace stratum::animation
