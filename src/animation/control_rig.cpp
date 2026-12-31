#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <queue>
#include <sstream>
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

[[nodiscard]] Quat quat_from_to_unit(Vec3 from, Vec3 to, Vec3 hint_axis = Vec3::zero()) noexcept {
    const float d = std::clamp(dot(from, to), -1.0f, 1.0f);
    if (d >= 0.999999f) {
        return Quat::identity();
    }
    if (d <= -0.999999f) {
        Vec3 axis = hint_axis - from * dot(hint_axis, from);
        if (length_sq(axis) <= 1e-8f) {
            axis = orthogonal_unit(from);
        } else {
            axis = normalize(axis);
        }
        return Quat::from_axis_angle(axis, std::numbers::pi_v<float>).normalized();
    }
    const Vec3 c = cross(from, to);
    const float s = std::sqrt((1.0f + d) * 2.0f);
    const float inv_s = 1.0f / std::max(s, 1e-8f);
    return normalize_quat_safe(Quat(c.x * inv_s, c.y * inv_s, c.z * inv_s, s * 0.5f));
}

void apply_model_delta_rotation(const Skeleton& skel,
                                uint32_t joint_idx,
                                Quat delta_model_rot,
                                std::span<const Mat4> globals,
                                std::span<PoseTrs> local_pose) noexcept {
    const int32_t parent_idx = skel.joints[joint_idx].parent_index;
    const Quat parent_rot = (parent_idx >= 0 && static_cast<uint32_t>(parent_idx) < globals.size())
        ? mat4_to_rotation_quat(globals[static_cast<uint32_t>(parent_idx)])
        : Quat::identity();
    const Quat local_delta = normalize_quat_safe(parent_rot.conjugate() * delta_model_rot * parent_rot);
    local_pose[joint_idx].rotation =
        normalize_quat_safe(local_delta * normalize_quat_safe(local_pose[joint_idx].rotation));
}

[[nodiscard]] Vec3 constrain_direction_to_cone(Vec3 dir, Vec3 ref_dir, float max_cone_deg, bool& clamped) noexcept {
    if (!std::isfinite(max_cone_deg) || max_cone_deg >= 179.9f) {
        return dir;
    }
    if (max_cone_deg <= 0.0f) {
        if (dot(dir, ref_dir) < 0.999999f) {
            clamped = true;
        }
        return ref_dir;
    }
    const float max_rad = radians(max_cone_deg);
    const float cos_max = std::cos(max_rad);
    const float d = std::clamp(dot(dir, ref_dir), -1.0f, 1.0f);
    if (d >= cos_max) {
        return dir;
    }
    clamped = true;
    Vec3 perp = dir - ref_dir * d;
    if (length_sq(perp) <= 1e-10f) {
        perp = orthogonal_unit(ref_dir);
    } else {
        perp = normalize(perp);
    }
    return normalize_safe(ref_dir * cos_max + perp * std::sin(max_rad), ref_dir);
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

void mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (unsigned s = 0u; s < 64u; s += 8u) {
        mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

void mix_f32(uint64_t& h, float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) v = 0.0f;
    mix_u32(h, std::bit_cast<uint32_t>(v));
}

void mix_f3(uint64_t& h, Float3 v) noexcept {
    mix_f32(h, v.x);
    mix_f32(h, v.y);
    mix_f32(h, v.z);
}

void mix_str(uint64_t& h, std::string_view sv) noexcept {
    mix_u32(h, static_cast<uint32_t>(sv.size()));
    for (char c : sv) mix_u8(h, static_cast<uint8_t>(c));
}

// --- Strict JSON parser for .stcrig (rejects duplicate keys, unknown keys, non-finite numbers) ---

class StrictControlRigJsonParser {
public:
    static constexpr uint32_t kMaxDepth = 64u;

    explicit StrictControlRigJsonParser(std::string_view src) noexcept : src_(src) {}

    [[nodiscard]] Result<scene::JsonValue> parse() {
        skip_ws();
        auto val = parse_value();
        if (!val) return val;
        skip_ws();
        if (pos_ < src_.size()) {
            return fail("Unexpected trailing character");
        }
        return val;
    }

private:
    [[nodiscard]] char peek() const noexcept { return (pos_ < src_.size()) ? src_[pos_] : '\0'; }

    char advance() noexcept {
        const char c = src_[pos_++];
        if (c == '\n') { ++line_; col_ = 1u; }
        else { ++col_; }
        return c;
    }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') advance();
            else break;
        }
    }

    [[nodiscard]] std::unexpected<Error> fail(std::string_view msg) const {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format(".stcrig JSON error at line {}, col {}: {}", line_, col_, msg)));
    }

    [[nodiscard]] Result<scene::JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) return fail("Unexpected end of input");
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
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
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
        if (pos_ + 4u > src_.size()) return fail("Incomplete \\uXXXX escape");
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
        if (peek() != '"') return fail("Expected '\"'");
        advance();
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(peek());
            if (uc == '"') { advance(); return out; }
            if (uc < 0x20u) return fail("Unescaped control character in string");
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
                                advance(); advance();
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
                    default: return fail("Invalid escape character");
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
            if (pos_ < src_.size() && peek() >= '0' && peek() <= '9') return fail("Leading zeros not allowed");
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
        if (peek() == ']') { advance(); return arr; }
        while (true) {
            auto elem = parse_value();
            if (!elem) return elem;
            arr.array_val.push_back(std::move(*elem));
            skip_ws();
            if (pos_ >= src_.size()) return fail("Unterminated array");
            if (peek() == ']') { advance(); return arr; }
            if (peek() != ',') return fail("Expected ',' or ']'");
            advance();
        }
    }

    [[nodiscard]] Result<scene::JsonValue> parse_object() {
        if (depth_ >= kMaxDepth) return fail("Maximum JSON nesting depth exceeded");
        ++depth_;
        struct Guard { uint32_t& d; ~Guard() { --d; } } guard{depth_};
        advance();
        scene::JsonValue obj = scene::JsonValue::make_object();
        std::unordered_set<std::string> seen;
        skip_ws();
        if (peek() == '}') { advance(); return obj; }
        while (true) {
            skip_ws();
            if (peek() != '"') return fail("Expected string key");
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            if (!seen.insert(*key).second) return fail(std::format("Duplicate key '{}'", *key));
            skip_ws();
            if (peek() != ':') return fail("Expected ':'");
            advance();
            auto val = parse_value();
            if (!val) return val;
            obj.object_val.emplace_back(std::move(*key), std::move(*val));
            skip_ws();
            if (pos_ >= src_.size()) return fail("Unterminated object");
            if (peek() == '}') { advance(); return obj; }
            if (peek() != ',') return fail("Expected ',' or '}'");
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
            if (k == a) { ok = true; break; }
        }
        if (!ok) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Unknown key '{}' in {}", k, ctx)));
        }
    }
    return {};
}

[[nodiscard]] bool read_json_u32(const scene::JsonValue* v, uint32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val) ||
        v->number_val < 0.0 || v->number_val > 4294967295.0 ||
        std::floor(v->number_val) != v->number_val) {
        return false;
    }
    out = static_cast<uint32_t>(v->number_val);
    return true;
}

[[nodiscard]] bool read_json_f32(const scene::JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    if (v->number_val < -max_f || v->number_val > max_f) return false;
    const float f = static_cast<float>(v->number_val);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

[[nodiscard]] bool read_json_f3(const scene::JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (!read_json_f32(&v->array_val[0], x) ||
        !read_json_f32(&v->array_val[1], y) ||
        !read_json_f32(&v->array_val[2], z)) {
        return false;
    }
    out = Float3{x, y, z};
    return true;
}

[[nodiscard]] bool read_json_float_array(const scene::JsonValue* v,
                                         std::vector<float>& out,
                                         size_t max_count) {
    if (!v || !v->is_array() || v->array_val.size() > max_count) return false;
    out.clear();
    out.reserve(v->array_val.size());
    for (const scene::JsonValue& elem : v->array_val) {
        float f = 0.0f;
        if (!read_json_f32(&elem, f)) return false;
        out.push_back(f);
    }
    return true;
}

[[nodiscard]] bool read_json_string_array(const scene::JsonValue* v,
                                          std::vector<std::string>& out,
                                          size_t max_count) {
    if (!v || !v->is_array() || v->array_val.size() > max_count) return false;
    out.clear();
    out.reserve(v->array_val.size());
    for (const scene::JsonValue& elem : v->array_val) {
        if (!elem.is_string() || elem.string_val.empty()) return false;
        out.push_back(elem.string_val);
    }
    return true;
}

[[nodiscard]] scene::JsonValue f3_to_json(Float3 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    a.push_back(v.z);
    return a;
}

[[nodiscard]] scene::JsonValue str_vec_to_json(const std::vector<std::string>& vec) {
    scene::JsonValue a = scene::JsonValue::make_array();
    for (const std::string& s : vec) a.push_back(s);
    return a;
}

[[nodiscard]] scene::JsonValue float_vec_to_json(const std::vector<float>& vec) {
    scene::JsonValue a = scene::JsonValue::make_array();
    for (float f : vec) a.push_back(f);
    return a;
}

// --- Node Evaluators ---

[[nodiscard]] ControlRigNodeEvalResult eval_fabrik_node(const Skeleton& skel,
                                                        std::span<PoseTrs> local_pose,
                                                        const CompiledControlRigNode& cnode,
                                                        const ControlRigTargetOverride& ov,
                                                        const Mat4& inv_world) {
    ControlRigNodeEvalResult res{};
    res.node_id = cnode.desc.id;
    res.kind = ControlRigNodeKind::FabrikIK;

    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    const size_t chain_len = cnode.chain_joints.size();
    if (n_skel == 0u || chain_len < 2u) return res;

    const float weight = std::clamp(ov.has_weight ? ov.weight : cnode.desc.weight, 0.0f, 1.0f);
    Vec3 raw_target = Vec3(ov.has_target_pos ? ov.target_pos : cnode.desc.target_pos);
    if (!is_finite_vec3(raw_target)) return res;
    const Vec3 target_model = cnode.desc.target_in_world_space
        ? inv_world.transform_point(raw_target)
        : raw_target;
    if (!is_finite_vec3(target_model)) return res;

    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n_skel);
    compute_global_transforms(skel, local_pose, gspan);

    std::vector<Vec3> pts(chain_len);
    for (size_t i = 0u; i < chain_len; ++i) {
        if (cnode.chain_joints[i] >= n_skel) return res;
        pts[i] = mat4_translation(globals[cnode.chain_joints[i]]);
    }

    if (weight <= 1e-6f) {
        res.valid = true;
        res.solved_pos = pts.back().to_float3();
        res.final_error = length(pts.back() - target_model);
        res.converged = (res.final_error <= std::max(cnode.desc.tolerance, 1e-6f));
        return res;
    }

    std::vector<float> lengths(chain_len - 1u, 0.0f);
    float total_len = 0.0f;
    for (size_t i = 0u; i + 1u < chain_len; ++i) {
        lengths[i] = length(pts[i + 1u] - pts[i]);
        if (!std::isfinite(lengths[i]) || lengths[i] <= 1e-6f) {
            return res;
        }
        total_len += lengths[i];
    }

    std::vector<Quat> orig_rots(chain_len - 1u);
    for (size_t i = 0u; i + 1u < chain_len; ++i) {
        orig_rots[i] = normalize_quat_safe(local_pose[cnode.chain_joints[i]].rotation);
    }

    const Vec3 origin = pts[0u];
    Vec3 root_ref_dir = normalize_safe(pts[1u] - pts[0u], Vec3(0.0f, 1.0f, 0.0f));
    {
        const int32_t p_root = skel.joints[cnode.chain_joints[0u]].parent_index;
        if (p_root >= 0 && static_cast<uint32_t>(p_root) < n_skel) {
            const Vec3 from_parent = origin - mat4_translation(globals[static_cast<uint32_t>(p_root)]);
            if (length_sq(from_parent) > 1e-8f) {
                root_ref_dir = normalize(from_parent);
            }
        }
    }

    // Smooth unreachable target clamping
    const Vec3 to_target = target_model - origin;
    const float dist_raw = length(to_target);
    const float max_reach = total_len * std::clamp(cnode.desc.max_extension_ratio, 0.5f, 0.9999f);
    Vec3 effective_target = target_model;
    if (dist_raw > max_reach && dist_raw > 1e-6f) {
        effective_target = origin + (to_target * (1.0f / dist_raw)) * max_reach;
        res.clamped = true;
    }

    // Pole vector plane guidance (projects mid-chain gently toward pole plane)
    const bool has_pole = cnode.desc.use_pole_vector || ov.has_pole_vector;
    Vec3 pole_perp = Vec3::zero();
    if (has_pole) {
        const Vec3 raw_pole = Vec3(ov.has_pole_vector ? ov.pole_vector : cnode.desc.pole_vector);
        if (is_finite_vec3(raw_pole)) {
            const Vec3 pole_model = cnode.desc.target_in_world_space
                ? inv_world.transform_point(raw_pole)
                : raw_pole;
            const Vec3 tdir = normalize_safe(effective_target - origin, root_ref_dir);
            const Vec3 pv = pole_model - origin;
            const Vec3 p_proj = pv - tdir * dot(pv, tdir);
            if (length_sq(p_proj) > 1e-8f) {
                pole_perp = normalize(p_proj);
            }
        }
    }

    auto swing_limit_for = [&](size_t idx) noexcept -> float {
        if (!cnode.desc.max_swing_angles_deg.empty()) {
            return (idx < cnode.desc.max_swing_angles_deg.size())
                ? cnode.desc.max_swing_angles_deg[idx]
                : 180.0f;
        }
        return cnode.desc.default_max_swing_deg;
    };

    const float tol = std::max(cnode.desc.tolerance, 1e-6f);
    const uint32_t max_iters = std::clamp(cnode.desc.max_iterations, 1u, 128u);

    // Collinear perturbation (directed toward pole if available!)
    {
        const Vec3 tdir = normalize_safe(effective_target - origin, root_ref_dir);
        bool all_collinear = true;
        for (size_t i = 1u; i + 1u < chain_len; ++i) {
            const Vec3 off = (pts[i] - origin) - tdir * dot(pts[i] - origin, tdir);
            if (length_sq(off) > 1e-6f) {
                all_collinear = false;
                break;
            }
        }
        if (all_collinear && chain_len >= 3u) {
            const Vec3 bend_dir = (length_sq(pole_perp) > 1e-6f) ? pole_perp : orthogonal_unit(tdir);
            pts[1u] = pts[1u] + bend_dir * (lengths[0u] * 0.05f);
        }
    }

    uint32_t iter = 0u;
    for (; iter < max_iters; ++iter) {
        // Optional pole-plane nudge for intermediate joints so chain bends consistently toward pole
        if (length_sq(pole_perp) > 1e-6f && chain_len >= 3u && iter < 4u) {
            const Vec3 tdir = normalize_safe(effective_target - origin, root_ref_dir);
            for (size_t i = 1u; i + 1u < chain_len; ++i) {
                const Vec3 rel = pts[i] - origin;
                const float along = dot(rel, tdir);
                const Vec3 off = rel - tdir * along;
                const float off_len = length(off);
                if (off_len > 1e-5f && dot(off, pole_perp) < 0.0f) {
                    pts[i] = origin + tdir * along + pole_perp * off_len;
                }
            }
        }

        // Backward pass (effector -> root)
        pts.back() = effective_target;
        for (size_t k = chain_len - 1u; k-- > 0u;) {
            const Vec3 dir = normalize_safe(pts[k] - pts[k + 1u], -root_ref_dir);
            pts[k] = pts[k + 1u] + dir * lengths[k];
        }

        // Forward pass (root -> effector) with per-bone angular swing limits
        pts[0u] = origin;
        for (size_t i = 0u; i + 1u < chain_len; ++i) {
            const Vec3 ref_dir = (i == 0u)
                ? root_ref_dir
                : normalize_safe(pts[i] - pts[i - 1u], root_ref_dir);
            Vec3 dir = normalize_safe(pts[i + 1u] - pts[i], ref_dir);
            bool cone_clamped = false;
            dir = constrain_direction_to_cone(dir, ref_dir, swing_limit_for(i), cone_clamped);
            if (cone_clamped) res.clamped = true;
            pts[i + 1u] = pts[i] + dir * lengths[i];
        }

        if (length(pts.back() - effective_target) <= tol) {
            res.converged = true;
            ++iter;
            break;
        }
    }

    // Writeback local joint rotations top-down
    for (size_t i = 0u; i + 1u < chain_len; ++i) {
        compute_global_transforms(skel, local_pose, gspan);
        const uint32_t ji = cnode.chain_joints[i];
        const uint32_t jnext = cnode.chain_joints[i + 1u];
        const Vec3 cur_dir = normalize_safe(mat4_translation(globals[jnext]) - mat4_translation(globals[ji]), root_ref_dir);
        const Vec3 dst_dir = normalize_safe(pts[i + 1u] - pts[i], cur_dir);
        const Quat dq = quat_from_to_unit(cur_dir, dst_dir, pole_perp);
        apply_model_delta_rotation(skel, ji, dq, gspan, local_pose);
    }

    if (weight < 0.9999f) {
        for (size_t i = 0u; i + 1u < chain_len; ++i) {
            const uint32_t ji = cnode.chain_joints[i];
            local_pose[ji].rotation =
                normalize_quat_safe(Quat::slerp(orig_rots[i], normalize_quat_safe(local_pose[ji].rotation), weight));
        }
    }

    compute_global_transforms(skel, local_pose, gspan);
    const Vec3 solved = mat4_translation(globals[cnode.chain_joints.back()]);
    res.valid = true;
    res.iterations = iter;
    res.solved_pos = solved.to_float3();
    res.final_error = length(solved - target_model);
    if (length(solved - effective_target) <= tol) {
        res.converged = true;
    }
    return res;
}

[[nodiscard]] ControlRigNodeEvalResult eval_two_bone_node(const Skeleton& skel,
                                                          std::span<PoseTrs> local_pose,
                                                          const CompiledControlRigNode& cnode,
                                                          const ControlRigTargetOverride& ov,
                                                          const Mat4& inv_world) {
    ControlRigNodeEvalResult res{};
    res.node_id = cnode.desc.id;
    res.kind = ControlRigNodeKind::TwoBoneIK;

    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (n_skel == 0u ||
        cnode.root_joint >= n_skel || cnode.mid_joint >= n_skel || cnode.end_joint >= n_skel) {
        return res;
    }

    const float weight = std::clamp(ov.has_weight ? ov.weight : cnode.desc.weight, 0.0f, 1.0f);
    const Vec3 raw_target = Vec3(ov.has_target_pos ? ov.target_pos : cnode.desc.target_pos);
    if (!is_finite_vec3(raw_target)) return res;
    const Vec3 target_model = cnode.desc.target_in_world_space
        ? inv_world.transform_point(raw_target)
        : raw_target;
    if (!is_finite_vec3(target_model)) return res;

    Vec3 pole_model = Vec3(ov.has_pole_vector ? ov.pole_vector : cnode.desc.pole_vector);
    if (cnode.desc.target_in_world_space && is_finite_vec3(pole_model)) {
        pole_model = inv_world.transform_point(pole_model);
    }

    // Apply C1 smooth soft-extension anti-pop distance compression before analytical 2-bone solve
    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n_skel);
    compute_global_transforms(skel, local_pose, gspan);
    const Vec3 p_root = mat4_translation(globals[cnode.root_joint]);
    const Vec3 p_mid = mat4_translation(globals[cnode.mid_joint]);
    const Vec3 p_end = mat4_translation(globals[cnode.end_joint]);
    const float L1 = length(p_mid - p_root);
    const float L2 = length(p_end - p_mid);
    if (L1 <= 1e-6f || L2 <= 1e-6f) return res;

    const float ext_max_ratio = std::clamp(cnode.desc.max_extension_ratio, 0.5f, 0.9999f);
    const float ext_soft_ratio = std::clamp(cnode.desc.soft_extension_start, 0.5f, ext_max_ratio);
    const float d_max = (L1 + L2) * ext_max_ratio;
    const float d_soft = (L1 + L2) * ext_soft_ratio;

    Vec3 effective_target = target_model;
    const Vec3 to_t = target_model - p_root;
    const float d_raw = length(to_t);
    bool soft_clamped = false;
    if (d_raw > d_soft && d_max > d_soft + 1e-5f && d_raw > 1e-6f) {
        const float span = d_max - d_soft;
        const float excess = d_raw - d_soft;
        const float d_smooth = d_soft + span * (1.0f - std::exp(-excess / span));
        effective_target = p_root + (to_t * (1.0f / d_raw)) * d_smooth;
        soft_clamped = (d_raw > d_max);
    }

    TwoBoneIkParams ikp{};
    ikp.root_joint = cnode.root_joint;
    ikp.mid_joint = cnode.mid_joint;
    ikp.end_joint = cnode.end_joint;
    ikp.target_pos = effective_target;
    ikp.pole_target = pole_model;
    ikp.use_pole_target = cnode.desc.use_pole_vector || ov.has_pole_vector;
    ikp.weight = weight;
    ikp.max_extension_ratio = ext_max_ratio;

    const TwoBoneIkResult ikr = solve_two_bone_ik(skel, local_pose, ikp);
    res.valid = ikr.valid;
    res.clamped = ikr.clamped || soft_clamped;
    res.solved_pos = ikr.end_pos.to_float3();
    res.final_error = length(ikr.end_pos - target_model);
    res.converged = ikr.valid && (length(ikr.end_pos - effective_target) <= 1e-3f);
    res.iterations = 1u;
    return res;
}

[[nodiscard]] ControlRigNodeEvalResult eval_aim_node(const Skeleton& skel,
                                                     std::span<PoseTrs> local_pose,
                                                     const CompiledControlRigNode& cnode,
                                                     const ControlRigTargetOverride& ov,
                                                     ControlRigAimState& aim_state,
                                                     float dt,
                                                     const Mat4& inv_world) {
    ControlRigNodeEvalResult res{};
    res.node_id = cnode.desc.id;
    res.kind = ControlRigNodeKind::AimLookAt;

    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    const size_t chain_len = cnode.chain_joints.size();
    if (n_skel == 0u || chain_len == 0u) return res;

    const float weight = std::clamp(ov.has_weight ? ov.weight : cnode.desc.weight, 0.0f, 1.0f);
    const Vec3 raw_target = Vec3(ov.has_target_pos ? ov.target_pos : cnode.desc.target_pos);
    if (!is_finite_vec3(raw_target)) return res;
    const Vec3 target_model = cnode.desc.target_in_world_space
        ? inv_world.transform_point(raw_target)
        : raw_target;
    if (!is_finite_vec3(target_model)) return res;

    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n_skel);
    compute_global_transforms(skel, local_pose, gspan);

    const uint32_t tip_j = cnode.chain_joints.back();
    if (tip_j >= n_skel) return res;

    const Vec3 aim_local = normalize_safe(Vec3(cnode.desc.aim_axis), Vec3(0.0f, 0.0f, 1.0f));
    const Vec3 up_local = normalize_safe(Vec3(cnode.desc.up_axis), Vec3(0.0f, 1.0f, 0.0f));
    const Vec3 tip_pos = mat4_translation(globals[tip_j]);
    const Quat tip_rot = mat4_to_rotation_quat(globals[tip_j]);

    const Vec3 cur_fwd = normalize_safe(tip_rot.rotate(aim_local), Vec3(0.0f, 0.0f, 1.0f));
    const Vec3 cur_up = normalize_safe(tip_rot.rotate(up_local), Vec3(0.0f, 1.0f, 0.0f));
    const Vec3 cur_right = normalize_safe(cross(cur_up, cur_fwd), orthogonal_unit(cur_fwd));
    const Vec3 ortho_up = normalize_safe(cross(cur_fwd, cur_right), cur_up);

    const Vec3 to_t = target_model - tip_pos;
    if (length_sq(to_t) <= 1e-10f) {
        res.valid = true;
        res.converged = true;
        res.solved_pos = tip_pos.to_float3();
        return res;
    }
    const Vec3 desired_dir = normalize(to_t);

    const float fwd_comp = dot(desired_dir, cur_fwd);
    const float right_comp = dot(desired_dir, cur_right);
    const float up_comp = dot(desired_dir, ortho_up);

    // Full [-pi, +pi] horizontal yaw handles 180-deg directly-behind targets and max_yaw_deg > 90 smoothly
    const float horiz = std::sqrt(fwd_comp * fwd_comp + right_comp * right_comp);
    const float raw_yaw = (horiz > 1e-6f) ? std::atan2(right_comp, fwd_comp) : 0.0f;
    const float raw_pitch = std::atan2(up_comp, std::max(horiz, 1e-5f));

    const float max_yaw_rad = radians(std::clamp(cnode.desc.max_yaw_deg, 0.0f, 175.0f));
    const float max_pitch_rad = radians(std::clamp(cnode.desc.max_pitch_deg, 0.0f, 89.0f));

    const float target_yaw = std::clamp(raw_yaw, -max_yaw_rad, max_yaw_rad);
    const float target_pitch = std::clamp(raw_pitch, -max_pitch_rad, max_pitch_rad);
    res.clamped = (std::abs(raw_yaw) > max_yaw_rad + 1e-5f) || (std::abs(raw_pitch) > max_pitch_rad + 1e-5f);

    // Sanitize corrupt/non-finite restored aim state before smoothing
    if (!std::isfinite(aim_state.current_yaw_rad) || !std::isfinite(aim_state.current_pitch_rad)) {
        aim_state.initialized = false;
        aim_state.current_yaw_rad = 0.0f;
        aim_state.current_pitch_rad = 0.0f;
    }

    // Deterministic smoothing (when dt == 0.0f: if already initialized, apply stored angles idempotently;
    // if uninitialized with smoothing enabled, defer initialization until the first fixed tick dt > 0
    // so 30/60/120/240 FPS render-frame refreshes before tick 1 never diverge!).
    if (!aim_state.initialized) {
        if (cnode.desc.half_life_sec <= 1e-5f || (dt > 0.0f && std::isfinite(dt))) {
            aim_state.current_yaw_rad = target_yaw;
            aim_state.current_pitch_rad = target_pitch;
            aim_state.initialized = true;
        }
    } else if (cnode.desc.half_life_sec <= 1e-5f) {
        aim_state.current_yaw_rad = target_yaw;
        aim_state.current_pitch_rad = target_pitch;
    } else if (dt > 0.0f && std::isfinite(dt)) {
        const float safe_dt = std::min(dt, 0.25f);
        const float alpha = 1.0f - std::exp(-0.69314718f * safe_dt / cnode.desc.half_life_sec);
        aim_state.current_yaw_rad += (target_yaw - aim_state.current_yaw_rad) * alpha;
        aim_state.current_pitch_rad += (target_pitch - aim_state.current_pitch_rad) * alpha;
    }

    // Normalize per-bone distribution weights
    std::vector<float> bweights(chain_len, 1.0f / static_cast<float>(chain_len));
    if (!cnode.desc.bone_weights.empty()) {
        float wsum = 0.0f;
        for (size_t i = 0u; i < chain_len; ++i) {
            const float w = (i < cnode.desc.bone_weights.size()) ? std::max(0.0f, cnode.desc.bone_weights[i]) : 0.0f;
            bweights[i] = w;
            wsum += w;
        }
        if (wsum > 1e-6f) {
            for (float& w : bweights) w /= wsum;
        } else {
            for (float& w : bweights) w = 1.0f / static_cast<float>(chain_len);
        }
    }

    const float applied_yaw = aim_state.current_yaw_rad * weight;
    const float applied_pitch = aim_state.current_pitch_rad * weight;

    for (size_t i = 0u; i < chain_len; ++i) {
        const uint32_t j = cnode.chain_joints[i];
        if (j >= n_skel) continue;
        compute_global_transforms(skel, local_pose, gspan);
        const float bw = bweights[i];
        if (bw <= 1e-6f) continue;
        const Quat dq_yaw = Quat::from_axis_angle(ortho_up, applied_yaw * bw);
        const Quat dq_pitch = Quat::from_axis_angle(cur_right, -applied_pitch * bw);
        const Quat delta_m = normalize_quat_safe(dq_yaw * dq_pitch);
        apply_model_delta_rotation(skel, j, delta_m, gspan, local_pose);
    }

    compute_global_transforms(skel, local_pose, gspan);
    const Vec3 final_fwd = normalize_safe(mat4_to_rotation_quat(globals[tip_j]).rotate(aim_local), cur_fwd);
    res.valid = true;
    res.converged = true;
    res.solved_pos = mat4_translation(globals[tip_j]).to_float3();
    res.final_error = std::acos(std::clamp(dot(final_fwd, desired_dir), -1.0f, 1.0f));
    res.metric = degrees(applied_yaw);
    return res;
}

[[nodiscard]] ControlRigNodeEvalResult eval_spring_node(const Skeleton& skel,
                                                        std::span<PoseTrs> local_pose,
                                                        const CompiledControlRigNode& cnode,
                                                        const ControlRigTargetOverride& ov,
                                                        ControlRigSpringBoneState& st,
                                                        float dt,
                                                        const Mat4& entity_world,
                                                        const Mat4& inv_world) {
    ControlRigNodeEvalResult res{};
    res.node_id = cnode.desc.id;
    res.kind = ControlRigNodeKind::SpringSecondary;

    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (n_skel == 0u || cnode.source_joint >= n_skel) return res;

    const float weight = std::clamp(ov.has_weight ? ov.weight : cnode.desc.weight, 0.0f, 1.0f);
    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n_skel);
    compute_global_transforms(skel, local_pose, gspan);

    const uint32_t j = cnode.source_joint;
    const Vec3 anchor_model = mat4_translation(globals[j]);
    const Quat bone_rot_model = mat4_to_rotation_quat(globals[j]);
    const float L = std::max(cnode.resolved_bone_length, 1e-3f);
    const Vec3 rest_dir_model = normalize_safe(
        bone_rot_model.rotate(Vec3(cnode.resolved_bone_axis)), Vec3(0.0f, -1.0f, 0.0f));
    const Vec3 rest_tip_model = anchor_model + rest_dir_model * L;

    const bool use_world = cnode.desc.simulate_in_world_space;
    const Vec3 anchor_sim = use_world ? entity_world.transform_point(anchor_model) : anchor_model;
    const Vec3 rest_tip_sim = use_world ? entity_world.transform_point(rest_tip_model) : rest_tip_model;
    const Vec3 rest_dir_sim = normalize_safe(rest_tip_sim - anchor_sim, rest_dir_model);
    const float L_sim = std::max(length(rest_tip_sim - anchor_sim), 1e-3f);

    const bool state_corrupt = !is_finite_f3(st.tip_pos) || !is_finite_f3(st.tip_vel) || !is_finite_f3(st.last_anchor_pos);
    if (!st.initialized || state_corrupt) {
        if (dt <= 0.0f || !std::isfinite(dt)) {
            // Defer cold initialization until first positive fixed tick so 30/60/120/240 FPS
            // pre-tick-1 render refreshes stay 100% bit-exact!
            res.valid = true;
            res.converged = true;
            res.solved_pos = rest_tip_sim.to_float3();
            res.final_error = 0.0f;
            res.metric = 0.0f;
            return res;
        }
        st.node_id = cnode.desc.id;
        st.initialized = true;
        st.tip_pos = rest_tip_sim.to_float3();
        st.tip_vel = Float3{0.0f, 0.0f, 0.0f};
        st.last_anchor_pos = anchor_sim.to_float3();
        st.accum_ticks = 0ULL;
        st.step_count = 0ULL;
    }
    if (dt > 0.0f && std::isfinite(dt)) {
        const float jump_dist = length(anchor_sim - Vec3(st.last_anchor_pos));
        if (!std::isfinite(jump_dist) || jump_dist > std::max(cnode.desc.teleport_threshold, 0.1f)) {
            // Teleport guard: snap cleanly to rest pose with zero velocity (zero blow-up!)
            st.tip_pos = rest_tip_sim.to_float3();
            st.tip_vel = Float3{0.0f, 0.0f, 0.0f};
            st.last_anchor_pos = anchor_sim.to_float3();
            st.accum_ticks = 0ULL;
            res.clamped = true;
        } else {
            const float dt_cap = std::clamp(cnode.desc.max_dt_clamp, 1e-3f, 0.5f);
            const float clamped_dt = std::min(dt, dt_cap);
            if (dt > dt_cap) res.clamped = true;

            const uint64_t add_ticks = static_cast<uint64_t>(
                std::llround(static_cast<double>(clamped_dt) * static_cast<double>(kControlRigTicksPerSec)));
            if (st.accum_ticks > kMaxControlRigAccumTicks) {
                st.accum_ticks = 0ULL;
            }
            st.accum_ticks += add_ticks;

            const uint64_t step_ticks = std::max<uint64_t>(1ULL, cnode.fixed_step_ticks);
            const float h = static_cast<float>(
                static_cast<double>(step_ticks) / static_cast<double>(kControlRigTicksPerSec));
            // Stability-bounded stiffness & exponential damping (unconditionally stable for any config!)
            const float stiffness = std::clamp(cnode.desc.stiffness, 0.0f, 0.5f / std::max(h * h, 1e-6f));
            const float damping = std::clamp(cnode.desc.damping, 0.0f, 200.0f);
            const float damp_factor = std::exp(-damping * h);
            const Vec3 gravity = is_finite_f3(cnode.desc.gravity) ? Vec3(cnode.desc.gravity) : Vec3::zero();
            const float max_vel = 40.0f * std::max(L_sim, 0.25f);

            Vec3 tip = Vec3(st.tip_pos);
            Vec3 vel = Vec3(st.tip_vel);

            constexpr uint32_t kMaxSubstepsPerEval = 64u;
            uint32_t substeps = 0u;
            while (st.accum_ticks >= step_ticks && substeps < kMaxSubstepsPerEval) {
                st.accum_ticks -= step_ticks;
                const Vec3 acc = (rest_tip_sim - tip) * stiffness + gravity;
                vel = (vel + acc * h) * damp_factor;
                const float vlen = length(vel);
                if (!std::isfinite(vlen)) {
                    vel = Vec3::zero();
                } else if (vlen > max_vel) {
                    vel = vel * (max_vel / vlen);
                }

                tip = tip + vel * h;

                // Length constraint onto sphere of radius L_sim around anchor_sim
                Vec3 dir = normalize_safe(tip - anchor_sim, rest_dir_sim);
                bool cone_hit = false;
                dir = constrain_direction_to_cone(dir, rest_dir_sim, cnode.desc.max_angle_deg, cone_hit);
                if (cone_hit) res.clamped = true;
                tip = anchor_sim + dir * L_sim;

                // Project out radial velocity (preserve tangential swing, zero radial drift)
                vel = vel - dir * dot(vel, dir);
                if (cone_hit) {
                    // Dampen outward component at cone wall so it never chatters
                    vel = vel * 0.5f;
                }

                ++st.step_count;
                ++substeps;
            }
            if (st.accum_ticks >= step_ticks * kMaxSubstepsPerEval) {
                st.accum_ticks = 0ULL;
            }

            st.tip_pos = tip.to_float3();
            st.tip_vel = vel.to_float3();
            st.last_anchor_pos = anchor_sim.to_float3();
            res.iterations = substeps;
        }
    }

    // Apply current tip direction to local_pose (idempotent when dt == 0.0f!)
    const Vec3 tip_model = use_world ? inv_world.transform_point(Vec3(st.tip_pos)) : Vec3(st.tip_pos);
    const Vec3 solved_dir_model = normalize_safe(tip_model - anchor_model, rest_dir_model);
    if (weight > 1e-6f) {
        const Quat orig_local = normalize_quat_safe(local_pose[j].rotation);
        const Quat dq = quat_from_to_unit(rest_dir_model, solved_dir_model);
        apply_model_delta_rotation(skel, j, dq, gspan, local_pose);
        if (weight < 0.9999f) {
            local_pose[j].rotation =
                normalize_quat_safe(Quat::slerp(orig_local, normalize_quat_safe(local_pose[j].rotation), weight));
        }
    }

    const float angle_deg = degrees(std::acos(std::clamp(dot(rest_dir_model, solved_dir_model), -1.0f, 1.0f)));
    res.valid = true;
    res.converged = true;
    res.solved_pos = st.tip_pos;
    res.final_error = 0.0f;
    res.metric = angle_deg;
    return res;
}

[[nodiscard]] ControlRigNodeEvalResult eval_floor_contact_node(const Skeleton& skel,
                                                               std::span<PoseTrs> local_pose,
                                                               const CompiledControlRigNode& cnode,
                                                               const ControlRigTargetOverride& ov,
                                                               const Mat4& entity_world,
                                                               const Mat4& inv_world) {
    ControlRigNodeEvalResult res{};
    res.node_id = cnode.desc.id;
    res.kind = ControlRigNodeKind::FloorContactLock;

    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (n_skel == 0u || cnode.end_joint >= n_skel) return res;

    const float weight = std::clamp(ov.has_weight ? ov.weight : cnode.desc.weight, 0.0f, 1.0f);
    const float floor_h = ov.has_floor_height ? ov.floor_height : cnode.desc.floor_height;
    if (!std::isfinite(floor_h)) return res;

    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n_skel);
    compute_global_transforms(skel, local_pose, gspan);

    const Vec3 end_model = mat4_translation(globals[cnode.end_joint]);
    const Vec3 end_eval = cnode.desc.floor_in_world_space
        ? entity_world.transform_point(end_model)
        : end_model;

    const Vec3 plane_n = normalize_safe(Vec3(cnode.desc.plane_normal), Vec3(0.0f, 1.0f, 0.0f));
    const float target_plane_d = floor_h + cnode.desc.foot_height_offset;
    const float signed_height = dot(end_eval, plane_n) - target_plane_d;

    const float thresh = std::max(cnode.desc.lock_threshold, 1e-4f);
    float lock_blend = 0.0f;
    if (signed_height <= 0.0f) {
        lock_blend = 1.0f;
    } else if (signed_height < thresh) {
        const float u = 1.0f - (signed_height / thresh);
        lock_blend = u * u * (3.0f - 2.0f * u); // smoothstep C1 blend
    }
    const float eff_w = weight * lock_blend;

    if (eff_w <= 1e-6f) {
        res.valid = true;
        res.converged = true;
        res.solved_pos = end_eval.to_float3();
        res.metric = 0.0f;
        return res;
    }

    const Vec3 pinned_eval = end_eval - plane_n * signed_height;
    const Vec3 desired_eval = lerp(end_eval, pinned_eval, eff_w);
    const Vec3 desired_model = cnode.desc.floor_in_world_space
        ? inv_world.transform_point(desired_eval)
        : desired_eval;
    if (!is_finite_vec3(desired_model)) return res;

    if (cnode.root_joint < n_skel && cnode.mid_joint < n_skel &&
        cnode.root_joint != cnode.mid_joint && cnode.mid_joint != cnode.end_joint &&
        cnode.root_joint != cnode.end_joint) {
        TwoBoneIkParams ikp{};
        ikp.root_joint = cnode.root_joint;
        ikp.mid_joint = cnode.mid_joint;
        ikp.end_joint = cnode.end_joint;
        ikp.target_pos = desired_model;
        ikp.pole_target = Vec3(ov.has_pole_vector ? ov.pole_vector : cnode.desc.pole_vector);
        ikp.use_pole_target = cnode.desc.use_pole_vector || ov.has_pole_vector;
        ikp.weight = 1.0f;
        ikp.max_extension_ratio = 0.999f;
        const TwoBoneIkResult ikr = solve_two_bone_ik(skel, local_pose, ikp);
        res.valid = ikr.valid;
        res.clamped = ikr.clamped;
        const Vec3 final_eval = cnode.desc.floor_in_world_space
            ? entity_world.transform_point(ikr.end_pos)
            : ikr.end_pos;
        res.solved_pos = final_eval.to_float3();
        res.final_error = std::abs(dot(final_eval, plane_n) - target_plane_d);
        res.converged = ikr.valid && (res.final_error <= 2e-3f);
    } else {
        // Direct position clamp for single-joint effector
        const int32_t p_idx = skel.joints[cnode.end_joint].parent_index;
        const Vec3 local_p = (p_idx >= 0 && static_cast<uint32_t>(p_idx) < n_skel)
            ? globals[static_cast<uint32_t>(p_idx)].inverse().transform_point(desired_model)
            : desired_model;
        if (is_finite_vec3(local_p)) {
            local_pose[cnode.end_joint].position = local_p.to_float3();
        }
        res.valid = true;
        res.converged = true;
        res.solved_pos = desired_eval.to_float3();
        res.final_error = 0.0f;
    }

    res.metric = eff_w;
    return res;
}

[[nodiscard]] ControlRigNodeEvalResult eval_twist_node(const Skeleton& skel,
                                                       std::span<PoseTrs> local_pose,
                                                       const CompiledControlRigNode& cnode,
                                                       const ControlRigTargetOverride& ov) {
    ControlRigNodeEvalResult res{};
    res.node_id = cnode.desc.id;
    res.kind = ControlRigNodeKind::TwistDistribution;

    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (n_skel == 0u || cnode.source_joint >= n_skel || cnode.chain_joints.empty()) return res;

    const float weight = std::clamp(ov.has_weight ? ov.weight : cnode.desc.weight, 0.0f, 1.0f);
    const Vec3 axis = normalize_safe(Vec3(cnode.desc.twist_axis), Vec3(1.0f, 0.0f, 0.0f));

    // Extract twist angle of source_joint relative to its rest local rotation via swing-twist decomposition
    const Quat rest_q = normalize_quat_safe(skel.joints[cnode.source_joint].rest_rot);
    const Quat anim_q = normalize_quat_safe(local_pose[cnode.source_joint].rotation);
    const Quat rel_q = normalize_quat_safe(rest_q.conjugate() * anim_q);

    const Vec3 qv(rel_q.x, rel_q.y, rel_q.z);
    const float proj = dot(qv, axis);
    Quat twist_q(axis.x * proj, axis.y * proj, axis.z * proj, rel_q.w);
    const float t_len2 = twist_q.x * twist_q.x + twist_q.y * twist_q.y +
                         twist_q.z * twist_q.z + twist_q.w * twist_q.w;
    float twist_angle_rad = 0.0f;
    if (t_len2 > 1e-12f) {
        const float inv = 1.0f / std::sqrt(t_len2);
        twist_q = Quat(twist_q.x * inv, twist_q.y * inv, twist_q.z * inv, twist_q.w * inv);
        if (twist_q.w < 0.0f) {
            twist_q = Quat(-twist_q.x, -twist_q.y, -twist_q.z, -twist_q.w);
        }
        const float s = dot(Vec3(twist_q.x, twist_q.y, twist_q.z), axis);
        twist_angle_rad = 2.0f * std::atan2(s, std::clamp(twist_q.w, -1.0f, 1.0f));
    }

    const Vec3 pos_driver = is_finite_f3(cnode.desc.driven_pos_per_rad)
        ? Vec3(cnode.desc.driven_pos_per_rad)
        : Vec3::zero();
    const Vec3 scl_driver = is_finite_f3(cnode.desc.driven_scale_per_rad)
        ? Vec3(cnode.desc.driven_scale_per_rad)
        : Vec3::zero();

    for (size_t i = 0u; i < cnode.chain_joints.size(); ++i) {
        const uint32_t dj = cnode.chain_joints[i];
        if (dj >= n_skel) continue;
        const float tw = (i < cnode.desc.twist_weights.size())
            ? cnode.desc.twist_weights[i]
            : (1.0f / static_cast<float>(cnode.chain_joints.size()));
        const float ang = twist_angle_rad * tw * weight;
        const Quat dq = Quat::from_axis_angle(axis, ang);
        if (cnode.desc.additive_twist) {
            local_pose[dj].rotation = normalize_quat_safe(normalize_quat_safe(local_pose[dj].rotation) * dq);
        } else {
            local_pose[dj].rotation = normalize_quat_safe(normalize_quat_safe(skel.joints[dj].rest_rot) * dq);
        }
        if (length_sq(pos_driver) > 1e-12f) {
            const Vec3 dp = pos_driver * ang;
            local_pose[dj].position = (Vec3(local_pose[dj].position) + dp).to_float3();
        }
        if (length_sq(scl_driver) > 1e-12f) {
            const Vec3 ds = scl_driver * std::abs(ang);
            Vec3 ns = Vec3(local_pose[dj].scale) + ds;
            ns = Vec3(std::max(0.05f, ns.x), std::max(0.05f, ns.y), std::max(0.05f, ns.z));
            local_pose[dj].scale = ns.to_float3();
        }
    }

    res.valid = true;
    res.converged = true;
    res.metric = degrees(twist_angle_rad * weight);
    return res;
}

} // namespace

// --- ControlRigRuntimeState ---

uint64_t ControlRigRuntimeState::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u64(h, graph_hash);
    mix_u8(h, enabled ? 1u : 0u);
    mix_u32(h, static_cast<uint32_t>(springs.size()));
    for (const ControlRigSpringBoneState& s : springs) {
        mix_u32(h, s.node_id);
        mix_u8(h, s.initialized ? 1u : 0u);
        mix_f3(h, s.tip_pos);
        mix_f3(h, s.tip_vel);
        mix_f3(h, s.last_anchor_pos);
        mix_u64(h, s.accum_ticks);
        mix_u64(h, s.step_count);
    }
    mix_u32(h, static_cast<uint32_t>(aims.size()));
    for (const ControlRigAimState& a : aims) {
        mix_u32(h, a.node_id);
        mix_u8(h, a.initialized ? 1u : 0u);
        mix_f32(h, a.current_yaw_rad);
        mix_f32(h, a.current_pitch_rad);
    }
    mix_u32(h, static_cast<uint32_t>(overrides.size()));
    for (const ControlRigTargetOverride& ov : overrides) {
        mix_u32(h, ov.node_id);
        mix_u8(h, ov.has_target_pos ? 1u : 0u);
        if (ov.has_target_pos) mix_f3(h, ov.target_pos);
        mix_u8(h, ov.has_pole_vector ? 1u : 0u);
        if (ov.has_pole_vector) mix_f3(h, ov.pole_vector);
        mix_u8(h, ov.has_weight ? 1u : 0u);
        if (ov.has_weight) mix_f32(h, ov.weight);
        mix_u8(h, ov.has_floor_height ? 1u : 0u);
        if (ov.has_floor_height) mix_f32(h, ov.floor_height);
    }
    return h;
}

// --- ControlRigInstance ---

ControlRigInstance::ControlRigInstance(CompiledControlRig compiled) {
    reset(std::move(compiled));
}

void ControlRigInstance::reset(CompiledControlRig compiled) {
    compiled_ = std::move(compiled);
    enabled_ = true;
    reset_state();
}

void ControlRigInstance::reset_state() noexcept {
    const size_t n = compiled_.nodes.size();
    spring_states_.assign(n, ControlRigSpringBoneState{});
    aim_states_.assign(n, ControlRigAimState{});
    overrides_.assign(n, ControlRigTargetOverride{});
    last_results_.assign(n, ControlRigNodeEvalResult{});
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t nid = compiled_.nodes[i].desc.id;
        spring_states_[i].node_id = nid;
        aim_states_[i].node_id = nid;
        overrides_[i].node_id = nid;
        last_results_[i].node_id = nid;
        last_results_[i].kind = compiled_.nodes[i].desc.kind;
    }
}

uint32_t ControlRigInstance::find_index_by_id(uint32_t node_id) const noexcept {
    auto it = compiled_.id_to_index.find(node_id);
    return (it != compiled_.id_to_index.end()) ? it->second : UINT32_MAX;
}

uint32_t ControlRigInstance::find_index_by_name(std::string_view node_name) const noexcept {
    auto it = compiled_.name_to_index.find(std::string(node_name));
    return (it != compiled_.name_to_index.end()) ? it->second : UINT32_MAX;
}

bool ControlRigInstance::set_node_target(uint32_t node_id,
                                         Vec3 target_pos,
                                         std::optional<Vec3> pole_vector,
                                         std::optional<float> weight) noexcept {
    const uint32_t idx = find_index_by_id(node_id);
    if (idx >= overrides_.size() || !is_finite_vec3(target_pos)) return false;
    overrides_[idx].has_target_pos = true;
    overrides_[idx].target_pos = target_pos.to_float3();
    if (pole_vector.has_value() && is_finite_vec3(*pole_vector)) {
        overrides_[idx].has_pole_vector = true;
        overrides_[idx].pole_vector = pole_vector->to_float3();
    }
    if (weight.has_value() && std::isfinite(*weight)) {
        overrides_[idx].has_weight = true;
        overrides_[idx].weight = std::clamp(*weight, 0.0f, 1.0f);
    }
    return true;
}

bool ControlRigInstance::set_node_target(std::string_view node_name,
                                         Vec3 target_pos,
                                         std::optional<Vec3> pole_vector,
                                         std::optional<float> weight) noexcept {
    const uint32_t idx = find_index_by_name(node_name);
    if (idx >= compiled_.nodes.size()) return false;
    return set_node_target(compiled_.nodes[idx].desc.id, target_pos, pole_vector, weight);
}

bool ControlRigInstance::set_node_floor_height(uint32_t node_id,
                                               float floor_height,
                                               std::optional<float> weight) noexcept {
    const uint32_t idx = find_index_by_id(node_id);
    if (idx >= overrides_.size() || !std::isfinite(floor_height)) return false;
    overrides_[idx].has_floor_height = true;
    overrides_[idx].floor_height = floor_height;
    if (weight.has_value() && std::isfinite(*weight)) {
        overrides_[idx].has_weight = true;
        overrides_[idx].weight = std::clamp(*weight, 0.0f, 1.0f);
    }
    return true;
}

bool ControlRigInstance::set_node_floor_height(std::string_view node_name,
                                               float floor_height,
                                               std::optional<float> weight) noexcept {
    const uint32_t idx = find_index_by_name(node_name);
    if (idx >= compiled_.nodes.size()) return false;
    return set_node_floor_height(compiled_.nodes[idx].desc.id, floor_height, weight);
}

bool ControlRigInstance::set_node_weight(uint32_t node_id, float weight) noexcept {
    const uint32_t idx = find_index_by_id(node_id);
    if (idx >= overrides_.size() || !std::isfinite(weight)) return false;
    overrides_[idx].has_weight = true;
    overrides_[idx].weight = std::clamp(weight, 0.0f, 1.0f);
    return true;
}

bool ControlRigInstance::set_node_weight(std::string_view node_name, float weight) noexcept {
    const uint32_t idx = find_index_by_name(node_name);
    if (idx >= compiled_.nodes.size()) return false;
    return set_node_weight(compiled_.nodes[idx].desc.id, weight);
}

void ControlRigInstance::clear_node_override(uint32_t node_id) noexcept {
    const uint32_t idx = find_index_by_id(node_id);
    if (idx < overrides_.size()) {
        overrides_[idx] = ControlRigTargetOverride{};
        overrides_[idx].node_id = node_id;
    }
}

void ControlRigInstance::evaluate(const Skeleton& skel,
                                  std::span<PoseTrs> io_local_pose,
                                  float dt,
                                  const Mat4& entity_world_matrix) {
    if (!enabled_ || !compiled_.is_valid() || skel.joints.empty() || io_local_pose.empty()) {
        return;
    }
    const Mat4 inv_world = entity_world_matrix.inverse();
    const float safe_dt = (std::isfinite(dt) && dt > 0.0f) ? dt : 0.0f;

    for (size_t i = 0u; i < compiled_.nodes.size(); ++i) {
        const CompiledControlRigNode& cnode = compiled_.nodes[i];
        if (!cnode.desc.enabled) {
            last_results_[i] = ControlRigNodeEvalResult{cnode.desc.id, cnode.desc.kind, false, false, false, 0u, 0.0f, {}, 0.0f};
            continue;
        }
        const ControlRigTargetOverride& ov = overrides_[i];
        switch (cnode.desc.kind) {
            case ControlRigNodeKind::FabrikIK:
                last_results_[i] = eval_fabrik_node(skel, io_local_pose, cnode, ov, inv_world);
                break;
            case ControlRigNodeKind::TwoBoneIK:
                last_results_[i] = eval_two_bone_node(skel, io_local_pose, cnode, ov, inv_world);
                break;
            case ControlRigNodeKind::AimLookAt:
                last_results_[i] = eval_aim_node(skel, io_local_pose, cnode, ov, aim_states_[i], safe_dt, inv_world);
                break;
            case ControlRigNodeKind::SpringSecondary:
                last_results_[i] = eval_spring_node(skel, io_local_pose, cnode, ov, spring_states_[i], safe_dt, entity_world_matrix, inv_world);
                break;
            case ControlRigNodeKind::FloorContactLock:
                last_results_[i] = eval_floor_contact_node(skel, io_local_pose, cnode, ov, entity_world_matrix, inv_world);
                break;
            case ControlRigNodeKind::TwistDistribution:
                last_results_[i] = eval_twist_node(skel, io_local_pose, cnode, ov);
                break;
        }
    }
}

ControlRigNodeEvalResult ControlRigInstance::last_node_result(uint32_t node_id) const noexcept {
    const uint32_t idx = find_index_by_id(node_id);
    return (idx < last_results_.size()) ? last_results_[idx] : ControlRigNodeEvalResult{};
}

ControlRigNodeEvalResult ControlRigInstance::last_node_result(std::string_view node_name) const noexcept {
    const uint32_t idx = find_index_by_name(node_name);
    return (idx < last_results_.size()) ? last_results_[idx] : ControlRigNodeEvalResult{};
}

const ControlRigSpringBoneState* ControlRigInstance::spring_state(uint32_t node_id) const noexcept {
    const uint32_t idx = find_index_by_id(node_id);
    if (idx >= compiled_.nodes.size() || compiled_.nodes[idx].desc.kind != ControlRigNodeKind::SpringSecondary) {
        return nullptr;
    }
    return &spring_states_[idx];
}

const ControlRigSpringBoneState* ControlRigInstance::spring_state(std::string_view node_name) const noexcept {
    const uint32_t idx = find_index_by_name(node_name);
    if (idx >= compiled_.nodes.size() || compiled_.nodes[idx].desc.kind != ControlRigNodeKind::SpringSecondary) {
        return nullptr;
    }
    return &spring_states_[idx];
}

ControlRigRuntimeState ControlRigInstance::capture_state() const {
    ControlRigRuntimeState out{};
    out.graph_hash = compiled_.graph_hash;
    out.enabled = enabled_;
    for (size_t i = 0u; i < compiled_.nodes.size(); ++i) {
        const ControlRigNodeKind k = compiled_.nodes[i].desc.kind;
        if (k == ControlRigNodeKind::SpringSecondary) {
            out.springs.push_back(spring_states_[i]);
        } else if (k == ControlRigNodeKind::AimLookAt) {
            out.aims.push_back(aim_states_[i]);
        }
        const ControlRigTargetOverride& ov = overrides_[i];
        if (ov.has_target_pos || ov.has_pole_vector || ov.has_weight || ov.has_floor_height) {
            out.overrides.push_back(ov);
        }
    }
    return out;
}

void ControlRigInstance::restore_state(const ControlRigRuntimeState& state) noexcept {
    reset_state();
    enabled_ = state.enabled;
    for (const ControlRigSpringBoneState& s : state.springs) {
        const uint32_t idx = find_index_by_id(s.node_id);
        if (idx < spring_states_.size() && compiled_.nodes[idx].desc.kind == ControlRigNodeKind::SpringSecondary) {
            spring_states_[idx] = s;
            if (spring_states_[idx].accum_ticks > kMaxControlRigAccumTicks) {
                spring_states_[idx].accum_ticks = 0ULL;
            }
        }
    }
    for (const ControlRigAimState& a : state.aims) {
        const uint32_t idx = find_index_by_id(a.node_id);
        if (idx < aim_states_.size() && compiled_.nodes[idx].desc.kind == ControlRigNodeKind::AimLookAt) {
            aim_states_[idx] = a;
        }
    }
    for (const ControlRigTargetOverride& ov : state.overrides) {
        const uint32_t idx = find_index_by_id(ov.node_id);
        if (idx < overrides_.size()) {
            overrides_[idx] = ov;
        }
    }
}

uint64_t ControlRigInstance::compute_state_hash() const noexcept {
    return capture_state().compute_state_hash();
}

// --- Enum helpers, validation, topological sort, compilation ---

std::string_view control_rig_node_kind_name(ControlRigNodeKind kind) noexcept {
    switch (kind) {
        case ControlRigNodeKind::FabrikIK: return "FabrikIK";
        case ControlRigNodeKind::TwoBoneIK: return "TwoBoneIK";
        case ControlRigNodeKind::AimLookAt: return "AimLookAt";
        case ControlRigNodeKind::SpringSecondary: return "SpringSecondary";
        case ControlRigNodeKind::FloorContactLock: return "FloorContactLock";
        case ControlRigNodeKind::TwistDistribution: return "TwistDistribution";
    }
    return "TwoBoneIK";
}

bool parse_control_rig_node_kind(std::string_view sv, ControlRigNodeKind& out) noexcept {
    if (sv == "FabrikIK") { out = ControlRigNodeKind::FabrikIK; return true; }
    if (sv == "TwoBoneIK") { out = ControlRigNodeKind::TwoBoneIK; return true; }
    if (sv == "AimLookAt") { out = ControlRigNodeKind::AimLookAt; return true; }
    if (sv == "SpringSecondary") { out = ControlRigNodeKind::SpringSecondary; return true; }
    if (sv == "FloorContactLock") { out = ControlRigNodeKind::FloorContactLock; return true; }
    if (sv == "TwistDistribution") { out = ControlRigNodeKind::TwistDistribution; return true; }
    return false;
}

uint64_t compute_control_rig_hash(const ControlRigGraph& graph) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u32(h, graph.version);
    mix_str(h, graph.name);
    mix_u32(h, static_cast<uint32_t>(graph.nodes.size()));
    for (const ControlRigNode& n : graph.nodes) {
        mix_u32(h, n.id);
        mix_u8(h, static_cast<uint8_t>(n.kind));
        mix_str(h, n.name);
        mix_u8(h, n.enabled ? 1u : 0u);
        mix_f32(h, n.weight);
        mix_u32(h, static_cast<uint32_t>(n.chain_bones.size()));
        for (const std::string& b : n.chain_bones) mix_str(h, b);
        mix_str(h, n.root_bone);
        mix_str(h, n.mid_bone);
        mix_str(h, n.end_bone);
        mix_str(h, n.source_bone);
        mix_str(h, n.child_bone);
        mix_f3(h, n.target_pos);
        mix_u8(h, n.target_in_world_space ? 1u : 0u);
        mix_f3(h, n.pole_vector);
        mix_u8(h, n.use_pole_vector ? 1u : 0u);
        mix_u32(h, static_cast<uint32_t>(n.max_swing_angles_deg.size()));
        for (float a : n.max_swing_angles_deg) mix_f32(h, a);
        mix_f32(h, n.default_max_swing_deg);
        mix_f32(h, n.tolerance);
        mix_u32(h, n.max_iterations);
        mix_f32(h, n.max_extension_ratio);
        mix_f32(h, n.soft_extension_start);
        mix_u32(h, static_cast<uint32_t>(n.bone_weights.size()));
        for (float bw : n.bone_weights) mix_f32(h, bw);
        mix_f3(h, n.aim_axis);
        mix_f3(h, n.up_axis);
        mix_f32(h, n.max_yaw_deg);
        mix_f32(h, n.max_pitch_deg);
        mix_f32(h, n.half_life_sec);
        mix_f3(h, n.bone_axis);
        mix_f32(h, n.bone_length);
        mix_f32(h, n.stiffness);
        mix_f32(h, n.damping);
        mix_f3(h, n.gravity);
        mix_f32(h, n.max_angle_deg);
        mix_f32(h, n.fixed_dt);
        mix_f32(h, n.max_dt_clamp);
        mix_f32(h, n.teleport_threshold);
        mix_u8(h, n.simulate_in_world_space ? 1u : 0u);
        mix_f32(h, n.floor_height);
        mix_f3(h, n.plane_normal);
        mix_f32(h, n.foot_height_offset);
        mix_f32(h, n.lock_threshold);
        mix_u8(h, n.floor_in_world_space ? 1u : 0u);
        mix_f3(h, n.twist_axis);
        mix_u32(h, static_cast<uint32_t>(n.twist_weights.size()));
        for (float tw : n.twist_weights) mix_f32(h, tw);
        mix_f3(h, n.driven_pos_per_rad);
        mix_f3(h, n.driven_scale_per_rad);
        mix_u8(h, n.additive_twist ? 1u : 0u);
    }
    mix_u32(h, static_cast<uint32_t>(graph.edges.size()));
    for (const ControlRigEdge& e : graph.edges) {
        mix_u32(h, e.from_node);
        mix_u32(h, e.to_node);
    }
    return h;
}

Result<std::vector<uint32_t>> topological_sort_control_rig(const ControlRigGraph& graph) {
    std::unordered_map<uint32_t, uint32_t> indeg;
    std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
    indeg.reserve(graph.nodes.size());
    adj.reserve(graph.nodes.size());
    for (const ControlRigNode& n : graph.nodes) {
        if (!indeg.emplace(n.id, 0u).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Duplicate ControlRig node id {}", n.id)));
        }
    }
    for (const ControlRigEdge& e : graph.edges) {
        if (e.from_node == e.to_node) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Self-loop cycle on ControlRig node {}", e.from_node)));
        }
        if (!indeg.contains(e.from_node) || !indeg.contains(e.to_node)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("ControlRig edge ({} -> {}) references nonexistent node", e.from_node, e.to_node)));
        }
        adj[e.from_node].push_back(e.to_node);
        ++indeg[e.to_node];
    }

    // Min-heap priority queue guarantees canonical deterministic tie-breaking by ascending node ID!
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> pq;
    for (const auto& [nid, deg] : indeg) {
        if (deg == 0u) pq.push(nid);
    }

    std::vector<uint32_t> order;
    order.reserve(graph.nodes.size());
    while (!pq.empty()) {
        const uint32_t u = pq.top();
        pq.pop();
        order.push_back(u);
        if (auto it = adj.find(u); it != adj.end()) {
            for (uint32_t v : it->second) {
                uint32_t& d = indeg[v];
                --d;
                if (d == 0u) pq.push(v);
            }
        }
    }

    if (order.size() != graph.nodes.size()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Cycle detected in ControlRig DAG"));
    }
    return order;
}

Status validate_control_rig(const ControlRigGraph& graph, const Skeleton* skel) {
    if (graph.version != kCurrentControlRigVersion) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            std::format("Unsupported ControlRig version {}", graph.version)));
    }
    if (graph.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "ControlRig name must not be empty"));
    }
    if (graph.nodes.empty() || graph.nodes.size() > kMaxControlRigNodes) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid ControlRig node count"));
    }
    if (graph.edges.size() > kMaxControlRigEdges) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many ControlRig edges"));
    }

    auto topo = topological_sort_control_rig(graph);
    if (!topo) {
        return std::unexpected(topo.error());
    }

    auto check_bone = [&](std::string_view bone, std::string_view ctx) -> Status {
        if (bone.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Empty bone name in {}", ctx)));
        }
        if (skel != nullptr && skel->find_joint(bone) < 0) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Bone '{}' not found in skeleton ({})", bone, ctx)));
        }
        return {};
    };

    std::unordered_set<std::string> node_names;
    for (const ControlRigNode& n : graph.nodes) {
        if (n.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("ControlRig node {} has empty name", n.id)));
        }
        if (!node_names.insert(n.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Duplicate ControlRig node name '{}'", n.name)));
        }
        if (!is_finite_f(n.weight) || n.weight < 0.0f || n.weight > 1.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Invalid weight in node '{}'", n.name)));
        }

        switch (n.kind) {
            case ControlRigNodeKind::FabrikIK: {
                if (n.chain_bones.size() < 2u || n.chain_bones.size() > kMaxControlRigChainBones) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("FabrikIK node '{}' requires >= 2 chain_bones", n.name)));
                }
                std::unordered_set<std::string> seen;
                for (const std::string& b : n.chain_bones) {
                    if (auto st = check_bone(b, n.name); !st) return st;
                    if (!seen.insert(b).second) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            std::format("Duplicate bone '{}' in FabrikIK node '{}'", b, n.name)));
                    }
                }
                if (!is_finite_f3(n.target_pos) || !is_finite_f3(n.pole_vector) ||
                    !is_finite_f(n.default_max_swing_deg) || n.default_max_swing_deg < 0.0f || n.default_max_swing_deg > 180.0f ||
                    !is_finite_f(n.tolerance) || n.tolerance <= 0.0f ||
                    n.max_iterations == 0u || !is_finite_f(n.max_extension_ratio) ||
                    n.max_extension_ratio < 0.5f || n.max_extension_ratio > 1.0f) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("Invalid numeric parameters in FabrikIK node '{}'", n.name)));
                }
                for (float ang : n.max_swing_angles_deg) {
                    if (!is_finite_f(ang) || ang < 0.0f || ang > 180.0f) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            std::format("Invalid swing angle in FabrikIK node '{}'", n.name)));
                    }
                }
                break;
            }
            case ControlRigNodeKind::TwoBoneIK: {
                if (auto st = check_bone(n.root_bone, n.name); !st) return st;
                if (auto st = check_bone(n.mid_bone, n.name); !st) return st;
                if (auto st = check_bone(n.end_bone, n.name); !st) return st;
                if (n.root_bone == n.mid_bone || n.mid_bone == n.end_bone || n.root_bone == n.end_bone) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("TwoBoneIK node '{}' bones must be distinct", n.name)));
                }
                if (!is_finite_f3(n.target_pos) || !is_finite_f3(n.pole_vector) ||
                    !is_finite_f(n.max_extension_ratio) || n.max_extension_ratio < 0.5f || n.max_extension_ratio > 1.0f ||
                    !is_finite_f(n.soft_extension_start) || n.soft_extension_start < 0.5f ||
                    n.soft_extension_start > n.max_extension_ratio) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("Invalid numeric parameters in TwoBoneIK node '{}'", n.name)));
                }
                break;
            }
            case ControlRigNodeKind::AimLookAt: {
                if (n.chain_bones.empty() || n.chain_bones.size() > kMaxControlRigChainBones) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("AimLookAt node '{}' requires >= 1 chain_bones", n.name)));
                }
                for (const std::string& b : n.chain_bones) {
                    if (auto st = check_bone(b, n.name); !st) return st;
                }
                if (!is_finite_f3(n.target_pos) || !is_finite_f3(n.aim_axis) || !is_finite_f3(n.up_axis) ||
                    !is_finite_f(n.max_yaw_deg) || n.max_yaw_deg < 0.0f || n.max_yaw_deg > 180.0f ||
                    !is_finite_f(n.max_pitch_deg) || n.max_pitch_deg < 0.0f || n.max_pitch_deg > 90.0f ||
                    !is_finite_f(n.half_life_sec) || n.half_life_sec < 0.0f) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("Invalid numeric parameters in AimLookAt node '{}'", n.name)));
                }
                for (float bw : n.bone_weights) {
                    if (!is_finite_f(bw) || bw < 0.0f) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            std::format("Invalid bone weight in AimLookAt node '{}'", n.name)));
                    }
                }
                break;
            }
            case ControlRigNodeKind::SpringSecondary: {
                if (auto st = check_bone(n.source_bone, n.name); !st) return st;
                if (!n.child_bone.empty()) {
                    if (auto st = check_bone(n.child_bone, n.name); !st) return st;
                }
                if (!is_finite_f3(n.bone_axis) || !is_finite_f(n.bone_length) || n.bone_length <= 1e-4f ||
                    !is_finite_f(n.stiffness) || n.stiffness < 0.0f ||
                    !is_finite_f(n.damping) || n.damping < 0.0f ||
                    !is_finite_f3(n.gravity) ||
                    !is_finite_f(n.max_angle_deg) || n.max_angle_deg < 0.0f || n.max_angle_deg > 180.0f ||
                    !is_finite_f(n.fixed_dt) || n.fixed_dt < 1e-4f || n.fixed_dt > 0.1f ||
                    !is_finite_f(n.max_dt_clamp) || n.max_dt_clamp <= 0.0f ||
                    !is_finite_f(n.teleport_threshold) || n.teleport_threshold <= 0.0f) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("Invalid numeric parameters in SpringSecondary node '{}'", n.name)));
                }
                break;
            }
            case ControlRigNodeKind::FloorContactLock: {
                if (auto st = check_bone(n.end_bone, n.name); !st) return st;
                if (!n.root_bone.empty() || !n.mid_bone.empty()) {
                    if (auto st = check_bone(n.root_bone, n.name); !st) return st;
                    if (auto st = check_bone(n.mid_bone, n.name); !st) return st;
                }
                if (!is_finite_f(n.floor_height) || !is_finite_f3(n.plane_normal) ||
                    !is_finite_f(n.foot_height_offset) || !is_finite_f(n.lock_threshold) || n.lock_threshold < 0.0f ||
                    !is_finite_f3(n.pole_vector)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("Invalid numeric parameters in FloorContactLock node '{}'", n.name)));
                }
                break;
            }
            case ControlRigNodeKind::TwistDistribution: {
                if (auto st = check_bone(n.source_bone, n.name); !st) return st;
                if (n.chain_bones.empty() || n.chain_bones.size() > kMaxControlRigChainBones) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("TwistDistribution node '{}' requires >= 1 driven chain_bones", n.name)));
                }
                for (const std::string& b : n.chain_bones) {
                    if (auto st = check_bone(b, n.name); !st) return st;
                }
                if (!is_finite_f3(n.twist_axis) || !is_finite_f3(n.driven_pos_per_rad) ||
                    !is_finite_f3(n.driven_scale_per_rad)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        std::format("Invalid numeric parameters in TwistDistribution node '{}'", n.name)));
                }
                for (float tw : n.twist_weights) {
                    if (!is_finite_f(tw) || std::abs(tw) > 4.0f) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            std::format("Invalid twist weight in TwistDistribution node '{}'", n.name)));
                    }
                }
                break;
            }
        }
    }
    return {};
}

Result<CompiledControlRig> compile_control_rig(const ControlRigGraph& graph, const Skeleton& skel) {
    if (!skel.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Skeleton is invalid"));
    }
    if (auto st = validate_control_rig(graph, &skel); !st) {
        return std::unexpected(st.error());
    }
    auto order_res = topological_sort_control_rig(graph);
    if (!order_res) {
        return std::unexpected(order_res.error());
    }

    std::unordered_map<uint32_t, const ControlRigNode*> by_id;
    by_id.reserve(graph.nodes.size());
    for (const ControlRigNode& n : graph.nodes) {
        by_id[n.id] = &n;
    }

    // Rest global positions for resolving SpringSecondary child bone length & local axis
    std::vector<PoseTrs> rest_pose(skel.joint_count());
    skel.fill_rest_pose(rest_pose);
    std::vector<Mat4> rest_globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, rest_pose, rest_globals);

    CompiledControlRig out{};
    out.graph_hash = compute_control_rig_hash(graph);
    out.name = graph.name;
    out.skeleton_joint_count = skel.joint_count();
    out.nodes.reserve(order_res->size());

    for (uint32_t nid : *order_res) {
        const ControlRigNode& desc = *by_id[nid];
        CompiledControlRigNode cn{};
        cn.desc = desc;

        for (const std::string& b : desc.chain_bones) {
            cn.chain_joints.push_back(static_cast<uint32_t>(skel.find_joint(b)));
        }
        if (!desc.root_bone.empty()) cn.root_joint = static_cast<uint32_t>(skel.find_joint(desc.root_bone));
        if (!desc.mid_bone.empty()) cn.mid_joint = static_cast<uint32_t>(skel.find_joint(desc.mid_bone));
        if (!desc.end_bone.empty()) cn.end_joint = static_cast<uint32_t>(skel.find_joint(desc.end_bone));
        if (!desc.source_bone.empty()) cn.source_joint = static_cast<uint32_t>(skel.find_joint(desc.source_bone));
        if (!desc.child_bone.empty()) cn.child_joint = static_cast<uint32_t>(skel.find_joint(desc.child_bone));

        if (desc.kind == ControlRigNodeKind::SpringSecondary) {
            cn.resolved_bone_length = desc.bone_length;
            cn.resolved_bone_axis = normalize_safe(Vec3(desc.bone_axis), Vec3(0.0f, -1.0f, 0.0f)).to_float3();
            if (cn.child_joint < skel.joint_count() && cn.source_joint < skel.joint_count()) {
                const Vec3 p_src = mat4_translation(rest_globals[cn.source_joint]);
                const Vec3 p_ch = mat4_translation(rest_globals[cn.child_joint]);
                const Vec3 delta = p_ch - p_src;
                const float len = length(delta);
                if (len > 1e-4f) {
                    const Quat r_src = mat4_to_rotation_quat(rest_globals[cn.source_joint]);
                    cn.resolved_bone_length = len;
                    cn.resolved_bone_axis = normalize_safe(r_src.conjugate().rotate(delta * (1.0f / len)),
                                                           Vec3(cn.resolved_bone_axis)).to_float3();
                }
            }
            const double raw_ticks = static_cast<double>(std::clamp(desc.fixed_dt, 1e-4f, 0.05f)) *
                                     static_cast<double>(kControlRigTicksPerSec);
            cn.fixed_step_ticks = std::max<uint64_t>(1ULL, static_cast<uint64_t>(std::llround(raw_ticks)));
        }

        const uint32_t idx = static_cast<uint32_t>(out.nodes.size());
        out.id_to_index[desc.id] = idx;
        out.name_to_index[desc.name] = idx;
        out.nodes.push_back(std::move(cn));
    }

    return out;
}

// --- Strict .stcrig JSON Codec ---

scene::JsonValue control_rig_to_json(const ControlRigGraph& graph) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("version", graph.version);
    root.set("name", graph.name);

    scene::JsonValue nodes_arr = scene::JsonValue::make_array();
    for (const ControlRigNode& n : graph.nodes) {
        scene::JsonValue o = scene::JsonValue::make_object();
        o.set("id", n.id);
        o.set("kind", std::string(control_rig_node_kind_name(n.kind)));
        o.set("name", n.name);
        o.set("enabled", n.enabled);
        o.set("weight", n.weight);

        switch (n.kind) {
            case ControlRigNodeKind::FabrikIK:
                o.set("chain_bones", str_vec_to_json(n.chain_bones));
                o.set("target_pos", f3_to_json(n.target_pos));
                o.set("target_in_world_space", n.target_in_world_space);
                o.set("pole_vector", f3_to_json(n.pole_vector));
                o.set("use_pole_vector", n.use_pole_vector);
                if (!n.max_swing_angles_deg.empty()) {
                    o.set("max_swing_angles_deg", float_vec_to_json(n.max_swing_angles_deg));
                }
                o.set("default_max_swing_deg", n.default_max_swing_deg);
                o.set("tolerance", n.tolerance);
                o.set("max_iterations", n.max_iterations);
                o.set("max_extension_ratio", n.max_extension_ratio);
                break;
            case ControlRigNodeKind::TwoBoneIK:
                o.set("root_bone", n.root_bone);
                o.set("mid_bone", n.mid_bone);
                o.set("end_bone", n.end_bone);
                o.set("target_pos", f3_to_json(n.target_pos));
                o.set("target_in_world_space", n.target_in_world_space);
                o.set("pole_vector", f3_to_json(n.pole_vector));
                o.set("use_pole_vector", n.use_pole_vector);
                o.set("max_extension_ratio", n.max_extension_ratio);
                o.set("soft_extension_start", n.soft_extension_start);
                break;
            case ControlRigNodeKind::AimLookAt:
                o.set("chain_bones", str_vec_to_json(n.chain_bones));
                if (!n.bone_weights.empty()) {
                    o.set("bone_weights", float_vec_to_json(n.bone_weights));
                }
                o.set("target_pos", f3_to_json(n.target_pos));
                o.set("target_in_world_space", n.target_in_world_space);
                o.set("aim_axis", f3_to_json(n.aim_axis));
                o.set("up_axis", f3_to_json(n.up_axis));
                o.set("max_yaw_deg", n.max_yaw_deg);
                o.set("max_pitch_deg", n.max_pitch_deg);
                o.set("half_life_sec", n.half_life_sec);
                break;
            case ControlRigNodeKind::SpringSecondary:
                o.set("source_bone", n.source_bone);
                if (!n.child_bone.empty()) o.set("child_bone", n.child_bone);
                o.set("bone_axis", f3_to_json(n.bone_axis));
                o.set("bone_length", n.bone_length);
                o.set("stiffness", n.stiffness);
                o.set("damping", n.damping);
                o.set("gravity", f3_to_json(n.gravity));
                o.set("max_angle_deg", n.max_angle_deg);
                o.set("fixed_dt", n.fixed_dt);
                o.set("max_dt_clamp", n.max_dt_clamp);
                o.set("teleport_threshold", n.teleport_threshold);
                o.set("simulate_in_world_space", n.simulate_in_world_space);
                break;
            case ControlRigNodeKind::FloorContactLock:
                if (!n.root_bone.empty()) o.set("root_bone", n.root_bone);
                if (!n.mid_bone.empty()) o.set("mid_bone", n.mid_bone);
                o.set("end_bone", n.end_bone);
                o.set("floor_height", n.floor_height);
                o.set("plane_normal", f3_to_json(n.plane_normal));
                o.set("foot_height_offset", n.foot_height_offset);
                o.set("lock_threshold", n.lock_threshold);
                o.set("floor_in_world_space", n.floor_in_world_space);
                o.set("pole_vector", f3_to_json(n.pole_vector));
                o.set("use_pole_vector", n.use_pole_vector);
                break;
            case ControlRigNodeKind::TwistDistribution:
                o.set("source_bone", n.source_bone);
                o.set("chain_bones", str_vec_to_json(n.chain_bones));
                o.set("twist_axis", f3_to_json(n.twist_axis));
                if (!n.twist_weights.empty()) {
                    o.set("twist_weights", float_vec_to_json(n.twist_weights));
                }
                o.set("driven_pos_per_rad", f3_to_json(n.driven_pos_per_rad));
                o.set("driven_scale_per_rad", f3_to_json(n.driven_scale_per_rad));
                o.set("additive_twist", n.additive_twist);
                break;
        }
        nodes_arr.push_back(std::move(o));
    }
    root.set("nodes", std::move(nodes_arr));

    scene::JsonValue edges_arr = scene::JsonValue::make_array();
    for (const ControlRigEdge& e : graph.edges) {
        scene::JsonValue eo = scene::JsonValue::make_object();
        eo.set("from", e.from_node);
        eo.set("to", e.to_node);
        edges_arr.push_back(std::move(eo));
    }
    root.set("edges", std::move(edges_arr));
    return root;
}

std::string format_stcrig(const ControlRigGraph& graph) {
    return scene::dump_json(control_rig_to_json(graph), 2);
}

Result<ControlRigGraph> parse_stcrig(std::string_view src) {
    StrictControlRigJsonParser parser(src);
    auto jres = parser.parse();
    if (!jres) {
        return std::unexpected(jres.error());
    }
    const scene::JsonValue& root = *jres;
    static constexpr std::array<std::string_view, 4> kRootKeys = {
        "version", "name", "nodes", "edges"
    };
    if (auto st = check_allowed_keys(root, kRootKeys, "ControlRigGraph"); !st) {
        return std::unexpected(st.error());
    }

    ControlRigGraph g{};
    if (!read_json_u32(root.find("version"), g.version)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'version'"));
    }
    const scene::JsonValue* jname = root.find("name");
    if (!jname || !jname->is_string() || jname->string_val.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'name'"));
    }
    g.name = jname->string_val;

    const scene::JsonValue* jnodes = root.find("nodes");
    if (!jnodes || !jnodes->is_array() || jnodes->array_val.size() > kMaxControlRigNodes) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'nodes' array"));
    }

    static constexpr std::array<std::string_view, 15> kFabrikKeys = {
        "id", "kind", "name", "enabled", "weight", "chain_bones", "target_pos",
        "target_in_world_space", "pole_vector", "use_pole_vector", "max_swing_angles_deg",
        "default_max_swing_deg", "tolerance", "max_iterations", "max_extension_ratio"
    };
    static constexpr std::array<std::string_view, 14> kTwoBoneKeys = {
        "id", "kind", "name", "enabled", "weight", "root_bone", "mid_bone", "end_bone",
        "target_pos", "target_in_world_space", "pole_vector", "use_pole_vector",
        "max_extension_ratio", "soft_extension_start"
    };
    static constexpr std::array<std::string_view, 14> kAimKeys = {
        "id", "kind", "name", "enabled", "weight", "chain_bones", "bone_weights",
        "target_pos", "target_in_world_space", "aim_axis", "up_axis",
        "max_yaw_deg", "max_pitch_deg", "half_life_sec"
    };
    static constexpr std::array<std::string_view, 17> kSpringKeys = {
        "id", "kind", "name", "enabled", "weight", "source_bone", "child_bone",
        "bone_axis", "bone_length", "stiffness", "damping", "gravity", "max_angle_deg",
        "fixed_dt", "max_dt_clamp", "teleport_threshold", "simulate_in_world_space"
    };
    static constexpr std::array<std::string_view, 15> kFloorKeys = {
        "id", "kind", "name", "enabled", "weight", "root_bone", "mid_bone", "end_bone",
        "floor_height", "plane_normal", "foot_height_offset", "lock_threshold",
        "floor_in_world_space", "pole_vector", "use_pole_vector"
    };
    static constexpr std::array<std::string_view, 12> kTwistKeys = {
        "id", "kind", "name", "enabled", "weight", "source_bone", "chain_bones",
        "twist_axis", "twist_weights", "driven_pos_per_rad", "driven_scale_per_rad", "additive_twist"
    };

    g.nodes.reserve(jnodes->array_val.size());
    for (const scene::JsonValue& jn : jnodes->array_val) {
        if (!jn.is_object()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "ControlRig node must be object"));
        }
        ControlRigNode n{};
        if (!read_json_u32(jn.find("id"), n.id)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid node 'id'"));
        }
        const scene::JsonValue* jk = jn.find("kind");
        if (!jk || !jk->is_string() || !parse_control_rig_node_kind(jk->string_val, n.kind)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid node 'kind'"));
        }
        const scene::JsonValue* jnm = jn.find("name");
        if (!jnm || !jnm->is_string() || jnm->string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid node 'name'"));
        }
        n.name = jnm->string_val;

        switch (n.kind) {
            case ControlRigNodeKind::FabrikIK:
                if (auto st = check_allowed_keys(jn, kFabrikKeys, n.name); !st) return std::unexpected(st.error());
                break;
            case ControlRigNodeKind::TwoBoneIK:
                if (auto st = check_allowed_keys(jn, kTwoBoneKeys, n.name); !st) return std::unexpected(st.error());
                break;
            case ControlRigNodeKind::AimLookAt:
                if (auto st = check_allowed_keys(jn, kAimKeys, n.name); !st) return std::unexpected(st.error());
                break;
            case ControlRigNodeKind::SpringSecondary:
                if (auto st = check_allowed_keys(jn, kSpringKeys, n.name); !st) return std::unexpected(st.error());
                break;
            case ControlRigNodeKind::FloorContactLock:
                if (auto st = check_allowed_keys(jn, kFloorKeys, n.name); !st) return std::unexpected(st.error());
                break;
            case ControlRigNodeKind::TwistDistribution:
                if (auto st = check_allowed_keys(jn, kTwistKeys, n.name); !st) return std::unexpected(st.error());
                break;
        }

        auto opt_bool = [&](std::string_view key, bool& dst) -> Status {
            if (const scene::JsonValue* j = jn.find(key)) {
                if (!j->is_bool()) return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid '{}'", key)));
                dst = j->bool_val;
            }
            return {};
        };
        auto opt_f32 = [&](std::string_view key, float& dst) -> Status {
            if (const scene::JsonValue* j = jn.find(key)) {
                if (!read_json_f32(j, dst)) return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid '{}'", key)));
            }
            return {};
        };
        auto opt_f3 = [&](std::string_view key, Float3& dst) -> Status {
            if (const scene::JsonValue* j = jn.find(key)) {
                if (!read_json_f3(j, dst)) return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid '{}'", key)));
            }
            return {};
        };
        auto opt_str = [&](std::string_view key, std::string& dst) -> Status {
            if (const scene::JsonValue* j = jn.find(key)) {
                if (!j->is_string()) return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid '{}'", key)));
                dst = j->string_val;
            }
            return {};
        };

        if (auto st = opt_bool("enabled", n.enabled); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("weight", n.weight); !st) return std::unexpected(st.error());
        if (const scene::JsonValue* jc = jn.find("chain_bones")) {
            if (!read_json_string_array(jc, n.chain_bones, kMaxControlRigChainBones)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'chain_bones'"));
            }
        }
        if (auto st = opt_str("root_bone", n.root_bone); !st) return std::unexpected(st.error());
        if (auto st = opt_str("mid_bone", n.mid_bone); !st) return std::unexpected(st.error());
        if (auto st = opt_str("end_bone", n.end_bone); !st) return std::unexpected(st.error());
        if (auto st = opt_str("source_bone", n.source_bone); !st) return std::unexpected(st.error());
        if (auto st = opt_str("child_bone", n.child_bone); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("target_pos", n.target_pos); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("target_in_world_space", n.target_in_world_space); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("pole_vector", n.pole_vector); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("use_pole_vector", n.use_pole_vector); !st) return std::unexpected(st.error());
        if (const scene::JsonValue* ja = jn.find("max_swing_angles_deg")) {
            if (!read_json_float_array(ja, n.max_swing_angles_deg, kMaxControlRigChainBones)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'max_swing_angles_deg'"));
            }
        }
        if (auto st = opt_f32("default_max_swing_deg", n.default_max_swing_deg); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("tolerance", n.tolerance); !st) return std::unexpected(st.error());
        if (const scene::JsonValue* ji = jn.find("max_iterations")) {
            if (!read_json_u32(ji, n.max_iterations)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'max_iterations'"));
            }
        }
        if (auto st = opt_f32("max_extension_ratio", n.max_extension_ratio); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("soft_extension_start", n.soft_extension_start); !st) return std::unexpected(st.error());
        if (const scene::JsonValue* jw = jn.find("bone_weights")) {
            if (!read_json_float_array(jw, n.bone_weights, kMaxControlRigChainBones)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'bone_weights'"));
            }
        }
        if (auto st = opt_f3("aim_axis", n.aim_axis); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("up_axis", n.up_axis); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_yaw_deg", n.max_yaw_deg); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_pitch_deg", n.max_pitch_deg); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("half_life_sec", n.half_life_sec); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("bone_axis", n.bone_axis); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("bone_length", n.bone_length); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("stiffness", n.stiffness); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("damping", n.damping); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("gravity", n.gravity); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_angle_deg", n.max_angle_deg); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("fixed_dt", n.fixed_dt); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_dt_clamp", n.max_dt_clamp); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("teleport_threshold", n.teleport_threshold); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("simulate_in_world_space", n.simulate_in_world_space); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("floor_height", n.floor_height); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("plane_normal", n.plane_normal); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("foot_height_offset", n.foot_height_offset); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("lock_threshold", n.lock_threshold); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("floor_in_world_space", n.floor_in_world_space); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("twist_axis", n.twist_axis); !st) return std::unexpected(st.error());
        if (const scene::JsonValue* jtw = jn.find("twist_weights")) {
            if (!read_json_float_array(jtw, n.twist_weights, kMaxControlRigChainBones)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'twist_weights'"));
            }
        }
        if (auto st = opt_f3("driven_pos_per_rad", n.driven_pos_per_rad); !st) return std::unexpected(st.error());
        if (auto st = opt_f3("driven_scale_per_rad", n.driven_scale_per_rad); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("additive_twist", n.additive_twist); !st) return std::unexpected(st.error());

        g.nodes.push_back(std::move(n));
    }

    if (const scene::JsonValue* jedges = root.find("edges")) {
        if (!jedges->is_array() || jedges->array_val.size() > kMaxControlRigEdges) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'edges' array"));
        }
        static constexpr std::array<std::string_view, 2> kEdgeKeys = {"from", "to"};
        g.edges.reserve(jedges->array_val.size());
        for (const scene::JsonValue& je : jedges->array_val) {
            if (auto st = check_allowed_keys(je, kEdgeKeys, "ControlRigEdge"); !st) {
                return std::unexpected(st.error());
            }
            ControlRigEdge edge{};
            if (!read_json_u32(je.find("from"), edge.from_node) ||
                !read_json_u32(je.find("to"), edge.to_node)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Edge requires integer 'from' and 'to'"));
            }
            g.edges.push_back(edge);
        }
    }

    if (auto st = validate_control_rig(g); !st) {
        return std::unexpected(st.error());
    }
    return g;
}

Result<ControlRigGraph> load_stcrig(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("Failed to open .stcrig file '{}'", path.string())));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parse_stcrig(ss.str());
}

Status save_stcrig(const std::filesystem::path& path, const ControlRigGraph& graph) {
    if (auto st = validate_control_rig(graph); !st) {
        return st;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("Failed to write .stcrig file '{}'", path.string())));
    }
    const std::string text = format_stcrig(graph);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("I/O error writing .stcrig file '{}'", path.string())));
    }
    return {};
}

} // namespace stratum::animation
