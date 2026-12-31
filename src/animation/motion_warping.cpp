#include "stratum/animation/motion_warping.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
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

[[nodiscard]] bool is_finite_quat(Quat q) noexcept {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

[[nodiscard]] Vec3 sanitize_vec3(Vec3 v) noexcept {
    return is_finite_vec3(v) ? v : Vec3::zero();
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

[[nodiscard]] Quat quat_from_to_unit(Vec3 from, Vec3 to, Vec3 hint_axis = Vec3(0.0f, 1.0f, 0.0f)) noexcept {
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
        return Quat::from_axis_angle(axis, kPi).normalized();
    }
    const Vec3 c = cross(from, to);
    const float s = std::sqrt((1.0f + d) * 2.0f);
    const float inv_s = 1.0f / std::max(s, 1e-8f);
    return normalize_quat_safe(Quat(c.x * inv_s, c.y * inv_s, c.z * inv_s, s * 0.5f));
}

// Singularity-free shortest-arc SLERP from identity to q_in (exact at 0, 90, and 180 deg).
[[nodiscard]] Quat slerp_from_identity(Quat q_in, float alpha, float max_angle_rad = 0.0f,
                                       bool* out_clamped = nullptr) noexcept {
    Quat q = normalize_quat_safe(q_in);
    if (q.w < 0.0f) {
        q = Quat(-q.x, -q.y, -q.z, -q.w);
    }
    const Vec3 v(q.x, q.y, q.z);
    const float sin_half = length(v);
    if (!std::isfinite(sin_half) || sin_half <= 1e-6f) {
        return Quat::identity();
    }
    const float half_angle = std::atan2(sin_half, std::clamp(q.w, -1.0f, 1.0f));
    float angle = 2.0f * half_angle * std::clamp(alpha, 0.0f, 1.0f);
    if (max_angle_rad > 1e-6f && angle > max_angle_rad) {
        angle = max_angle_rad;
        if (out_clamped != nullptr) {
            *out_clamped = true;
        }
    }
    const Vec3 axis = v * (1.0f / sin_half);
    return Quat::from_axis_angle(axis, angle).normalized();
}

// Extracts character world yaw around +Y where yaw = 0 faces +Z, +pi/2 faces +X.
[[nodiscard]] float extract_yaw_rad(Quat q) noexcept {
    const Vec3 fwd = normalize_quat_safe(q).rotate(Vec3(0.0f, 0.0f, 1.0f));
    const float h = std::hypot(fwd.x, fwd.z);
    if (!std::isfinite(h) || h <= 1e-6f) {
        return 0.0f;
    }
    return std::atan2(fwd.x, fwd.z);
}

// Wraps angle delta into (-pi, +pi], canonicalizing exact -pi to +pi for deterministic 180-deg turns.
[[nodiscard]] float wrap_angle_pi(float rad) noexcept {
    if (!std::isfinite(rad)) {
        return 0.0f;
    }
    float wrapped = std::remainder(rad, kTwoPi);
    if (wrapped <= -kPi + 1e-6f) {
        wrapped = kPi;
    } else if (wrapped > kPi) {
        wrapped -= kTwoPi;
    }
    return wrapped;
}

[[nodiscard]] Vec3 rotate_xz_yaw(Vec3 v, float yaw_rad) noexcept {
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);
    return Vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

[[nodiscard]] RootMotionDelta sanitize_root_motion(const RootMotionDelta& rm) noexcept {
    return RootMotionDelta{
        sanitize_vec3(rm.delta_pos),
        normalize_quat_safe(rm.delta_rot)
    };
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
    if (!std::isfinite(v) || v == 0.0f) {
        v = 0.0f;
    }
    mix_u32(h, std::bit_cast<uint32_t>(v));
}

void mix_f3(uint64_t& h, Float3 v) noexcept {
    mix_f32(h, v.x);
    mix_f32(h, v.y);
    mix_f32(h, v.z);
}

void mix_quat(uint64_t& h, Quat q) noexcept {
    mix_f32(h, q.x);
    mix_f32(h, q.y);
    mix_f32(h, q.z);
    mix_f32(h, q.w);
}

void mix_str(uint64_t& h, std::string_view sv) noexcept {
    mix_u32(h, static_cast<uint32_t>(sv.size()));
    for (char c : sv) {
        mix_u8(h, static_cast<uint8_t>(c));
    }
}

// --- Strict JSON parser for .stwarp (rejects duplicate keys, unknown keys, non-finite numbers) ---

class StrictMotionWarpJsonParser {
public:
    static constexpr uint32_t kMaxDepth = 64u;

    explicit StrictMotionWarpJsonParser(std::string_view src) noexcept : src_(src) {}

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
            std::format(".stwarp JSON error at line {}, col {}: {}", line_, col_, msg)));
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

[[nodiscard]] scene::JsonValue f3_to_json(Float3 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    a.push_back(v.z);
    return a;
}

} // namespace

// --- Enum String Conversions ---

std::string_view warp_translation_mode_name(WarpTranslationMode mode) noexcept {
    switch (mode) {
        case WarpTranslationMode::None:           return "None";
        case WarpTranslationMode::UniformScale:   return "UniformScale";
        case WarpTranslationMode::AdditiveOffset: return "AdditiveOffset";
        case WarpTranslationMode::SkewToTarget:   return "SkewToTarget";
    }
    return "None";
}

bool parse_warp_translation_mode(std::string_view sv, WarpTranslationMode& out) noexcept {
    if (sv == "None")           { out = WarpTranslationMode::None;           return true; }
    if (sv == "UniformScale")   { out = WarpTranslationMode::UniformScale;   return true; }
    if (sv == "AdditiveOffset") { out = WarpTranslationMode::AdditiveOffset; return true; }
    if (sv == "SkewToTarget")   { out = WarpTranslationMode::SkewToTarget;   return true; }
    return false;
}

std::string_view warp_rotation_mode_name(WarpRotationMode mode) noexcept {
    switch (mode) {
        case WarpRotationMode::None:          return "None";
        case WarpRotationMode::ShortestArc:   return "ShortestArc";
        case WarpRotationMode::FaceTargetYaw: return "FaceTargetYaw";
    }
    return "None";
}

bool parse_warp_rotation_mode(std::string_view sv, WarpRotationMode& out) noexcept {
    if (sv == "None")          { out = WarpRotationMode::None;          return true; }
    if (sv == "ShortestArc")   { out = WarpRotationMode::ShortestArc;   return true; }
    if (sv == "FaceTargetYaw") { out = WarpRotationMode::FaceTargetYaw; return true; }
    return false;
}

std::string_view warp_collision_adjustment_name(WarpCollisionAdjustment adj) noexcept {
    switch (adj) {
        case WarpCollisionAdjustment::Clear:                 return "Clear";
        case WarpCollisionAdjustment::SnappedToSurface:      return "SnappedToSurface";
        case WarpCollisionAdjustment::SlidAlongWall:         return "SlidAlongWall";
        case WarpCollisionAdjustment::ClampedBeforeObstacle: return "ClampedBeforeObstacle";
        case WarpCollisionAdjustment::Obstructed:            return "Obstructed";
    }
    return "Obstructed";
}

// --- Track Validation & Hashing ---

uint64_t compute_motion_warp_track_hash(const MotionWarpTrack& track) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u32(h, track.version);
    mix_str(h, track.name);
    mix_u32(h, track.clip_index);
    mix_f32(h, track.clip_duration_sec);
    mix_u32(h, static_cast<uint32_t>(track.windows.size()));
    for (const MotionWarpWindow& w : track.windows) {
        mix_str(h, w.name);
        mix_str(h, w.target_name);
        mix_f32(h, w.start_time_sec);
        mix_f32(h, w.end_time_sec);
        mix_u8(h, static_cast<uint8_t>(w.translation_mode));
        mix_u8(h, static_cast<uint8_t>(w.rotation_mode));
        mix_u8(h, w.ignore_y_axis ? 1u : 0u);
        mix_f32(h, w.min_translation_scale);
        mix_f32(h, w.max_translation_scale);
        mix_f32(h, w.max_warp_distance);
        mix_f32(h, w.max_yaw_rate_rad_per_sec);
        mix_u8(h, w.enable_collision_adjust ? 1u : 0u);
        mix_u8(h, w.abort_on_obstruction ? 1u : 0u);
        mix_u8(h, w.snap_to_surface ? 1u : 0u);
        mix_u8(h, w.allow_step_up_sweep ? 1u : 0u);
        mix_u8(h, w.has_hand_ik_anchor ? 1u : 0u);
        mix_str(h, w.hand_ik_node_name);
        mix_f3(h, w.hand_ik_local_offset);
    }
    return h;
}

Status validate_motion_warp_track(const MotionWarpTrack& track) {
    if (track.version != kCurrentMotionWarpVersion) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            std::format("Unsupported .stwarp version {} (expected {})",
                        track.version, kCurrentMotionWarpVersion)));
    }
    if (track.name.empty() || track.name.size() > kMaxMotionWarpNameBytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "MotionWarpTrack name must be non-empty and <= 128 bytes"));
    }
    if (!is_finite_f(track.clip_duration_sec) ||
        track.clip_duration_sec <= 1e-5f ||
        track.clip_duration_sec > 3600.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "MotionWarpTrack clip_duration_sec must be finite in (1e-5, 3600]"));
    }
    if (track.windows.empty() || track.windows.size() > kMaxMotionWarpWindows) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            std::format("MotionWarpTrack must contain 1..{} windows", kMaxMotionWarpWindows)));
    }

    std::unordered_set<std::string> seen_names;
    std::vector<std::pair<float, float>> intervals;
    intervals.reserve(track.windows.size());

    for (size_t i = 0u; i < track.windows.size(); ++i) {
        const MotionWarpWindow& w = track.windows[i];
        if (w.name.empty() || w.name.size() > kMaxMotionWarpNameBytes) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window [{}] name must be non-empty and <= 128 bytes", i)));
        }
        if (!seen_names.insert(w.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Duplicate warp window name '{}'", w.name)));
        }
        if (w.target_name.empty() || w.target_name.size() > kMaxMotionWarpNameBytes) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' target_name must be non-empty and <= 128 bytes", w.name)));
        }
        if (!is_finite_f(w.start_time_sec) || !is_finite_f(w.end_time_sec)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' has non-finite start/end time", w.name)));
        }
        if (w.start_time_sec < 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' start_time_sec must be >= 0", w.name)));
        }
        if (w.end_time_sec <= w.start_time_sec + 1e-5f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' has inverted or zero-duration interval [{}, {}]",
                            w.name, w.start_time_sec, w.end_time_sec)));
        }
        if (w.end_time_sec > track.clip_duration_sec + 1e-4f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' end_time_sec ({}) exceeds clip_duration_sec ({})",
                            w.name, w.end_time_sec, track.clip_duration_sec)));
        }
        if (static_cast<uint8_t>(w.translation_mode) > static_cast<uint8_t>(WarpTranslationMode::SkewToTarget)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' has invalid translation_mode", w.name)));
        }
        if (static_cast<uint8_t>(w.rotation_mode) > static_cast<uint8_t>(WarpRotationMode::FaceTargetYaw)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' has invalid rotation_mode", w.name)));
        }
        if (!is_finite_f(w.min_translation_scale) ||
            w.min_translation_scale < 0.0f ||
            w.min_translation_scale > kMaxMotionWarpScaleLimit) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' min_translation_scale out of range", w.name)));
        }
        if (!is_finite_f(w.max_translation_scale) ||
            w.max_translation_scale < 1.0f ||
            w.max_translation_scale > kMaxMotionWarpScaleLimit ||
            w.max_translation_scale < w.min_translation_scale) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' max_translation_scale must be in [max(1, min_scale), {}]",
                            w.name, kMaxMotionWarpScaleLimit)));
        }
        if (!is_finite_f(w.max_warp_distance) ||
            w.max_warp_distance <= 1e-4f ||
            w.max_warp_distance > kMaxMotionWarpDistanceLimit) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' max_warp_distance must be in (1e-4, {}]",
                            w.name, kMaxMotionWarpDistanceLimit)));
        }
        if (!is_finite_f(w.max_yaw_rate_rad_per_sec) ||
            w.max_yaw_rate_rad_per_sec < 0.0f ||
            w.max_yaw_rate_rad_per_sec > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' max_yaw_rate_rad_per_sec out of range", w.name)));
        }
        if (!is_finite_f3(w.hand_ik_local_offset) ||
            w.hand_ik_node_name.size() > kMaxMotionWarpNameBytes) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Warp window '{}' has invalid hand IK metadata", w.name)));
        }
        intervals.emplace_back(w.start_time_sec, w.end_time_sec);
    }

    std::sort(intervals.begin(), intervals.end(),
              [](const std::pair<float, float>& a, const std::pair<float, float>& b) noexcept {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });
    for (size_t i = 1u; i < intervals.size(); ++i) {
        if (intervals[i].first < intervals[i - 1u].second - 1e-6f) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                std::format("Overlapping warp window intervals [{}, {}] and [{}, {}]",
                            intervals[i - 1u].first, intervals[i - 1u].second,
                            intervals[i].first, intervals[i].second)));
        }
    }
    return {};
}

// --- PhysicsWorld Collision-Aware Target Adjustment ---

MotionWarpCollisionResult adjust_warp_target_with_physics(
    const physics::PhysicsWorld& physics,
    Vec3 start_root_pos,
    Vec3 desired_target_root_pos,
    const MotionWarpCollisionConfig& cfg,
    bool snap_to_surface,
    bool allow_step_up_sweep) {
    MotionWarpCollisionResult out{};
    out.original_target = sanitize_vec3(desired_target_root_pos).to_float3();
    out.adjusted_target = sanitize_vec3(start_root_pos).to_float3();
    out.surface_normal = Float3{0.0f, 1.0f, 0.0f};
    out.status = WarpCollisionAdjustment::Obstructed;
    out.safe_to_warp = false;

    if (!is_finite_vec3(start_root_pos) || !is_finite_vec3(desired_target_root_pos) ||
        !is_finite_f(cfg.capsule_radius) || cfg.capsule_radius <= 1e-4f ||
        !is_finite_f(cfg.capsule_half_height) || cfg.capsule_half_height < 0.0f ||
        !is_finite_f(cfg.capsule_center_y_offset) ||
        !is_finite_f(cfg.wall_skin_width) || cfg.wall_skin_width < 0.0f ||
        !is_finite_f(cfg.surface_probe_up) || cfg.surface_probe_up < 0.0f ||
        !is_finite_f(cfg.surface_probe_down) || cfg.surface_probe_down < 0.0f ||
        !is_finite_f(cfg.max_walkable_slope_deg) ||
        !is_finite_f(cfg.min_clearance_ratio) ||
        cfg.min_clearance_ratio < 0.0f || cfg.min_clearance_ratio > 1.0f) {
        return out;
    }
    const Vec3 raw_span = desired_target_root_pos - start_root_pos;
    if (!is_finite_vec3(raw_span) || !is_finite_f(length(raw_span))) {
        return out;
    }

    const float skin = std::clamp(cfg.wall_skin_width, 0.005f, 0.25f);
    const float max_slope_deg = std::clamp(cfg.max_walkable_slope_deg, 1.0f, 89.0f);
    const float min_walkable_ny = std::cos(radians(max_slope_deg));
    const float min_clearance = std::clamp(cfg.min_clearance_ratio, 0.01f, 0.95f);
    const Vec3 center_offset(0.0f, cfg.capsule_center_y_offset, 0.0f);
    const physics::ColliderShape capsule =
        physics::ColliderShape::capsule(cfg.capsule_radius, cfg.capsule_half_height);

    physics::QueryFilter filter = cfg.query_filter;
    filter.include_triggers = false;

    Vec3 candidate = desired_target_root_pos;
    WarpCollisionAdjustment status = WarpCollisionAdjustment::Clear;
    Vec3 surface_normal(0.0f, 1.0f, 0.0f);
    physics::BodyHandle hit_body = physics::kInvalidBody;
    ecs::Entity hit_entity = ecs::Entity::null();

    // 1. Optional downward raycast to snap ledge/vault or grounded targets cleanly onto walkable surfaces.
    if (snap_to_surface) {
        const float probe_up = std::clamp(cfg.surface_probe_up, 0.1f, 1000.0f);
        const float probe_down = std::clamp(cfg.surface_probe_down, 0.1f, 1000.0f);
        const float probe_dist = probe_up + probe_down;
        const Vec3 ray_origin = candidate + Vec3(0.0f, probe_up, 0.0f);
        if (!is_finite_vec3(ray_origin) || !is_finite_f(probe_dist) || probe_dist <= 0.0f) {
            return out;
        }
        const physics::RaycastHit rhit = physics.raycast(
            ray_origin, Vec3(0.0f, -1.0f, 0.0f), probe_dist, filter);
        if (rhit.hit) {
            if (!is_finite_vec3(rhit.normal) || !is_finite_vec3(rhit.point) ||
                rhit.normal.y < min_walkable_ny) {
                out.surface_normal = sanitize_vec3(rhit.normal).to_float3();
                out.hit_body = rhit.body_handle;
                out.hit_entity = rhit.entity;
                return out; // Too steep -> Obstructed
            }
            candidate.y = rhit.point.y;
            surface_normal = rhit.normal;
            hit_body = rhit.body_handle;
            hit_entity = rhit.entity;
            status = WarpCollisionAdjustment::SnappedToSurface;
        } else if (cfg.require_walkable_surface) {
            return out; // No walkable floor below target -> Obstructed
        }
    }

    // 2. Sweep character capsule from start toward candidate (L-shape for upward ledge climbs, direct + wall slide otherwise).
    const Vec3 lift(0.0f, skin, 0.0f);
    const Vec3 start_center = start_root_pos + center_offset + lift;
    const Vec3 cand_center = candidate + center_offset + lift;
    const Vec3 delta_total = cand_center - start_center;
    const float dist_total = length(delta_total);
    if (!is_finite_vec3(start_center) || !is_finite_vec3(cand_center) ||
        !is_finite_vec3(delta_total) || !is_finite_f(dist_total)) {
        return out;
    }

    Vec3 adjusted = candidate;
    if (dist_total > 1e-4f) {
        if (allow_step_up_sweep && (candidate.y > start_root_pos.y + 1e-3f)) {
            // Stage A: vertical rise above character to catch low ceilings / overhangs.
            const float rise_y = candidate.y - start_root_pos.y;
            if (!is_finite_f(rise_y) || rise_y <= 0.0f) {
                return out;
            }
            const physics::SweepHit up_hit = physics.sweep_shape(
                capsule, start_center, Quat::identity(), Vec3(0.0f, 1.0f, 0.0f), rise_y, filter);
            if (up_hit.hit && (up_hit.started_overlapping || up_hit.distance < rise_y - skin)) {
                out.hit_body = up_hit.body_handle;
                out.hit_entity = up_hit.entity;
                out.surface_normal = sanitize_vec3(up_hit.normal).to_float3();
                return out; // Ceiling blocked -> Obstructed
            }

            // Stage B: horizontal sweep at target ledge elevation to catch pillars/walls blocking top.
            const Vec3 elevated_start(start_center.x, cand_center.y, start_center.z);
            const Vec3 horiz_delta = cand_center - elevated_start;
            const float horiz_dist = length(horiz_delta);
            if (!is_finite_vec3(horiz_delta) || !is_finite_f(horiz_dist)) {
                return out;
            }
            if (horiz_dist > 1e-4f) {
                const Vec3 horiz_dir = horiz_delta * (1.0f / horiz_dist);
                const physics::SweepHit fwd_hit = physics.sweep_shape(
                    capsule, elevated_start, Quat::identity(), horiz_dir, horiz_dist, filter);
                if (fwd_hit.hit) {
                    hit_body = fwd_hit.body_handle;
                    hit_entity = fwd_hit.entity;
                    surface_normal = fwd_hit.normal;
                    const float safe_d = std::max(0.0f, fwd_hit.distance - skin);
                    if (fwd_hit.started_overlapping || safe_d < horiz_dist * min_clearance) {
                        out.hit_body = hit_body;
                        out.hit_entity = hit_entity;
                        out.surface_normal = sanitize_vec3(surface_normal).to_float3();
                        return out; // Obstructed
                    }
                    adjusted = elevated_start + horiz_dir * safe_d - center_offset - lift;
                    status = WarpCollisionAdjustment::ClampedBeforeObstacle;
                }
            }
        } else {
            const Vec3 sweep_dir = delta_total * (1.0f / dist_total);
            const physics::SweepHit sw = physics.sweep_shape(
                capsule, start_center, Quat::identity(), sweep_dir, dist_total, filter);
            if (sw.hit) {
                hit_body = sw.body_handle;
                hit_entity = sw.entity;
                surface_normal = sw.normal;
                if (sw.started_overlapping) {
                    out.hit_body = hit_body;
                    out.hit_entity = hit_entity;
                    out.surface_normal = sanitize_vec3(surface_normal).to_float3();
                    return out;
                }
                const float safe_d = std::max(0.0f, sw.distance - skin);
                const Vec3 stop_center = start_center + sweep_dir * safe_d;

                // Attempt tangent slide along blocking wall.
                const Vec3 rem_vec = cand_center - stop_center;
                Vec3 slide_vec = rem_vec - sw.normal * dot(rem_vec, sw.normal);
                if (!allow_step_up_sweep) {
                    slide_vec.y = 0.0f;
                }
                const float slide_len = length(slide_vec);
                bool slid = false;
                if (is_finite_vec3(slide_vec) && is_finite_f(slide_len) && slide_len > 0.05f) {
                    const Vec3 slide_dir = slide_vec * (1.0f / slide_len);
                    const physics::SweepHit sw2 = physics.sweep_shape(
                        capsule, stop_center, Quat::identity(), slide_dir, slide_len, filter);
                    const float slide_travel = sw2.hit
                        ? std::max(0.0f, sw2.distance - skin)
                        : slide_len;
                    if (!sw2.started_overlapping && slide_travel > 0.05f) {
                        adjusted = stop_center + slide_dir * slide_travel - center_offset - lift;
                        status = WarpCollisionAdjustment::SlidAlongWall;
                        slid = true;
                    }
                }
                if (!slid) {
                    if (safe_d >= dist_total * min_clearance) {
                        adjusted = stop_center - center_offset - lift;
                        status = WarpCollisionAdjustment::ClampedBeforeObstacle;
                    } else {
                        out.hit_body = hit_body;
                        out.hit_entity = hit_entity;
                        out.surface_normal = sanitize_vec3(surface_normal).to_float3();
                        return out; // Completely obstructed right in front of character
                    }
                }
            }
        }
    }

    // 3. Final endpoint capsule clearance check via overlap_shape (guarantees zero solid-geometry clipping!).
    if (!is_finite_vec3(adjusted)) {
        return out;
    }
    {
        const physics::ColliderShape check_capsule = physics::ColliderShape::capsule(
            std::max(cfg.capsule_radius * 0.95f, 0.02f),
            std::max(cfg.capsule_half_height * 0.95f, 0.0f));
        const Vec3 check_center = adjusted + center_offset + lift;
        if (!is_finite_vec3(check_center)) {
            return out;
        }
        std::vector<physics::OverlapHit> overlaps;
        physics.overlap_shape(check_capsule, check_center, Quat::identity(), filter, overlaps);
        for (const physics::OverlapHit& ov : overlaps) {
            if (!ov.is_trigger && ov.penetration > skin) {
                out.hit_body = ov.body_handle;
                out.hit_entity = ov.entity;
                out.surface_normal = sanitize_vec3(ov.normal).to_float3();
                return out; // Endpoint penetrates solid geometry -> Obstructed!
            }
        }
    }

    out.status = status;
    out.adjusted_target = adjusted.to_float3();
    out.surface_normal = normalize_safe(surface_normal, Vec3(0.0f, 1.0f, 0.0f)).to_float3();
    out.hit_body = hit_body;
    out.hit_entity = hit_entity;
    out.safe_to_warp = true;
    return out;
}

// --- MotionWarpRuntimeState Hashing ---

uint64_t MotionWarpRuntimeState::compute_state_hash(const ecs::World* world) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u64(h, track_hash);
    mix_u8(h, enabled ? 1u : 0u);
    mix_u8(h, active ? 1u : 0u);
    mix_u8(h, auto_warp_root_motion ? 1u : 0u);
    mix_u32(h, active_window_index);
    mix_f32(h, current_time_sec);
    mix_f32(h, prev_time_sec);
    mix_u32(h, ticks_in_window);
    mix_u32(h, completed_warps);
    mix_u32(h, obstructed_warps);
    mix_u8(h, static_cast<uint8_t>(last_status));
    mix_u8(h, static_cast<uint8_t>(last_collision_status));
    mix_f3(h, window_start_pos);
    mix_quat(h, window_start_rot);
    mix_f3(h, last_resolved_target_pos);
    mix_quat(h, last_resolved_target_rot);
    mix_f3(h, last_warped_delta_pos);
    mix_quat(h, last_warped_delta_rot);
    mix_f3(h, accumulated_warp_offset);
    mix_u8(h, has_last_hand_ik ? 1u : 0u);
    mix_f3(h, last_hand_ik_world_pos);

    // Canonicalize target ordering by name for hashing
    std::vector<size_t> order(targets.size());
    for (size_t i = 0u; i < targets.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) noexcept {
        return targets[a].name < targets[b].name;
    });
    mix_u32(h, static_cast<uint32_t>(order.size()));
    for (size_t idx : order) {
        const MotionWarpTarget& t = targets[idx];
        mix_str(h, t.name);
        mix_f3(h, t.position);
        mix_quat(h, t.rotation);
        if (t.follow_entity.is_valid()) {
            if (world != nullptr && world->is_alive(t.follow_entity)) {
                if (const auto* pid = world->get<ecs::PersistentIdComponent>(t.follow_entity);
                    pid && pid->is_valid()) {
                    mix_u8(h, 1u);
                    mix_u64(h, pid->hi);
                    mix_u64(h, pid->lo);
                } else if (const auto* nc = world->get<ecs::NameComponent>(t.follow_entity);
                           nc && !nc->view().empty()) {
                    mix_u8(h, 2u);
                    mix_str(h, nc->view());
                } else {
                    mix_u8(h, 3u);
                    mix_u64(h, t.follow_entity.packed());
                }
            } else {
                mix_u8(h, 4u);
                mix_u64(h, t.follow_entity.packed());
            }
        } else {
            mix_u8(h, 0u);
        }
        mix_f3(h, t.local_offset);
        mix_quat(h, t.local_rot_offset);
        mix_u8(h, t.offset_in_target_space ? 1u : 0u);
        mix_u8(h, t.use_approach_offset ? 1u : 0u);
        mix_f32(h, t.approach_distance);
        mix_u8(h, t.has_facing_pos ? 1u : 0u);
        mix_f3(h, t.facing_pos);
        mix_u8(h, t.has_hand_ik_anchor ? 1u : 0u);
        mix_f3(h, t.hand_ik_world_pos);
        mix_u8(h, t.active ? 1u : 0u);
    }
    return h;
}

// --- MotionWarpInstance ---

MotionWarpInstance::MotionWarpInstance(MotionWarpTrack track) {
    (void)set_track(std::move(track));
}

Status MotionWarpInstance::set_track(MotionWarpTrack track) {
    if (auto st = validate_motion_warp_track(track); !st) {
        return st;
    }
    std::sort(track.windows.begin(), track.windows.end(),
              [](const MotionWarpWindow& a, const MotionWarpWindow& b) noexcept {
                  if (a.start_time_sec != b.start_time_sec) {
                      return a.start_time_sec < b.start_time_sec;
                  }
                  return a.name < b.name;
              });
    track_ = std::move(track);
    track_hash_ = compute_motion_warp_track_hash(track_);
    valid_ = true;
    reset_state();
    return {};
}

void MotionWarpInstance::reset_state() noexcept {
    const bool keep_auto = state_.auto_warp_root_motion;
    state_ = MotionWarpRuntimeState{};
    state_.track_hash = track_hash_;
    state_.enabled = true;
    state_.auto_warp_root_motion = keep_auto;
}

bool MotionWarpInstance::set_target(MotionWarpTarget target) {
    if (target.name.empty() || target.name.size() > kMaxMotionWarpNameBytes ||
        !is_finite_f3(target.position) || !is_finite_f3(target.local_offset) ||
        !is_finite_f(target.approach_distance) || target.approach_distance < 0.0f ||
        !is_finite_f3(target.facing_pos) || !is_finite_f3(target.hand_ik_world_pos)) {
        return false;
    }
    target.rotation = normalize_quat_safe(target.rotation);
    target.local_rot_offset = normalize_quat_safe(target.local_rot_offset);

    for (MotionWarpTarget& existing : state_.targets) {
        if (existing.name == target.name) {
            existing = std::move(target);
            return true;
        }
    }
    if (state_.targets.size() >= kMaxMotionWarpTargets) {
        return false;
    }
    state_.targets.push_back(std::move(target));
    std::sort(state_.targets.begin(), state_.targets.end(),
              [](const MotionWarpTarget& a, const MotionWarpTarget& b) noexcept {
                  return a.name < b.name;
              });
    return true;
}

bool MotionWarpInstance::remove_target(std::string_view name) noexcept {
    auto it = std::find_if(state_.targets.begin(), state_.targets.end(),
                           [&](const MotionWarpTarget& t) noexcept { return t.name == name; });
    if (it == state_.targets.end()) {
        return false;
    }
    state_.targets.erase(it);
    return true;
}

void MotionWarpInstance::clear_targets() noexcept {
    state_.targets.clear();
}

const MotionWarpTarget* MotionWarpInstance::find_target(std::string_view name) const noexcept {
    for (const MotionWarpTarget& t : state_.targets) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

MotionWarpTarget* MotionWarpInstance::find_target(std::string_view name) noexcept {
    for (MotionWarpTarget& t : state_.targets) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

uint32_t MotionWarpInstance::find_window_for_interval(float prev_t, float curr_t) const noexcept {
    if (!valid_ || !is_finite_f(prev_t) || !is_finite_f(curr_t) || curr_t <= prev_t + 1e-7f) {
        return UINT32_MAX;
    }
    for (uint32_t i = 0u; i < static_cast<uint32_t>(track_.windows.size()); ++i) {
        const MotionWarpWindow& w = track_.windows[i];
        const float seg_t0 = std::max(prev_t, w.start_time_sec);
        const float seg_t1 = std::min(curr_t, w.end_time_sec);
        if (seg_t1 > seg_t0 + 1e-7f) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool MotionWarpInstance::resolve_target_world(const MotionWarpTarget& tgt,
                                              Vec3 char_pos,
                                              const ecs::World* world,
                                              Vec3& out_pos,
                                              Quat& out_rot,
                                              Vec3& out_facing_pos,
                                              bool& out_has_hand_ik,
                                              Vec3& out_hand_ik) const noexcept {
    if (!tgt.active) {
        return false;
    }
    if (!is_finite_quat(tgt.rotation) || !is_finite_quat(tgt.local_rot_offset)) {
        return false;
    }
    Vec3 base_pos(tgt.position);
    Quat base_rot = normalize_quat_safe(tgt.rotation);
    bool followed_live = false;
    if (tgt.follow_entity.is_valid() && world != nullptr) {
        if (!world->is_alive(tgt.follow_entity)) {
            return false;
        }
        const auto* tf = world->get<ecs::TransformComponent>(tgt.follow_entity);
        if (!tf || !is_finite_f3(tf->position) || !is_finite_quat(tf->rotation)) {
            return false;
        }
        base_pos = Vec3(tf->position);
        base_rot = normalize_quat_safe(tf->rotation);
        followed_live = true;
    }
    if (!is_finite_vec3(base_pos) || !is_finite_f3(tgt.local_offset)) {
        return false;
    }

    const Quat rot_off = normalize_quat_safe(tgt.local_rot_offset);
    if (tgt.use_approach_offset) {
        const Vec3 to_base = base_pos - char_pos;
        const Vec3 flat(to_base.x, 0.0f, to_base.z);
        Vec3 approach_dir = Vec3(0.0f, 0.0f, 1.0f);
        if (length_sq(flat) > 1e-8f) {
            approach_dir = normalize(flat);
        } else {
            const Vec3 bfwd = base_rot.rotate(Vec3(0.0f, 0.0f, 1.0f));
            approach_dir = normalize_safe(Vec3(bfwd.x, 0.0f, bfwd.z), Vec3(0.0f, 0.0f, 1.0f));
        }
        const Vec3 right = normalize_safe(cross(Vec3(0.0f, 1.0f, 0.0f), approach_dir), Vec3(1.0f, 0.0f, 0.0f));
        const float dist_off = std::max(0.0f, tgt.approach_distance);
        out_pos = base_pos - approach_dir * dist_off +
                  right * tgt.local_offset.x +
                  Vec3(0.0f, tgt.local_offset.y, 0.0f);
        out_rot = (Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), std::atan2(approach_dir.x, approach_dir.z)) *
                   rot_off).normalized();
        out_facing_pos = base_pos;
    } else if (tgt.offset_in_target_space) {
        out_pos = base_pos + base_rot.rotate(Vec3(tgt.local_offset));
        out_rot = normalize_quat_safe(base_rot * rot_off);
        out_facing_pos = (!followed_live && tgt.has_facing_pos && is_finite_f3(tgt.facing_pos))
            ? Vec3(tgt.facing_pos)
            : base_pos;
    } else {
        out_pos = base_pos + Vec3(tgt.local_offset);
        out_rot = normalize_quat_safe(base_rot * rot_off);
        out_facing_pos = (!followed_live && tgt.has_facing_pos && is_finite_f3(tgt.facing_pos))
            ? Vec3(tgt.facing_pos)
            : base_pos;
    }

    out_has_hand_ik = tgt.has_hand_ik_anchor && is_finite_f3(tgt.hand_ik_world_pos);
    out_hand_ik = out_has_hand_ik ? Vec3(tgt.hand_ik_world_pos) : Vec3::zero();
    return is_finite_vec3(out_pos) && is_finite_vec3(out_facing_pos);
}

MotionWarpStepResult MotionWarpInstance::step(const MotionWarpStepInput& input) {
    MotionWarpStepResult res{};
    const Vec3 char_pos = sanitize_vec3(input.character_world_pos);
    const Quat char_rot = normalize_quat_safe(input.character_world_rot);
    const RootMotionDelta clip_step = sanitize_root_motion(input.clip_step_local);
    const RootMotionDelta clip_rem = sanitize_root_motion(input.clip_remaining_local);

    const Vec3 unwarped_world_pos = char_rot.rotate(clip_step.delta_pos);
    const Quat unwarped_world_rot =
        normalize_quat_safe(char_rot * clip_step.delta_rot * char_rot.conjugate());

    res.world_delta_pos = unwarped_world_pos;
    res.world_delta_rot = unwarped_world_rot;
    res.local_root_motion = clip_step;

    if (!valid_ || !state_.enabled) {
        state_.last_status = WarpEvaluationStatus::Inactive;
        state_.active = false;
        return res;
    }
    if (!is_finite_f(input.prev_time_sec) || !is_finite_f(input.curr_time_sec) ||
        !is_finite_vec3(input.character_world_pos) || !is_finite_quat(input.character_world_rot)) {
        state_.last_status = WarpEvaluationStatus::Inactive;
        state_.active = false;
        res.world_delta_pos = Vec3::zero();
        res.world_delta_rot = Quat::identity();
        res.local_root_motion = RootMotionDelta::identity();
        return res;
    }

    // Treat zero-dt / negative-dt / paused ticks as a pure no-op preserving active window state.
    const float prev_t = std::max(0.0f, input.prev_time_sec);
    const float curr_t_clamped = std::max(0.0f, input.curr_time_sec);
    if (input.curr_time_sec <= input.prev_time_sec + 1e-7f || curr_t_clamped <= prev_t + 1e-7f) {
        res.status = state_.active ? WarpEvaluationStatus::Active : WarpEvaluationStatus::Inactive;
        res.collision_status = state_.last_collision_status;
        res.active_window_index = state_.active_window_index;
        res.world_delta_pos = Vec3::zero();
        res.world_delta_rot = Quat::identity();
        res.local_root_motion = RootMotionDelta::identity();
        if (state_.active) {
            res.resolved_target_pos = Vec3(state_.last_resolved_target_pos);
            res.resolved_target_rot = state_.last_resolved_target_rot;
            res.has_hand_ik_world_pos = state_.has_last_hand_ik;
            res.hand_ik_world_pos = Vec3(state_.last_hand_ik_world_pos);
            res.hand_ik_weight = state_.has_last_hand_ik ? 1.0f : 0.0f;
        }
        return res;
    }

    const float last_prev_t = state_.prev_time_sec;
    const float curr_t = curr_t_clamped;
    state_.prev_time_sec = prev_t;
    state_.current_time_sec = curr_t;

    const uint32_t win_idx = find_window_for_interval(prev_t, curr_t);
    if (win_idx == UINT32_MAX || win_idx >= track_.windows.size()) {
        state_.active = false;
        state_.active_window_index = UINT32_MAX;
        state_.last_status = WarpEvaluationStatus::Inactive;
        state_.has_last_hand_ik = false;
        return res;
    }

    const MotionWarpWindow& win = track_.windows[win_idx];
    const float seg_t0 = std::clamp(prev_t, win.start_time_sec, win.end_time_sec);
    const float seg_t1 = std::clamp(curr_t, win.start_time_sec, win.end_time_sec);
    const float rem_time = win.end_time_sec - seg_t0;
    const float step_time = seg_t1 - seg_t0;
    if (rem_time <= 1e-7f || step_time <= 1e-7f) {
        state_.last_status = WarpEvaluationStatus::Inactive;
        return res;
    }

    // Track window entry so max_warp_distance clamps cleanly from window start.
    const bool restarting_window =
        (state_.ticks_in_window > 0u && seg_t0 <= win.start_time_sec + 1e-6f && prev_t < last_prev_t);
    if (!state_.active || state_.active_window_index != win_idx || restarting_window) {
        state_.active_window_index = win_idx;
        state_.ticks_in_window = 0u;
        state_.window_start_pos = char_pos.to_float3();
        state_.window_start_rot = char_rot;
        state_.accumulated_warp_offset = Float3{0.0f, 0.0f, 0.0f};
    }

    const MotionWarpTarget* tgt = find_target(win.target_name);
    if (!tgt || !tgt->active) {
        state_.active = false;
        state_.last_status = WarpEvaluationStatus::TargetMissing;
        state_.has_last_hand_ik = false;
        res.status = WarpEvaluationStatus::TargetMissing;
        res.active_window_index = win_idx;
        return res;
    }

    Vec3 raw_target_pos = Vec3::zero();
    Quat target_rot = Quat::identity();
    Vec3 facing_pos = Vec3::zero();
    bool has_hand_ik = false;
    Vec3 hand_ik_pos = Vec3::zero();
    if (!resolve_target_world(*tgt, char_pos, input.world,
                              raw_target_pos, target_rot, facing_pos, has_hand_ik, hand_ik_pos)) {
        state_.active = false;
        state_.last_status = WarpEvaluationStatus::TargetMissing;
        state_.has_last_hand_ik = false;
        res.status = WarpEvaluationStatus::TargetMissing;
        res.active_window_index = win_idx;
        return res;
    }

    // Clamp target within window's max_warp_distance relative to window start & current pos.
    Vec3 eff_target_pos = raw_target_pos;
    bool clamped = false;
    {
        auto clamp_from_origin = [&](Vec3 origin) {
            Vec3 delta = eff_target_pos - origin;
            if (win.ignore_y_axis) {
                delta.y = 0.0f;
            }
            const float d = length(delta);
            if (!is_finite_vec3(delta) || !is_finite_f(d)) {
                const float m = std::max({std::abs(delta.x), std::abs(delta.y), std::abs(delta.z)});
                if (!is_finite_f(m) || m <= 1e-6f) {
                    eff_target_pos.x = origin.x;
                    eff_target_pos.z = origin.z;
                    if (!win.ignore_y_axis) {
                        eff_target_pos.y = origin.y;
                    }
                } else {
                    const Vec3 unit = normalize_safe(delta * (1.0f / m), Vec3(0.0f, 0.0f, 1.0f));
                    eff_target_pos.x = origin.x + unit.x * win.max_warp_distance;
                    eff_target_pos.z = origin.z + unit.z * win.max_warp_distance;
                    if (!win.ignore_y_axis) {
                        eff_target_pos.y = origin.y + unit.y * win.max_warp_distance;
                    }
                }
                clamped = true;
            } else if (d > win.max_warp_distance && d > 1e-6f) {
                const Vec3 limited = delta * (win.max_warp_distance / d);
                eff_target_pos.x = origin.x + limited.x;
                eff_target_pos.z = origin.z + limited.z;
                if (!win.ignore_y_axis) {
                    eff_target_pos.y = origin.y + limited.y;
                }
                clamped = true;
            }
        };
        clamp_from_origin(Vec3(state_.window_start_pos));
        clamp_from_origin(char_pos);
    }

    // Optional PhysicsWorld collision-aware target adjustment.
    // For upward step-up/ledge vaults, sweep from window_start_pos so the character's capsule
    // passing across the ledge lip mid-vault does not falsely self-obstruct against the ledge face.
    WarpCollisionAdjustment col_status = WarpCollisionAdjustment::Clear;
    bool suppress_translation_warp = false;
    if (win.enable_collision_adjust && input.physics != nullptr) {
        const MotionWarpCollisionConfig& ccfg =
            (input.collision_cfg != nullptr) ? *input.collision_cfg : collision_cfg_;
        const Vec3 sweep_origin = win.allow_step_up_sweep ? Vec3(state_.window_start_pos) : char_pos;
        const MotionWarpCollisionResult cres = adjust_warp_target_with_physics(
            *input.physics, sweep_origin, eff_target_pos, ccfg,
            win.snap_to_surface, win.allow_step_up_sweep);
        col_status = cres.status;
        if (!cres.safe_to_warp) {
            const bool already_obstructed =
                (state_.ticks_in_window > 0u &&
                 state_.last_collision_status == WarpCollisionAdjustment::Obstructed);
            state_.last_collision_status = WarpCollisionAdjustment::Obstructed;
            if (win.abort_on_obstruction) {
                state_.active = false;
                state_.last_status = WarpEvaluationStatus::Obstructed;
                ++state_.obstructed_warps;
                state_.has_last_hand_ik = false;
                res.status = WarpEvaluationStatus::Obstructed;
                res.collision_status = WarpCollisionAdjustment::Obstructed;
                res.active_window_index = win_idx;
                res.world_delta_pos = Vec3::zero();
                res.world_delta_rot = Quat::identity();
                res.local_root_motion = RootMotionDelta::identity();
                return res;
            }
            // Non-aborting obstruction: clamp translation safely to current position and clear
            // hand IK so the actor never warps or reaches into solid geometry.
            if (!already_obstructed) {
                ++state_.obstructed_warps;
            }
            eff_target_pos = char_pos;
            suppress_translation_warp = true;
            has_hand_ik = false;
            clamped = true;
        } else {
            eff_target_pos = Vec3(cres.adjusted_target);
            if (col_status == WarpCollisionAdjustment::SlidAlongWall ||
                col_status == WarpCollisionAdjustment::ClampedBeforeObstacle) {
                clamped = true;
            }
        }
    }

    // Compute hand IK world position (target override OR window offset relative to resolved target).
    if (!suppress_translation_warp && !has_hand_ik && win.has_hand_ik_anchor) {
        has_hand_ik = true;
        hand_ik_pos = eff_target_pos + target_rot.rotate(Vec3(win.hand_ik_local_offset));
    }

    const bool finished_window = (seg_t1 >= win.end_time_sec - 1e-5f);
    const float frac_time = finished_window ? 1.0f : std::clamp(step_time / rem_time, 0.0f, 1.0f);
    const Vec3 clip_step_world = unwarped_world_pos;
    const Vec3 clip_rem_world = finished_window ? clip_step_world : char_rot.rotate(clip_rem.delta_pos);
    Vec3 rem_target_world = eff_target_pos - char_pos;
    if (win.ignore_y_axis) {
        rem_target_world.y = clip_rem_world.y;
    }

    // --- 1. Translation Warping ---
    Vec3 warped_world_pos = clip_step_world;
    if (suppress_translation_warp) {
        warped_world_pos = Vec3::zero();
    } else switch (win.translation_mode) {
        case WarpTranslationMode::None:
            warped_world_pos = clip_step_world;
            break;

        case WarpTranslationMode::UniformScale: {
            if (win.ignore_y_axis) {
                const Vec3 c_step_xz(clip_step_world.x, 0.0f, clip_step_world.z);
                const Vec3 c_rem_xz(clip_rem_world.x, 0.0f, clip_rem_world.z);
                const Vec3 r_tgt_xz(rem_target_world.x, 0.0f, rem_target_world.z);
                const float l_clip = length(c_rem_xz);
                const float l_tgt = length(r_tgt_xz);
                Vec3 step_xz = Vec3::zero();
                if (l_tgt <= 1e-6f) {
                    step_xz = Vec3::zero();
                } else if (l_clip > 1e-5f) {
                    const float raw_scale = l_tgt / l_clip;
                    float scale = std::clamp(raw_scale, win.min_translation_scale, win.max_translation_scale);
                    if (raw_scale > win.max_translation_scale || raw_scale < win.min_translation_scale) {
                        clamped = true;
                    }
                    const float yaw_clip = std::atan2(c_rem_xz.x, c_rem_xz.z);
                    const float yaw_tgt = std::atan2(r_tgt_xz.x, r_tgt_xz.z);
                    const float yaw_align = wrap_angle_pi(yaw_tgt - yaw_clip);
                    step_xz = rotate_xz_yaw(c_step_xz, yaw_align) * scale;
                } else {
                    step_xz = r_tgt_xz * frac_time;
                }
                warped_world_pos = Vec3(step_xz.x, clip_step_world.y, step_xz.z);
            } else {
                const float l_clip = length(clip_rem_world);
                const float l_tgt = length(rem_target_world);
                if (l_tgt <= 1e-6f) {
                    warped_world_pos = Vec3::zero();
                } else if (l_clip > 1e-5f) {
                    const float raw_scale = l_tgt / l_clip;
                    const float scale = std::clamp(raw_scale, win.min_translation_scale, win.max_translation_scale);
                    if (raw_scale > win.max_translation_scale || raw_scale < win.min_translation_scale) {
                        clamped = true;
                    }
                    const Vec3 d_clip = clip_rem_world * (1.0f / l_clip);
                    const Vec3 d_tgt = rem_target_world * (1.0f / l_tgt);
                    const Quat q_align = quat_from_to_unit(d_clip, d_tgt, Vec3(0.0f, 1.0f, 0.0f));
                    warped_world_pos = q_align.rotate(clip_step_world) * scale;
                } else {
                    warped_world_pos = rem_target_world * frac_time;
                }
            }
            break;
        }

        case WarpTranslationMode::AdditiveOffset: {
            Vec3 err_rem = rem_target_world - clip_rem_world;
            if (win.ignore_y_axis) {
                err_rem.y = 0.0f;
            }
            warped_world_pos = clip_step_world + err_rem * frac_time;
            if (win.ignore_y_axis) {
                warped_world_pos.y = clip_step_world.y;
            }
            break;
        }

        case WarpTranslationMode::SkewToTarget: {
            // Horizontal XZ component: 2D similarity scale + direction alignment
            const Vec3 c_step_xz(clip_step_world.x, 0.0f, clip_step_world.z);
            const Vec3 c_rem_xz(clip_rem_world.x, 0.0f, clip_rem_world.z);
            const Vec3 r_tgt_xz(rem_target_world.x, 0.0f, rem_target_world.z);
            const float l_clip_xz = length(c_rem_xz);
            const float l_tgt_xz = length(r_tgt_xz);
            Vec3 step_xz = Vec3::zero();
            if (l_tgt_xz <= 1e-6f) {
                step_xz = Vec3::zero();
            } else if (l_clip_xz > 1e-5f) {
                const float raw_s = l_tgt_xz / l_clip_xz;
                const float s_xz = std::clamp(raw_s, win.min_translation_scale, win.max_translation_scale);
                if (raw_s > win.max_translation_scale || raw_s < win.min_translation_scale) {
                    clamped = true;
                }
                const float yaw_clip = std::atan2(c_rem_xz.x, c_rem_xz.z);
                const float yaw_tgt = std::atan2(r_tgt_xz.x, r_tgt_xz.z);
                const float yaw_align = wrap_angle_pi(yaw_tgt - yaw_clip);
                step_xz = rotate_xz_yaw(c_step_xz, yaw_align) * s_xz;
            } else {
                step_xz = r_tgt_xz * frac_time;
            }

            // Vertical Y component: independent scale (or additive skew if clip has no vertical arc), or untouched if ignore_y_axis
            float step_y = clip_step_world.y;
            if (!win.ignore_y_axis) {
                const float c_rem_y = clip_rem_world.y;
                const float r_tgt_y = rem_target_world.y;
                if (std::abs(c_rem_y) > 1e-4f && (c_rem_y * r_tgt_y >= 0.0f)) {
                    const float raw_sy = r_tgt_y / c_rem_y;
                    const float s_y = std::clamp(raw_sy, win.min_translation_scale, win.max_translation_scale);
                    if (raw_sy > win.max_translation_scale || raw_sy < win.min_translation_scale) {
                        clamped = true;
                    }
                    step_y = clip_step_world.y * s_y;
                } else {
                    step_y = clip_step_world.y + (r_tgt_y - c_rem_y) * frac_time;
                }
            }
            warped_world_pos = Vec3(step_xz.x, step_y, step_xz.z);
            break;
        }
    }

    // --- 2. Rotation Warping (Zero 180-deg Singularity) ---
    Quat warped_world_rot = unwarped_world_rot;
    const float max_step_ang = (win.max_yaw_rate_rad_per_sec > 1e-6f)
        ? (win.max_yaw_rate_rad_per_sec * step_time)
        : 0.0f;

    switch (win.rotation_mode) {
        case WarpRotationMode::None:
            warped_world_rot = unwarped_world_rot;
            break;

        case WarpRotationMode::ShortestArc: {
            const Quat rem_rot = normalize_quat_safe(target_rot * char_rot.conjugate());
            warped_world_rot = slerp_from_identity(rem_rot, frac_time, max_step_ang, &clamped);
            break;
        }

        case WarpRotationMode::FaceTargetYaw: {
            // Evaluate facing vector from landing endpoint when distinct from facing_pos
            // (so strike offsets & shrine stand points converge to exact target facing at t_end),
            // falling back to current character position when facing_pos coincides with target pos.
            Vec3 to_face = facing_pos - eff_target_pos;
            float horiz = std::hypot(to_face.x, to_face.z);
            if (!std::isfinite(horiz) || horiz <= 1e-4f) {
                to_face = facing_pos - char_pos;
                horiz = std::hypot(to_face.x, to_face.z);
            }
            float desired_yaw = extract_yaw_rad(target_rot);
            if (std::isfinite(horiz) && horiz > 1e-5f) {
                desired_yaw = std::atan2(to_face.x, to_face.z);
            }
            const float cur_yaw = extract_yaw_rad(char_rot);
            const float yaw_diff = wrap_angle_pi(desired_yaw - cur_yaw);
            float step_yaw = yaw_diff * frac_time;
            if (max_step_ang > 1e-6f) {
                if (step_yaw > max_step_ang) { step_yaw = max_step_ang; clamped = true; }
                else if (step_yaw < -max_step_ang) { step_yaw = -max_step_ang; clamped = true; }
            }
            warped_world_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), step_yaw).normalized();
            break;
        }
    }

    warped_world_pos = sanitize_vec3(warped_world_pos);
    warped_world_rot = normalize_quat_safe(warped_world_rot);

    // Express warped world delta in character-local RootMotionDelta form.
    const Quat inv_char_rot = char_rot.conjugate();
    const RootMotionDelta local_rm{
        sanitize_vec3(inv_char_rot.rotate(warped_world_pos)),
        normalize_quat_safe(inv_char_rot * warped_world_rot * char_rot)
    };

    state_.active = !finished_window;
    state_.active_window_index = finished_window ? UINT32_MAX : win_idx;
    ++state_.ticks_in_window;
    if (finished_window) {
        ++state_.completed_warps;
    }
    state_.last_status = finished_window ? WarpEvaluationStatus::Completed : WarpEvaluationStatus::Active;
    state_.last_collision_status = col_status;
    state_.last_resolved_target_pos = eff_target_pos.to_float3();
    state_.last_resolved_target_rot = target_rot;
    state_.last_warped_delta_pos = warped_world_pos.to_float3();
    state_.last_warped_delta_rot = warped_world_rot;
    state_.accumulated_warp_offset = sanitize_vec3(
        Vec3(state_.accumulated_warp_offset) + (warped_world_pos - clip_step_world)).to_float3();
    state_.has_last_hand_ik = has_hand_ik;
    state_.last_hand_ik_world_pos = has_hand_ik ? hand_ik_pos.to_float3() : Float3{0.0f, 0.0f, 0.0f};

    res.status = state_.last_status;
    res.collision_status = col_status;
    res.active_window_index = win_idx;
    res.warped = true;
    res.clamped = clamped;
    res.world_delta_pos = warped_world_pos;
    res.world_delta_rot = warped_world_rot;
    res.local_root_motion = local_rm;
    res.resolved_target_pos = eff_target_pos;
    res.resolved_target_rot = target_rot;
    res.has_hand_ik_world_pos = has_hand_ik;
    res.hand_ik_world_pos = hand_ik_pos;
    res.hand_ik_weight = has_hand_ik ? 1.0f : 0.0f;
    return res;
}

MotionWarpStepResult MotionWarpInstance::step_with_clip(
    const AnimationClip& clip,
    const Skeleton& skel,
    const RootMotionConfig& rm_cfg,
    float prev_time_sec,
    float curr_time_sec,
    Vec3 character_world_pos,
    Quat character_world_rot,
    const ecs::World* world,
    const physics::PhysicsWorld* physics) {
    const float prev_t = is_finite_f(prev_time_sec) ? std::max(0.0f, prev_time_sec) : 0.0f;
    const float curr_t = is_finite_f(curr_time_sec) ? std::max(prev_t, curr_time_sec) : prev_t;

    const uint32_t win_idx = find_window_for_interval(prev_t, curr_t);
    if (win_idx == UINT32_MAX || win_idx >= track_.windows.size()) {
        MotionWarpStepInput in{};
        in.prev_time_sec = prev_t;
        in.curr_time_sec = curr_t;
        in.character_world_pos = character_world_pos;
        in.character_world_rot = character_world_rot;
        in.clip_step_local = extract_clip_root_motion(clip, skel, prev_t, curr_t, false, rm_cfg);
        in.clip_remaining_local = in.clip_step_local;
        in.world = world;
        in.physics = physics;
        return step(in);
    }

    const MotionWarpWindow& win = track_.windows[win_idx];
    const float seg_t0 = std::clamp(prev_t, win.start_time_sec, win.end_time_sec);
    const float seg_t1 = std::clamp(curr_t, win.start_time_sec, win.end_time_sec);

    // Unwarped pre-window slice if tick straddles window start
    Vec3 pos = sanitize_vec3(character_world_pos);
    Quat rot = normalize_quat_safe(character_world_rot);
    RootMotionDelta pre_rm = RootMotionDelta::identity();
    Vec3 pre_world_pos = Vec3::zero();
    Quat pre_world_rot = Quat::identity();
    if (seg_t0 > prev_t + 1e-6f) {
        pre_rm = sanitize_root_motion(extract_clip_root_motion(clip, skel, prev_t, seg_t0, false, rm_cfg));
        pre_world_pos = rot.rotate(pre_rm.delta_pos);
        pre_world_rot = normalize_quat_safe(rot * pre_rm.delta_rot * rot.conjugate());
        pos = pos + pre_world_pos;
        rot = apply_root_motion_rotation(rot, pre_rm);
    }

    MotionWarpStepInput in{};
    in.prev_time_sec = seg_t0;
    in.curr_time_sec = seg_t1;
    in.character_world_pos = pos;
    in.character_world_rot = rot;
    in.clip_step_local = extract_clip_root_motion(clip, skel, seg_t0, seg_t1, false, rm_cfg);
    in.clip_remaining_local = extract_clip_root_motion(clip, skel, seg_t0, win.end_time_sec, false, rm_cfg);
    in.world = world;
    in.physics = physics;
    MotionWarpStepResult res = step(in);

    // Unwarped post-window slice if tick straddles window end
    RootMotionDelta post_rm = RootMotionDelta::identity();
    Vec3 post_world_pos = Vec3::zero();
    Quat post_world_rot = Quat::identity();
    if (curr_t > seg_t1 + 1e-6f && res.status != WarpEvaluationStatus::Obstructed) {
        const Quat after_win_rot = normalize_quat_safe(res.world_delta_rot * rot);
        post_rm = sanitize_root_motion(extract_clip_root_motion(clip, skel, seg_t1, curr_t, false, rm_cfg));
        post_world_pos = after_win_rot.rotate(post_rm.delta_pos);
        post_world_rot = normalize_quat_safe(after_win_rot * post_rm.delta_rot * after_win_rot.conjugate());
    }

    if (seg_t0 > prev_t + 1e-6f || curr_t > seg_t1 + 1e-6f) {
        res.world_delta_pos = pre_world_pos + res.world_delta_pos + post_world_pos;
        res.world_delta_rot = normalize_quat_safe(post_world_rot * res.world_delta_rot * pre_world_rot);
        RootMotionDelta total_local = compose_root_motion(pre_rm, res.local_root_motion);
        total_local = compose_root_motion(total_local, post_rm);
        res.local_root_motion = total_local;
    }
    return res;
}

bool MotionWarpInstance::apply_hand_ik_to_control_rig(ControlRigInstance& rig,
                                                      std::string_view fallback_node_name,
                                                      float weight) const noexcept {
    if (!rig.is_valid() || !state_.has_last_hand_ik || !is_finite_f3(state_.last_hand_ik_world_pos)) {
        return false;
    }
    std::string_view node_name = fallback_node_name;
    if (state_.active_window_index < track_.windows.size() &&
        !track_.windows[state_.active_window_index].hand_ik_node_name.empty()) {
        node_name = track_.windows[state_.active_window_index].hand_ik_node_name;
    } else if (node_name.empty()) {
        for (const MotionWarpWindow& w : track_.windows) {
            if (w.has_hand_ik_anchor && !w.hand_ik_node_name.empty()) {
                node_name = w.hand_ik_node_name;
                break;
            }
        }
    }
    if (node_name.empty()) {
        return false;
    }
    return rig.set_node_target(node_name, Vec3(state_.last_hand_ik_world_pos), std::nullopt,
                               std::clamp(weight, 0.0f, 1.0f));
}

MotionWarpRuntimeState MotionWarpInstance::capture_state() const {
    return state_;
}

void MotionWarpInstance::restore_state(const MotionWarpRuntimeState& state) {
    if (valid_ && state.track_hash != 0ULL && state.track_hash != track_hash_) {
        reset_state();
        return;
    }
    state_ = state;
    state_.track_hash = valid_ ? track_hash_ : state.track_hash;
    if (state_.active_window_index != UINT32_MAX &&
        state_.active_window_index >= track_.windows.size()) {
        state_.active_window_index = UINT32_MAX;
        state_.active = false;
    }
    if (!is_finite_f(state_.current_time_sec) || state_.current_time_sec < 0.0f) state_.current_time_sec = 0.0f;
    if (!is_finite_f(state_.prev_time_sec) || state_.prev_time_sec < 0.0f) state_.prev_time_sec = 0.0f;
    auto preserve_unit_quat = [](Quat q) noexcept -> Quat {
        if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
            return Quat::identity();
        }
        const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if (!std::isfinite(l2) || l2 <= 1e-12f) {
            return Quat::identity();
        }
        return (std::abs(l2 - 1.0f) <= 1e-3f) ? q : normalize_quat_safe(q);
    };
    state_.window_start_pos = sanitize_vec3(Vec3(state_.window_start_pos)).to_float3();
    state_.window_start_rot = preserve_unit_quat(state_.window_start_rot);
    state_.last_resolved_target_pos = sanitize_vec3(Vec3(state_.last_resolved_target_pos)).to_float3();
    state_.last_resolved_target_rot = preserve_unit_quat(state_.last_resolved_target_rot);
    state_.last_warped_delta_pos = sanitize_vec3(Vec3(state_.last_warped_delta_pos)).to_float3();
    state_.last_warped_delta_rot = preserve_unit_quat(state_.last_warped_delta_rot);
    state_.accumulated_warp_offset = sanitize_vec3(Vec3(state_.accumulated_warp_offset)).to_float3();
    state_.last_hand_ik_world_pos = sanitize_vec3(Vec3(state_.last_hand_ik_world_pos)).to_float3();
    if (state_.targets.size() > kMaxMotionWarpTargets) {
        state_.targets.resize(kMaxMotionWarpTargets);
    }
    for (MotionWarpTarget& t : state_.targets) {
        t.position = sanitize_vec3(Vec3(t.position)).to_float3();
        t.rotation = preserve_unit_quat(t.rotation);
        t.local_offset = sanitize_vec3(Vec3(t.local_offset)).to_float3();
        t.local_rot_offset = preserve_unit_quat(t.local_rot_offset);
        t.facing_pos = sanitize_vec3(Vec3(t.facing_pos)).to_float3();
        t.hand_ik_world_pos = sanitize_vec3(Vec3(t.hand_ik_world_pos)).to_float3();
        if (!is_finite_f(t.approach_distance) || t.approach_distance < 0.0f) {
            t.approach_distance = 0.0f;
        }
    }
    std::sort(state_.targets.begin(), state_.targets.end(),
              [](const MotionWarpTarget& a, const MotionWarpTarget& b) noexcept {
                  return a.name < b.name;
              });
}

uint64_t MotionWarpInstance::compute_state_hash(const ecs::World* world) const noexcept {
    return state_.compute_state_hash(world);
}

// --- ContextualInteractionSolver ---

ContextualInteractionPlan ContextualInteractionSolver::prepare_ledge_vault(
    const LedgeVaultRequest& req,
    const physics::PhysicsWorld* physics) {
    ContextualInteractionPlan plan{};
    plan.kind = ContextualInteractionKind::LedgeVault;
    if (!is_finite_vec3(req.character_pos) || !is_finite_quat(req.character_rot) ||
        !is_finite_vec3(req.ledge_anchor_pos) || !is_finite_vec3(req.ledge_outward_normal) ||
        !is_finite_f(req.landing_inset_m) ||
        !is_finite_f(req.hand_lip_height_offset) || !is_finite_f(req.hand_lateral_offset) ||
        !is_finite_f(req.max_warp_distance) || req.max_warp_distance <= 1e-4f) {
        return plan;
    }

    const Vec3 horiz_out = normalize_safe(
        Vec3(req.ledge_outward_normal.x, 0.0f, req.ledge_outward_normal.z),
        Vec3(0.0f, 0.0f, -1.0f));
    const Vec3 into_ledge = -horiz_out;
    const Vec3 right = normalize_safe(cross(Vec3(0.0f, 1.0f, 0.0f), into_ledge), Vec3(1.0f, 0.0f, 0.0f));

    const Vec3 desired_landing = req.ledge_anchor_pos + into_ledge * std::max(0.0f, req.landing_inset_m);
    const float vault_dist = length(desired_landing - req.character_pos);
    if (!is_finite_vec3(desired_landing) || !is_finite_f(vault_dist) || vault_dist > req.max_warp_distance) {
        plan.collision.status = WarpCollisionAdjustment::Obstructed;
        plan.collision.safe_to_warp = false;
        return plan;
    }

    Vec3 final_landing = desired_landing;
    if (physics != nullptr) {
        MotionWarpCollisionConfig ccfg = req.collision_cfg;
        ccfg.require_walkable_surface = true;
        plan.collision = adjust_warp_target_with_physics(
            *physics, req.character_pos, desired_landing, ccfg,
            true /*snap_to_surface*/, true /*allow_step_up_sweep*/);
        if (!plan.collision.safe_to_warp) {
            return plan;
        }
        final_landing = Vec3(plan.collision.adjusted_target);
    } else {
        plan.collision.status = WarpCollisionAdjustment::Clear;
        plan.collision.original_target = desired_landing.to_float3();
        plan.collision.adjusted_target = desired_landing.to_float3();
        plan.collision.safe_to_warp = true;
    }

    const Quat landing_rot =
        Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), std::atan2(into_ledge.x, into_ledge.z)).normalized();

    // Place hand-contact IK anchor cleanly on the snapped ledge lip edge!
    const Vec3 hand_anchor(
        req.ledge_anchor_pos.x + right.x * req.hand_lateral_offset,
        final_landing.y + req.hand_lip_height_offset,
        req.ledge_anchor_pos.z + right.z * req.hand_lateral_offset);

    plan.warp_target.name = req.target_name.empty() ? "LedgeVault" : req.target_name;
    plan.warp_target.position = final_landing.to_float3();
    plan.warp_target.rotation = landing_rot;
    plan.warp_target.has_hand_ik_anchor = true;
    plan.warp_target.hand_ik_world_pos = hand_anchor.to_float3();
    plan.warp_target.active = true;

    plan.recommended_window.name = plan.warp_target.name + "_Window";
    plan.recommended_window.target_name = plan.warp_target.name;
    plan.recommended_window.start_time_sec = 0.0f;
    plan.recommended_window.end_time_sec = 0.5f;
    plan.recommended_window.translation_mode = WarpTranslationMode::SkewToTarget;
    plan.recommended_window.rotation_mode = WarpRotationMode::ShortestArc;
    plan.recommended_window.max_translation_scale = 3.0f;
    plan.recommended_window.max_warp_distance = req.max_warp_distance;
    plan.recommended_window.snap_to_surface = true;
    plan.recommended_window.allow_step_up_sweep = true;
    plan.recommended_window.has_hand_ik_anchor = true;
    plan.recommended_window.hand_ik_node_name = req.hand_ik_node_name;

    plan.has_hand_ik_anchor = true;
    plan.hand_ik_world_pos = hand_anchor;
    plan.hand_ik_node_name = req.hand_ik_node_name;
    plan.hand_ik_weight = 1.0f;
    plan.valid = true;
    return plan;
}

ContextualInteractionPlan ContextualInteractionSolver::prepare_melee_gap_closer(
    const MeleeGapCloserRequest& req,
    const ecs::World* world,
    const physics::PhysicsWorld* physics) {
    ContextualInteractionPlan plan{};
    plan.kind = ContextualInteractionKind::MeleeGapCloser;
    if (!is_finite_vec3(req.attacker_pos) || !is_finite_quat(req.attacker_rot) ||
        !is_finite_vec3(req.fallback_target_pos) || !is_finite_quat(req.fallback_target_rot) ||
        !is_finite_f(req.strike_distance) || req.strike_distance < 0.0f ||
        !is_finite_f(req.lateral_offset) || !is_finite_f(req.max_warp_distance) ||
        req.max_warp_distance <= 1e-4f) {
        return plan;
    }

    Vec3 enemy_pos = req.fallback_target_pos;
    Quat enemy_rot = normalize_quat_safe(req.fallback_target_rot);
    if (req.target_entity.is_valid() && world != nullptr) {
        if (!world->is_alive(req.target_entity)) {
            return plan;
        }
        const auto* tf = world->get<ecs::TransformComponent>(req.target_entity);
        if (!tf || !is_finite_f3(tf->position) || !is_finite_quat(tf->rotation)) {
            return plan;
        }
        enemy_pos = Vec3(tf->position);
        enemy_rot = normalize_quat_safe(tf->rotation);
    }

    const Vec3 to_enemy = enemy_pos - req.attacker_pos;
    const Vec3 flat(to_enemy.x, 0.0f, to_enemy.z);
    const Vec3 dir = (length_sq(flat) > 1e-8f)
        ? normalize(flat)
        : normalize_safe(normalize_quat_safe(req.attacker_rot).rotate(Vec3(0.0f, 0.0f, 1.0f)), Vec3(0.0f, 0.0f, 1.0f));
    const Vec3 right = normalize_safe(cross(Vec3(0.0f, 1.0f, 0.0f), dir), Vec3(1.0f, 0.0f, 0.0f));

    const Vec3 strike_pos = enemy_pos - dir * req.strike_distance + right * req.lateral_offset;
    const float approach_len = length(Vec3(strike_pos.x - req.attacker_pos.x, 0.0f, strike_pos.z - req.attacker_pos.z));
    if (!is_finite_vec3(strike_pos) || !is_finite_f(approach_len) || approach_len > req.max_warp_distance) {
        plan.collision.status = WarpCollisionAdjustment::Obstructed;
        plan.collision.safe_to_warp = false;
        return plan;
    }

    Vec3 adjusted_strike = strike_pos;
    if (physics != nullptr) {
        plan.collision = adjust_warp_target_with_physics(
            *physics, req.attacker_pos, strike_pos, req.collision_cfg,
            false /*snap_to_surface*/, false /*allow_step_up_sweep*/);
        if (!plan.collision.safe_to_warp) {
            return plan;
        }
        adjusted_strike = Vec3(plan.collision.adjusted_target);
    } else {
        plan.collision.status = WarpCollisionAdjustment::Clear;
        plan.collision.original_target = strike_pos.to_float3();
        plan.collision.adjusted_target = strike_pos.to_float3();
        plan.collision.safe_to_warp = true;
    }

    const Quat strike_rot =
        Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), std::atan2(dir.x, dir.z)).normalized();

    plan.warp_target.name = req.target_name.empty() ? "MeleeStrike" : req.target_name;
    plan.warp_target.position = req.target_entity.is_valid() ? enemy_pos.to_float3() : adjusted_strike.to_float3();
    plan.warp_target.rotation = req.target_entity.is_valid() ? enemy_rot : strike_rot;
    plan.warp_target.follow_entity = req.target_entity;
    plan.warp_target.use_approach_offset = req.target_entity.is_valid();
    plan.warp_target.approach_distance = req.strike_distance;
    plan.warp_target.local_offset = Float3{req.lateral_offset, 0.0f, 0.0f};
    plan.warp_target.has_facing_pos = true;
    plan.warp_target.facing_pos = enemy_pos.to_float3();
    plan.warp_target.active = true;

    plan.recommended_window.name = plan.warp_target.name + "_Window";
    plan.recommended_window.target_name = plan.warp_target.name;
    plan.recommended_window.start_time_sec = 0.0f;
    plan.recommended_window.end_time_sec = 0.35f;
    plan.recommended_window.translation_mode = WarpTranslationMode::UniformScale;
    plan.recommended_window.rotation_mode = WarpRotationMode::FaceTargetYaw;
    plan.recommended_window.ignore_y_axis = true;
    plan.recommended_window.max_translation_scale = 3.0f;
    plan.recommended_window.max_warp_distance = req.max_warp_distance;

    plan.valid = true;
    return plan;
}

ContextualInteractionPlan ContextualInteractionSolver::prepare_world_interactable(
    const WorldInteractableRequest& req,
    const physics::PhysicsWorld* physics) {
    ContextualInteractionPlan plan{};
    plan.kind = ContextualInteractionKind::WorldInteractable;
    if (!is_finite_vec3(req.character_pos) || !is_finite_quat(req.character_rot) ||
        !is_finite_vec3(req.interactable_pos) || !is_finite_quat(req.interactable_rot) ||
        !is_finite_vec3(req.stand_local_offset) || !is_finite_vec3(req.hand_socket_local_offset) ||
        !is_finite_f(req.max_warp_distance) || req.max_warp_distance <= 1e-4f) {
        return plan;
    }

    const Quat obj_rot = normalize_quat_safe(req.interactable_rot);
    const Vec3 desired_stand = req.interactable_pos + obj_rot.rotate(req.stand_local_offset);
    const Vec3 hand_socket = req.interactable_pos + obj_rot.rotate(req.hand_socket_local_offset);
    const float stand_dist = length(desired_stand - req.character_pos);

    if (!is_finite_vec3(desired_stand) || !is_finite_vec3(hand_socket) ||
        !is_finite_f(stand_dist) || stand_dist > req.max_warp_distance) {
        plan.collision.status = WarpCollisionAdjustment::Obstructed;
        plan.collision.safe_to_warp = false;
        return plan;
    }

    Vec3 final_stand = desired_stand;
    if (physics != nullptr) {
        plan.collision = adjust_warp_target_with_physics(
            *physics, req.character_pos, desired_stand, req.collision_cfg,
            true /*snap_to_surface*/, false /*allow_step_up_sweep*/);
        if (!plan.collision.safe_to_warp) {
            return plan;
        }
        final_stand = Vec3(plan.collision.adjusted_target);
    } else {
        plan.collision.status = WarpCollisionAdjustment::Clear;
        plan.collision.original_target = desired_stand.to_float3();
        plan.collision.adjusted_target = desired_stand.to_float3();
        plan.collision.safe_to_warp = true;
    }

    const Vec3 to_obj = req.interactable_pos - final_stand;
    const Vec3 face_dir = normalize_safe(Vec3(to_obj.x, 0.0f, to_obj.z), obj_rot.rotate(Vec3(0.0f, 0.0f, 1.0f)));
    const Quat stand_rot =
        Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), std::atan2(face_dir.x, face_dir.z)).normalized();

    plan.warp_target.name = req.target_name.empty() ? "WorldInteractable" : req.target_name;
    plan.warp_target.position = final_stand.to_float3();
    plan.warp_target.rotation = stand_rot;
    plan.warp_target.has_facing_pos = true;
    plan.warp_target.facing_pos = req.interactable_pos.to_float3();
    plan.warp_target.has_hand_ik_anchor = true;
    plan.warp_target.hand_ik_world_pos = hand_socket.to_float3();
    plan.warp_target.active = true;

    plan.recommended_window.name = plan.warp_target.name + "_Window";
    plan.recommended_window.target_name = plan.warp_target.name;
    plan.recommended_window.start_time_sec = 0.0f;
    plan.recommended_window.end_time_sec = 0.40f;
    plan.recommended_window.translation_mode = WarpTranslationMode::AdditiveOffset;
    plan.recommended_window.rotation_mode = WarpRotationMode::FaceTargetYaw;
    plan.recommended_window.max_warp_distance = req.max_warp_distance;
    plan.recommended_window.has_hand_ik_anchor = true;
    plan.recommended_window.hand_ik_node_name = req.hand_ik_node_name;

    plan.has_hand_ik_anchor = true;
    plan.hand_ik_world_pos = hand_socket;
    plan.hand_ik_node_name = req.hand_ik_node_name;
    plan.hand_ik_weight = 1.0f;
    plan.valid = true;
    return plan;
}

bool ContextualInteractionSolver::apply_plan(const ContextualInteractionPlan& plan,
                                             MotionWarpInstance* warper,
                                             ControlRigInstance* rig) {
    if (!plan.valid) {
        return false;
    }
    bool ok = true;
    if (warper != nullptr) {
        ok = warper->set_target(plan.warp_target) && ok;
    }
    if (rig != nullptr && plan.has_hand_ik_anchor && !plan.hand_ik_node_name.empty()) {
        ok = rig->set_node_target(plan.hand_ik_node_name, plan.hand_ik_world_pos,
                                  std::nullopt, plan.hand_ik_weight) && ok;
    }
    return ok;
}

// --- PairedSyncController ---

uint64_t PairedSyncState::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u8(h, active ? 1u : 0u);
    mix_u8(h, aligned ? 1u : 0u);
    mix_u8(h, completed ? 1u : 0u);
    mix_u8(h, static_cast<uint8_t>(collision_status));
    mix_f3(h, sync_origin_pos);
    mix_quat(h, sync_origin_rot);
    mix_f3(h, initiator_target_pos);
    mix_quat(h, initiator_target_rot);
    mix_f3(h, responder_target_pos);
    mix_quat(h, responder_target_rot);
    mix_f32(h, timeline_sec);
    mix_f32(h, align_start_sec);
    mix_f32(h, align_end_sec);
    mix_f32(h, total_duration_sec);
    mix_f32(h, max_warp_distance);
    return h;
}

bool PairedSyncController::begin(const PairedSyncDesc& desc,
                                 Vec3 initiator_pos,
                                 Quat initiator_rot,
                                 Vec3 responder_pos,
                                 Quat responder_rot,
                                 const physics::PhysicsWorld* physics,
                                 const ecs::World* world) {
    reset();
    if (desc.initiator.is_valid() && desc.initiator == desc.responder) {
        return false;
    }
    if (world != nullptr) {
        if ((desc.initiator.is_valid() && !world->is_alive(desc.initiator)) ||
            (desc.responder.is_valid() && !world->is_alive(desc.responder))) {
            return false;
        }
    }
    if (!is_finite_vec3(initiator_pos) || !is_finite_quat(initiator_rot) ||
        !is_finite_vec3(responder_pos) || !is_finite_quat(responder_rot) ||
        !is_finite_f3(desc.initiator_local_offset) || !is_finite_quat(desc.initiator_local_rot) ||
        !is_finite_f3(desc.responder_local_offset) || !is_finite_quat(desc.responder_local_rot) ||
        !is_finite_f(desc.initiator_share) ||
        !is_finite_f(desc.align_start_sec) || !is_finite_f(desc.align_end_sec) ||
        !is_finite_f(desc.total_duration_sec) || !is_finite_f(desc.max_warp_distance) ||
        desc.align_start_sec < 0.0f ||
        desc.align_end_sec <= desc.align_start_sec + 1e-5f ||
        desc.total_duration_sec < desc.align_end_sec ||
        desc.total_duration_sec > 3600.0f ||
        desc.max_warp_distance <= 1e-4f ||
        desc.max_warp_distance > kMaxMotionWarpDistanceLimit) {
        return false;
    }

    const float share = std::clamp(desc.initiator_share, 0.0f, 1.0f);
    const Vec3 delta = responder_pos - initiator_pos;
    if (!is_finite_vec3(delta)) {
        return false;
    }
    const Vec3 flat_delta(delta.x, 0.0f, delta.z);
    const float flat_len_sq = length_sq(flat_delta);
    const Vec3 flat_dir = (is_finite_f(flat_len_sq) && flat_len_sq > 1e-8f)
        ? normalize(flat_delta)
        : normalize_safe(normalize_quat_safe(initiator_rot).rotate(Vec3(0.0f, 0.0f, 1.0f)), Vec3(0.0f, 0.0f, 1.0f));
    const Quat sync_rot =
        Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), std::atan2(flat_dir.x, flat_dir.z)).normalized();
    const Vec3 sync_pos = lerp(responder_pos, initiator_pos, share);

    const Vec3 init_tgt_pos = sync_pos + sync_rot.rotate(Vec3(desc.initiator_local_offset));
    const Quat init_tgt_rot = normalize_quat_safe(sync_rot * normalize_quat_safe(desc.initiator_local_rot));
    const Vec3 resp_tgt_pos = sync_pos + sync_rot.rotate(Vec3(desc.responder_local_offset));
    const Quat resp_tgt_rot = normalize_quat_safe(sync_rot * normalize_quat_safe(desc.responder_local_rot));
    const float init_dist = length(init_tgt_pos - initiator_pos);
    const float resp_dist = length(resp_tgt_pos - responder_pos);

    if (!is_finite_vec3(sync_pos) || !is_finite_vec3(init_tgt_pos) || !is_finite_vec3(resp_tgt_pos) ||
        !is_finite_f(init_dist) || !is_finite_f(resp_dist) ||
        init_dist > desc.max_warp_distance ||
        resp_dist > desc.max_warp_distance) {
        state_.collision_status = WarpCollisionAdjustment::Obstructed;
        return false;
    }

    // Verify neither participant clips into solid geometry at the shared sync transforms.
    if (desc.check_collision && physics != nullptr) {
        const MotionWarpCollisionResult c_init = adjust_warp_target_with_physics(
            *physics, initiator_pos, init_tgt_pos, desc.collision_cfg, false, false);
        const MotionWarpCollisionResult c_resp = adjust_warp_target_with_physics(
            *physics, responder_pos, resp_tgt_pos, desc.collision_cfg, false, false);
        if (!c_init.safe_to_warp || !c_resp.safe_to_warp ||
            c_init.status == WarpCollisionAdjustment::SlidAlongWall ||
            c_init.status == WarpCollisionAdjustment::ClampedBeforeObstacle ||
            c_resp.status == WarpCollisionAdjustment::SlidAlongWall ||
            c_resp.status == WarpCollisionAdjustment::ClampedBeforeObstacle) {
            state_.collision_status = WarpCollisionAdjustment::Obstructed;
            return false;
        }
    }

    // Build internal symmetric tracks for initiator and responder (verify track/target validity!).
    auto setup_participant = [&](MotionWarpInstance& warper, const char* wname,
                                 const char* tname, Vec3 tpos, Quat trot) -> bool {
        MotionWarpTrack tr{};
        tr.name = wname;
        tr.clip_duration_sec = std::max(desc.total_duration_sec, desc.align_end_sec);
        MotionWarpWindow w{};
        w.name = wname;
        w.target_name = tname;
        w.start_time_sec = desc.align_start_sec;
        w.end_time_sec = desc.align_end_sec;
        w.translation_mode = WarpTranslationMode::AdditiveOffset;
        w.rotation_mode = WarpRotationMode::ShortestArc;
        w.max_warp_distance = desc.max_warp_distance;
        w.enable_collision_adjust = false; // Pre-verified atomically for paired sync
        tr.windows.push_back(std::move(w));
        if (!warper.set_track(std::move(tr)).has_value()) {
            return false;
        }
        MotionWarpTarget mt{};
        mt.name = tname;
        mt.position = tpos.to_float3();
        mt.rotation = trot;
        mt.active = true;
        return warper.set_target(std::move(mt));
    };

    if (!setup_participant(init_warper_, "PairedInitiator", "InitSync", init_tgt_pos, init_tgt_rot) ||
        !setup_participant(resp_warper_, "PairedResponder", "RespSync", resp_tgt_pos, resp_tgt_rot)) {
        reset();
        return false;
    }

    state_.active = true;
    state_.aligned = false;
    state_.completed = false;
    state_.collision_status = WarpCollisionAdjustment::Clear;
    state_.initiator = desc.initiator;
    state_.responder = desc.responder;
    state_.sync_origin_pos = sync_pos.to_float3();
    state_.sync_origin_rot = sync_rot;
    state_.initiator_target_pos = init_tgt_pos.to_float3();
    state_.initiator_target_rot = init_tgt_rot;
    state_.responder_target_pos = resp_tgt_pos.to_float3();
    state_.responder_target_rot = resp_tgt_rot;
    state_.timeline_sec = 0.0f;
    state_.align_start_sec = desc.align_start_sec;
    state_.align_end_sec = desc.align_end_sec;
    state_.total_duration_sec = desc.total_duration_sec;
    state_.max_warp_distance = desc.max_warp_distance;
    return true;
}

void PairedSyncController::reset() noexcept {
    state_ = PairedSyncState{};
    init_warper_.reset_state();
    resp_warper_.reset_state();
}

PairedSyncStepResult PairedSyncController::step(
    float dt,
    Vec3 initiator_pos,
    Quat initiator_rot,
    Vec3 responder_pos,
    Quat responder_rot,
    const RootMotionDelta& init_clip_step,
    const RootMotionDelta& init_clip_rem,
    const RootMotionDelta& resp_clip_step,
    const RootMotionDelta& resp_clip_rem,
    const ecs::World* world) {
    PairedSyncStepResult out{};
    if (!state_.active) {
        out.active = false;
        out.aligned = state_.aligned;
        out.completed = state_.completed;
        return out;
    }
    if ((state_.initiator.is_valid() && state_.initiator == state_.responder) ||
        (world != nullptr &&
         ((state_.initiator.is_valid() && !world->is_alive(state_.initiator)) ||
          (state_.responder.is_valid() && !world->is_alive(state_.responder)))) ||
        !is_finite_vec3(initiator_pos) || !is_finite_quat(initiator_rot) ||
        !is_finite_vec3(responder_pos) || !is_finite_quat(responder_rot) ||
        !init_warper_.is_valid() || !resp_warper_.is_valid()) {
        state_.active = false;
        state_.aligned = false;
        out.active = false;
        out.aligned = false;
        out.completed = false;
        return out;
    }
    if (!is_finite_f(dt) || dt <= 0.0f) {
        out.active = state_.active;
        out.aligned = state_.aligned;
        out.completed = state_.completed;
        return out;
    }

    const float prev_t = state_.timeline_sec;
    const float next_t = std::min(state_.total_duration_sec, prev_t + dt);
    state_.timeline_sec = next_t;

    MotionWarpStepInput in_i{};
    in_i.prev_time_sec = prev_t;
    in_i.curr_time_sec = next_t;
    in_i.character_world_pos = initiator_pos;
    in_i.character_world_rot = initiator_rot;
    in_i.clip_step_local = init_clip_step;
    in_i.clip_remaining_local = init_clip_rem;
    out.initiator_step = init_warper_.step(in_i);

    MotionWarpStepInput in_r{};
    in_r.prev_time_sec = prev_t;
    in_r.curr_time_sec = next_t;
    in_r.character_world_pos = responder_pos;
    in_r.character_world_rot = responder_rot;
    in_r.clip_step_local = resp_clip_step;
    in_r.clip_remaining_local = resp_clip_rem;
    out.responder_step = resp_warper_.step(in_r);

    const Vec3 next_init_pos = initiator_pos + out.initiator_step.world_delta_pos;
    const Quat next_init_rot = normalize_quat_safe(out.initiator_step.world_delta_rot * normalize_quat_safe(initiator_rot));
    const Vec3 next_resp_pos = responder_pos + out.responder_step.world_delta_pos;
    const Quat next_resp_rot = normalize_quat_safe(out.responder_step.world_delta_rot * normalize_quat_safe(responder_rot));

    const Vec3 desired_rel = Vec3(state_.responder_target_pos) - Vec3(state_.initiator_target_pos);
    const Vec3 actual_rel = next_resp_pos - next_init_pos;
    out.relative_pos_error_m = length(actual_rel - desired_rel);

    const float des_yaw_diff = wrap_angle_pi(
        extract_yaw_rad(state_.responder_target_rot) - extract_yaw_rad(state_.initiator_target_rot));
    const float act_yaw_diff = wrap_angle_pi(
        extract_yaw_rad(next_resp_rot) - extract_yaw_rad(next_init_rot));
    out.relative_yaw_error_deg = std::abs(degrees(wrap_angle_pi(act_yaw_diff - des_yaw_diff)));

    if (next_t >= state_.align_end_sec - 1e-6f) {
        state_.aligned = true;
    }
    if (next_t >= state_.total_duration_sec - 1e-6f) {
        state_.completed = true;
        state_.active = false;
    }
    out.active = state_.active;
    out.aligned = state_.aligned;
    out.completed = state_.completed;
    return out;
}

void PairedSyncController::restore_state(const PairedSyncState& state) {
    state_ = state;
    const bool valid_entities = !(state_.initiator.is_valid() && state_.initiator == state_.responder);
    const bool valid_ranges =
        is_finite_f(state_.timeline_sec) && state_.timeline_sec >= 0.0f &&
        is_finite_f(state_.align_start_sec) && state_.align_start_sec >= 0.0f &&
        is_finite_f(state_.align_end_sec) && state_.align_end_sec > state_.align_start_sec + 1e-5f &&
        is_finite_f(state_.total_duration_sec) &&
        state_.total_duration_sec >= state_.align_end_sec &&
        state_.total_duration_sec <= 3600.0f &&
        is_finite_f(state_.max_warp_distance) &&
        state_.max_warp_distance > 1e-4f &&
        state_.max_warp_distance <= kMaxMotionWarpDistanceLimit &&
        is_finite_f3(state_.initiator_target_pos) && is_finite_quat(state_.initiator_target_rot) &&
        is_finite_f3(state_.responder_target_pos) && is_finite_quat(state_.responder_target_rot);

    if (state_.active && valid_entities && valid_ranges) {
        auto rebuild = [&](MotionWarpInstance& warper, const char* wname,
                           const char* tname, Float3 tpos, Quat trot) -> bool {
            MotionWarpTrack tr{};
            tr.name = wname;
            tr.clip_duration_sec = state_.total_duration_sec;
            MotionWarpWindow w{};
            w.name = wname;
            w.target_name = tname;
            w.start_time_sec = state_.align_start_sec;
            w.end_time_sec = state_.align_end_sec;
            w.translation_mode = WarpTranslationMode::AdditiveOffset;
            w.rotation_mode = WarpRotationMode::ShortestArc;
            w.max_warp_distance = state_.max_warp_distance;
            w.enable_collision_adjust = false;
            tr.windows.push_back(std::move(w));
            if (!warper.set_track(std::move(tr)).has_value()) {
                return false;
            }
            MotionWarpTarget mt{};
            mt.name = tname;
            mt.position = tpos;
            mt.rotation = normalize_quat_safe(trot);
            mt.active = true;
            return warper.set_target(std::move(mt));
        };
        if (!rebuild(init_warper_, "PairedInitiator", "InitSync", state_.initiator_target_pos, state_.initiator_target_rot) ||
            !rebuild(resp_warper_, "PairedResponder", "RespSync", state_.responder_target_pos, state_.responder_target_rot)) {
            reset();
        }
    } else {
        if (state_.active) {
            state_.active = false;
            state_.aligned = false;
        }
        init_warper_.reset_state();
        resp_warper_.reset_state();
    }
}

uint64_t PairedSyncController::compute_state_hash() const noexcept {
    return state_.compute_state_hash();
}

// --- Strict .stwarp JSON Codec ---

scene::JsonValue motion_warp_track_to_json(const MotionWarpTrack& track) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("version", track.version);
    root.set("name", track.name);
    root.set("clip_index", track.clip_index);
    root.set("clip_duration_sec", track.clip_duration_sec);

    scene::JsonValue warr = scene::JsonValue::make_array();
    for (const MotionWarpWindow& w : track.windows) {
        scene::JsonValue jo = scene::JsonValue::make_object();
        jo.set("name", w.name);
        jo.set("target_name", w.target_name);
        jo.set("start_time_sec", w.start_time_sec);
        jo.set("end_time_sec", w.end_time_sec);
        jo.set("translation_mode", std::string(warp_translation_mode_name(w.translation_mode)));
        jo.set("rotation_mode", std::string(warp_rotation_mode_name(w.rotation_mode)));
        jo.set("ignore_y_axis", w.ignore_y_axis);
        jo.set("min_translation_scale", w.min_translation_scale);
        jo.set("max_translation_scale", w.max_translation_scale);
        jo.set("max_warp_distance", w.max_warp_distance);
        jo.set("max_yaw_rate_rad_per_sec", w.max_yaw_rate_rad_per_sec);
        jo.set("enable_collision_adjust", w.enable_collision_adjust);
        jo.set("abort_on_obstruction", w.abort_on_obstruction);
        jo.set("snap_to_surface", w.snap_to_surface);
        jo.set("allow_step_up_sweep", w.allow_step_up_sweep);
        jo.set("has_hand_ik_anchor", w.has_hand_ik_anchor);
        if (!w.hand_ik_node_name.empty()) {
            jo.set("hand_ik_node_name", w.hand_ik_node_name);
        }
        if (w.has_hand_ik_anchor) {
            jo.set("hand_ik_local_offset", f3_to_json(w.hand_ik_local_offset));
        }
        warr.push_back(std::move(jo));
    }
    root.set("windows", std::move(warr));
    return root;
}

std::string format_stwarp(const MotionWarpTrack& track) {
    return scene::dump_json(motion_warp_track_to_json(track), 2);
}

Result<MotionWarpTrack> parse_stwarp(std::string_view src) {
    StrictMotionWarpJsonParser parser(src);
    auto jres = parser.parse();
    if (!jres) {
        return std::unexpected(jres.error());
    }
    const scene::JsonValue& root = *jres;
    static constexpr std::array<std::string_view, 5> kRootKeys = {
        "version", "name", "clip_index", "clip_duration_sec", "windows"
    };
    if (auto st = check_allowed_keys(root, kRootKeys, "MotionWarpTrack"); !st) {
        return std::unexpected(st.error());
    }

    MotionWarpTrack tr{};
    if (!read_json_u32(root.find("version"), tr.version)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'version'"));
    }
    const scene::JsonValue* jname = root.find("name");
    if (!jname || !jname->is_string() || jname->string_val.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'name'"));
    }
    tr.name = jname->string_val;

    if (const scene::JsonValue* jci = root.find("clip_index")) {
        if (!read_json_u32(jci, tr.clip_index)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'clip_index'"));
        }
    }
    if (!read_json_f32(root.find("clip_duration_sec"), tr.clip_duration_sec)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'clip_duration_sec'"));
    }

    const scene::JsonValue* jwins = root.find("windows");
    if (!jwins || !jwins->is_array() || jwins->array_val.size() > kMaxMotionWarpWindows) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or invalid 'windows' array"));
    }

    static constexpr std::array<std::string_view, 18> kWindowKeys = {
        "name", "target_name", "start_time_sec", "end_time_sec",
        "translation_mode", "rotation_mode", "ignore_y_axis",
        "min_translation_scale", "max_translation_scale",
        "max_warp_distance", "max_yaw_rate_rad_per_sec",
        "enable_collision_adjust", "abort_on_obstruction",
        "snap_to_surface", "allow_step_up_sweep",
        "has_hand_ik_anchor", "hand_ik_node_name", "hand_ik_local_offset"
    };

    tr.windows.reserve(jwins->array_val.size());
    for (const scene::JsonValue& jw : jwins->array_val) {
        if (auto st = check_allowed_keys(jw, kWindowKeys, "MotionWarpWindow"); !st) {
            return std::unexpected(st.error());
        }
        MotionWarpWindow w{};
        const scene::JsonValue* wn = jw.find("name");
        if (!wn || !wn->is_string() || wn->string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Window missing valid 'name'"));
        }
        w.name = wn->string_val;

        const scene::JsonValue* tn = jw.find("target_name");
        if (!tn || !tn->is_string() || tn->string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Window missing valid 'target_name'"));
        }
        w.target_name = tn->string_val;

        if (!read_json_f32(jw.find("start_time_sec"), w.start_time_sec) ||
            !read_json_f32(jw.find("end_time_sec"), w.end_time_sec)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Window missing valid start/end time"));
        }

        if (const scene::JsonValue* tm = jw.find("translation_mode")) {
            if (!tm->is_string() || !parse_warp_translation_mode(tm->string_val, w.translation_mode)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'translation_mode'"));
            }
        }
        if (const scene::JsonValue* rm = jw.find("rotation_mode")) {
            if (!rm->is_string() || !parse_warp_rotation_mode(rm->string_val, w.rotation_mode)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'rotation_mode'"));
            }
        }

        auto opt_bool = [&](std::string_view key, bool& dst) -> Status {
            if (const scene::JsonValue* j = jw.find(key)) {
                if (!j->is_bool()) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid '{}'", key)));
                }
                dst = j->bool_val;
            }
            return {};
        };
        auto opt_f32 = [&](std::string_view key, float& dst) -> Status {
            if (const scene::JsonValue* j = jw.find(key)) {
                if (!read_json_f32(j, dst)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid '{}'", key)));
                }
            }
            return {};
        };

        if (auto st = opt_bool("ignore_y_axis", w.ignore_y_axis); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("min_translation_scale", w.min_translation_scale); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_translation_scale", w.max_translation_scale); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_warp_distance", w.max_warp_distance); !st) return std::unexpected(st.error());
        if (auto st = opt_f32("max_yaw_rate_rad_per_sec", w.max_yaw_rate_rad_per_sec); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("enable_collision_adjust", w.enable_collision_adjust); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("abort_on_obstruction", w.abort_on_obstruction); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("snap_to_surface", w.snap_to_surface); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("allow_step_up_sweep", w.allow_step_up_sweep); !st) return std::unexpected(st.error());
        if (auto st = opt_bool("has_hand_ik_anchor", w.has_hand_ik_anchor); !st) return std::unexpected(st.error());

        if (const scene::JsonValue* hn = jw.find("hand_ik_node_name")) {
            if (!hn->is_string()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'hand_ik_node_name'"));
            }
            w.hand_ik_node_name = hn->string_val;
        }
        if (const scene::JsonValue* ho = jw.find("hand_ik_local_offset")) {
            if (!read_json_f3(ho, w.hand_ik_local_offset)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid 'hand_ik_local_offset'"));
            }
        }

        tr.windows.push_back(std::move(w));
    }

    if (auto st = validate_motion_warp_track(tr); !st) {
        return std::unexpected(st.error());
    }
    return tr;
}

Result<MotionWarpTrack> load_stwarp(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("Failed to open .stwarp file '{}'", path.string())));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parse_stwarp(ss.str());
}

Status save_stwarp(const std::filesystem::path& path, const MotionWarpTrack& track) {
    if (auto st = validate_motion_warp_track(track); !st) {
        return st;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("Failed to write .stwarp file '{}'", path.string())));
    }
    const std::string text = format_stwarp(track);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
            std::format("I/O error writing .stwarp file '{}'", path.string())));
    }
    return {};
}

} // namespace stratum::animation
