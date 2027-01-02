#include "stratum/scene/sequence.hpp"

#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <unordered_set>

namespace stratum::scene {

namespace {

constexpr float kMaxCoordAbs = 1e6f;
constexpr float kMaxScaleAbs = 1e5f;
constexpr float kMinFovDeg = 1.0f;
constexpr float kMaxFovDeg = 179.0f;
constexpr float kMaxEmissive = 1e4f;
constexpr float kMaxAlbedoChannel = 100.0f;
constexpr uint32_t kMaxParticleBurst = 100000u;
constexpr float kMaxTangentAbs = 1e6f;
constexpr float kMaxExposure = 64.0f;
constexpr float kMaxDofFocusDist = 1e5f;
constexpr float kMaxDofAperture = 64.0f;
constexpr float kMaxDofFocalLength = 1000.0f;
constexpr float kMaxBloomIntensity = 32.0f;
constexpr float kMaxLetterboxAspect = 10.0f;
constexpr float kMaxCraneArmLength = 1e4f;
constexpr float kMaxShakeAmp = 100.0f;
constexpr float kMaxShakeFreq = 120.0f;
constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;

[[nodiscard]] bool is_finite_f(float v) noexcept { return std::isfinite(v); }

[[nodiscard]] bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool is_finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

[[nodiscard]] bool is_bounded_f3(Float3 v, float max_abs) noexcept {
    return is_finite_f3(v) &&
           std::abs(v.x) <= max_abs &&
           std::abs(v.y) <= max_abs &&
           std::abs(v.z) <= max_abs;
}

[[nodiscard]] float clamp_unit(float v) noexcept {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, 0.0f, 1.0f);
}

[[nodiscard]] float canonical_zero(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

[[nodiscard]] bool is_valid_easing(SequenceEasing e) noexcept {
    return static_cast<uint8_t>(e) <= static_cast<uint8_t>(SequenceEasing::EaseInOutSine);
}

[[nodiscard]] bool is_valid_tangent_mode(TangentMode m) noexcept {
    return static_cast<uint8_t>(m) <= static_cast<uint8_t>(TangentMode::Broken);
}

[[nodiscard]] bool is_valid_curve_mode(CurveInterpMode m) noexcept {
    return static_cast<uint8_t>(m) <= static_cast<uint8_t>(CurveInterpMode::Step);
}

[[nodiscard]] bool is_valid_tangent(const KeyTangent& kt) noexcept {
    return is_valid_tangent_mode(kt.mode) &&
           is_finite_f(kt.in_tangent) && std::abs(kt.in_tangent) <= kMaxTangentAbs &&
           is_finite_f(kt.out_tangent) && std::abs(kt.out_tangent) <= kMaxTangentAbs &&
           is_finite_f(kt.in_weight) && kt.in_weight >= 0.0f && kt.in_weight <= 1.0f &&
           is_finite_f(kt.out_weight) && kt.out_weight >= 0.0f && kt.out_weight <= 1.0f;
}

[[nodiscard]] Quat quat_from_basis(Vec3 col0, Vec3 col1, Vec3 col2) noexcept {
    const float m00 = col0.x, m01 = col1.x, m02 = col2.x;
    const float m10 = col0.y, m11 = col1.y, m12 = col2.y;
    const float m20 = col0.z, m21 = col1.z, m22 = col2.z;

    const float trace = m00 + m11 + m22;
    Quat q{};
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

[[nodiscard]] bool is_rail_camera_alias(std::string_view name) noexcept {
    return name.empty() || name == "rail" || name == "__rail__" || name == "rig" || name == "__rig__";
}

[[nodiscard]] float centripetal_knot_dt(Vec3 a, Vec3 b) noexcept {
    const float d2 = length_sq(b - a);
    if (!std::isfinite(d2) || d2 <= 1e-12f) {
        return 1e-4f;
    }
    const float dt = std::sqrt(std::sqrt(d2));
    return (std::isfinite(dt) && dt > 1e-4f) ? dt : 1e-4f;
}

[[nodiscard]] float centripetal_knot_dt_1d(float a, float b) noexcept {
    const float d = std::abs(b - a);
    if (!std::isfinite(d) || d <= 1e-12f) {
        return 1e-4f;
    }
    const float dt = std::sqrt(d);
    return (std::isfinite(dt) && dt > 1e-4f) ? dt : 1e-4f;
}

template <typename T>
[[nodiscard]] T eval_barry_goldman(const T& p0, const T& p1, const T& p2, const T& p3,
                                   float t0, float t1, float t2, float t3, float t) noexcept {
    const auto blend = [](const T& a, const T& b, float ta, float tb, float cur) noexcept -> T {
        const float denom = tb - ta;
        if (!std::isfinite(denom) || std::abs(denom) < 1e-8f) {
            return a;
        }
        const float s = (cur - ta) / denom;
        return a + (b - a) * s;
    };
    const T a1 = blend(p0, p1, t0, t1, t);
    const T a2 = blend(p1, p2, t1, t2, t);
    const T a3 = blend(p2, p3, t2, t3, t);
    const T b1 = blend(a1, a2, t0, t2, t);
    const T b2 = blend(a2, a3, t1, t3, t);
    return blend(b1, b2, t1, t2, t);
}

[[nodiscard]] float evaluate_centripetal_catmull_rom_1d(
    float f0, float f1, float f2, float f3, float u) noexcept {
    const float uc = clamp_unit(u);
    if (!std::isfinite(f1) || !std::isfinite(f2)) {
        return 0.0f;
    }
    if (std::abs(f2 - f1) <= 1e-6f) {
        return f1;
    }
    const float v0 = std::isfinite(f0) ? f0 : (f1 + (f1 - f2));
    const float v3 = std::isfinite(f3) ? f3 : (f2 + (f2 - f1));

    const float t0 = 0.0f;
    const float t1 = t0 + centripetal_knot_dt_1d(v0, f1);
    const float t2 = t1 + centripetal_knot_dt_1d(f1, f2);
    const float t3 = t2 + centripetal_knot_dt_1d(f2, v3);
    const float t = t1 + uc * (t2 - t1);

    const float res = eval_barry_goldman(v0, f1, f2, v3, t0, t1, t2, t3, t);
    return std::isfinite(res) ? res : (f1 + (f2 - f1) * uc);
}

// Deterministic 1D value noise in [-1, 1] using splitmix hash + quintic smoothstep.
[[nodiscard]] float hash_lattice_1d(int64_t idx, uint32_t seed) noexcept {
    uint64_t x = static_cast<uint64_t>(idx) ^ (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    // Map top 24 bits to [-1, 1]
    const float unit = static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
    return unit * 2.0f - 1.0f;
}

[[nodiscard]] float smooth_noise_1d(float x, uint32_t seed) noexcept {
    if (!std::isfinite(x)) return 0.0f;
    const double xd = static_cast<double>(x);
    const int64_t i0 = static_cast<int64_t>(std::floor(xd));
    const float f = static_cast<float>(xd - static_cast<double>(i0));
    const float u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    const float v0 = hash_lattice_1d(i0, seed);
    const float v1 = hash_lattice_1d(i0 + 1, seed);
    return v0 + (v1 - v0) * u;
}

[[nodiscard]] float fbm_shake_channel(float t, float freq, uint32_t seed) noexcept {
    const float p = t * freq;
    const float n0 = smooth_noise_1d(p, seed);
    const float n1 = smooth_noise_1d(p * 2.07f + 13.7f, seed ^ 0xA511E9B3u) * 0.45f;
    const float n2 = smooth_noise_1d(p * 4.31f + 31.3f, seed ^ 0x63D83595u) * 0.20f;
    return (n0 + n1 + n2) * (1.0f / 1.65f);
}

[[nodiscard]] float safe_clamp(float v, float lo, float hi, float fallback) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

[[nodiscard]] float safe_lerp_f32(float v0, float v1, float u) noexcept {
    if (!std::isfinite(v0) || !std::isfinite(v1)) {
        return std::isfinite(v0) ? v0 : (std::isfinite(v1) ? v1 : 0.0f);
    }
    const double res = static_cast<double>(v0) +
                       (static_cast<double>(v1) - static_cast<double>(v0)) * static_cast<double>(u);
    if (!std::isfinite(res) || std::abs(res) > static_cast<double>(std::numeric_limits<float>::max())) {
        return (u >= 0.5f) ? v1 : v0;
    }
    return static_cast<float>(res);
}

[[nodiscard]] Float3 safe_f3(Float3 v) noexcept {
    return Float3{
        std::isfinite(v.x) ? v.x : 0.0f,
        std::isfinite(v.y) ? v.y : 0.0f,
        std::isfinite(v.z) ? v.z : 0.0f
    };
}

[[nodiscard]] Float3 crane_camera_position(Float3 pivot, float arm_len, float yaw_deg, float pitch_deg) noexcept {
    const Float3 p = safe_f3(pivot);
    const float safe_arm = std::isfinite(arm_len) ? std::max(0.0f, arm_len) : 0.0f;
    const float yaw = (std::isfinite(yaw_deg) ? yaw_deg : 0.0f) * kDegToRad;
    const float pitch = safe_clamp(pitch_deg, -89.5f, 89.5f, 0.0f) * kDegToRad;
    const float cp = std::cos(pitch);
    const Vec3 offset(std::sin(yaw) * cp * safe_arm,
                      std::sin(pitch) * safe_arm,
                      std::cos(yaw) * cp * safe_arm);
    const Float3 res = (Vec3(p) + offset).to_float3();
    return is_finite_f3(res) ? res : p;
}

// Helper to evaluate a generic keyframe array scalar channel with full v2 curve/tangent support.
template <typename KeyT, typename GetterFn>
[[nodiscard]] float eval_key_channel(const std::vector<KeyT>& keys,
                                     size_t seg,
                                     float time_sec,
                                     GetterFn&& getter) noexcept {
    const size_t n = keys.size();
    const KeyT& k0 = keys[seg];
    const KeyT& k1 = keys[seg + 1u];
    const float v0 = getter(k0);
    const float v1 = getter(k1);
    if (!std::isfinite(v0) || !std::isfinite(v1)) return 0.0f;

    const float dt = k1.time_sec - k0.time_sec;
    if (!std::isfinite(dt) || dt <= 1e-7f) return v1;
    const float raw_u = clamp_unit((time_sec - k0.time_sec) / dt);

    // Determine effective curve mode:
    // If curve_mode is explicitly non-Easing, honor it.
    // If curve_mode is Easing AND tangent is non-default, upgrade to Hermite/Bezier/Step automatically!
    CurveInterpMode mode = k0.curve_mode;
    if (mode == CurveInterpMode::Easing && !k0.tangent.is_default()) {
        if (k0.tangent.mode == TangentMode::Step) {
            mode = CurveInterpMode::Step;
        } else if (std::abs(k0.tangent.out_weight - (1.0f / 3.0f)) > 1e-4f ||
                   std::abs(k1.tangent.in_weight - (1.0f / 3.0f)) > 1e-4f) {
            mode = CurveInterpMode::Bezier;
        } else {
            mode = CurveInterpMode::Hermite;
        }
    }

    if (mode == CurveInterpMode::Step || k0.tangent.mode == TangentMode::Step) {
        return (raw_u >= 1.0f) ? v1 : v0;
    }
    if (mode == CurveInterpMode::Easing) {
        const float u = evaluate_sequence_easing(k0.easing, raw_u);
        return safe_lerp_f32(v0, v1, u);
    }
    if (mode == CurveInterpMode::CatmullRom) {
        const float vp = (seg > 0u) ? getter(keys[seg - 1u]) : (v0 + (v0 - v1));
        const float vn = (seg + 2u < n) ? getter(keys[seg + 2u]) : (v1 + (v1 - v0));
        return evaluate_centripetal_catmull_rom_1d(vp, v0, v1, vn, raw_u);
    }

    // Hermite or Bezier: compute slopes for Auto/ClampedAuto/Linear or honor explicit Broken slopes.
    auto resolve_tangents = [&](size_t idx) noexcept -> KeyTangent {
        KeyTangent kt = keys[idx].tangent;
        if (kt.mode == TangentMode::Broken) {
            return kt;
        }
        const float cur_v = getter(keys[idx]);
        const float cur_t = keys[idx].time_sec;
        if (kt.mode == TangentMode::Linear) {
            const float in_s = (idx > 0u && (cur_t - keys[idx - 1u].time_sec) > 1e-7f)
                ? ((cur_v - getter(keys[idx - 1u])) / (cur_t - keys[idx - 1u].time_sec))
                : 0.0f;
            const float out_s = (idx + 1u < n && (keys[idx + 1u].time_sec - cur_t) > 1e-7f)
                ? ((getter(keys[idx + 1u]) - cur_v) / (keys[idx + 1u].time_sec - cur_t))
                : 0.0f;
            kt.in_tangent = std::isfinite(in_s) ? in_s : 0.0f;
            kt.out_tangent = std::isfinite(out_s) ? out_s : 0.0f;
            return kt;
        }
        // Auto / ClampedAuto
        float m = 0.0f;
        const bool has_prev = (idx > 0u);
        const bool has_next = (idx + 1u < n);
        if (has_prev && has_next) {
            const float dt_prev = cur_t - keys[idx - 1u].time_sec;
            const float dt_next = keys[idx + 1u].time_sec - cur_t;
            const float s_prev = (dt_prev > 1e-7f) ? ((cur_v - getter(keys[idx - 1u])) / dt_prev) : 0.0f;
            const float s_next = (dt_next > 1e-7f) ? ((getter(keys[idx + 1u]) - cur_v) / dt_next) : 0.0f;
            if (kt.mode == TangentMode::ClampedAuto) {
                if (s_prev * s_next <= 0.0f) {
                    m = 0.0f;
                } else {
                    // Weighted harmonic mean (Fritsch-Carlson monotone)
                    const float w1 = 2.0f * dt_next + dt_prev;
                    const float w2 = dt_next + 2.0f * dt_prev;
                    const float denom = (w1 / s_prev) + (w2 / s_next);
                    m = (std::isfinite(denom) && std::abs(denom) > 1e-8f) ? ((w1 + w2) / denom) : 0.0f;
                }
            } else {
                const float span = keys[idx + 1u].time_sec - keys[idx - 1u].time_sec;
                m = (span > 1e-7f) ? ((getter(keys[idx + 1u]) - getter(keys[idx - 1u])) / span) : 0.0f;
            }
        } else if (has_next) {
            const float dt_next = keys[idx + 1u].time_sec - cur_t;
            m = (dt_next > 1e-7f) ? ((getter(keys[idx + 1u]) - cur_v) / dt_next) : 0.0f;
        } else if (has_prev) {
            const float dt_prev = cur_t - keys[idx - 1u].time_sec;
            m = (dt_prev > 1e-7f) ? ((cur_v - getter(keys[idx - 1u])) / dt_prev) : 0.0f;
        }
        if (!std::isfinite(m)) m = 0.0f;
        kt.in_tangent = m;
        kt.out_tangent = m;
        return kt;
    };

    const KeyTangent t0 = resolve_tangents(seg);
    const KeyTangent t1 = resolve_tangents(seg + 1u);
    if (mode == CurveInterpMode::Bezier) {
        return evaluate_monotone_cubic_bezier(k0.time_sec, v0, k1.time_sec, v1, t0, t1, time_sec);
    }
    return evaluate_cubic_hermite(v0, t0.out_tangent, v1, t1.in_tangent, dt, raw_u);
}

[[nodiscard]] std::string escape_st_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string fmt_f(float v) {
    const float cv = canonical_zero(v);
    char buf[32]{};
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), cv);
    if (ec == std::errc{}) {
        std::string s(buf, ptr);
        if (s == "-0") {
            return "0";
        }
        return s;
    }
    std::string s = std::format("{}", cv);
    if (s == "-0") {
        s = "0";
    }
    return s;
}

[[nodiscard]] std::string fmt_f3(Float3 v) {
    return "[" + fmt_f(v.x) + ", " + fmt_f(v.y) + ", " + fmt_f(v.z) + "]";
}

[[nodiscard]] std::string fmt_f4(Float4 v) {
    return "[" + fmt_f(v.x) + ", " + fmt_f(v.y) + ", " + fmt_f(v.z) + ", " + fmt_f(v.w) + "]";
}

[[nodiscard]] std::string fmt_tangent(const KeyTangent& t) {
    return "{ mode: " + escape_st_string(tangent_mode_name(t.mode)) +
           ", in: " + fmt_f(t.in_tangent) +
           ", out: " + fmt_f(t.out_tangent) +
           ", in_weight: " + fmt_f(t.in_weight) +
           ", out_weight: " + fmt_f(t.out_weight) + " }";
}

[[nodiscard]] bool validate_uri_string(std::string_view uri) noexcept {
    if (uri.empty()) return false;
    const size_t scheme = uri.find("://");
    if (scheme == std::string_view::npos) {
        return true;
    }
    const std::string_view prefix = uri.substr(0, scheme);
    if (prefix == "proc" || prefix == "file" || prefix == "asset") {
        return uri.size() > scheme + 3u;
    }
    return false;
}

[[nodiscard]] std::string_view param_value_kind_name(uint8_t kind) noexcept {
    switch (kind) {
        case 0u: return "float";
        case 2u: return "vec3";
        case 3u: return "vec4";
        default: return "float";
    }
}

[[nodiscard]] std::optional<uint8_t> parse_param_value_kind(std::string_view name) noexcept {
    if (name == "float" || name == "Float" || name == "scalar" || name == "Scalar") return uint8_t{0};
    if (name == "vec3" || name == "Vec3") return uint8_t{2};
    if (name == "vec4" || name == "Vec4" || name == "color" || name == "Color") return uint8_t{3};
    return std::nullopt;
}

// --- Lexer & Parser for `.stseq` DSL ---

enum class TokKind : uint8_t {
    Eof = 0,
    Ident,
    String,
    Number,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Colon,
    Comma,
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string text;
    double number = 0.0;
    uint32_t line = 1u;
};

struct Lexer {
    std::string_view src;
    size_t pos = 0u;
    uint32_t line = 1u;

    void skip_ws_and_comments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r') {
                ++pos;
            } else if (c == '\n') {
                ++pos;
                ++line;
            } else if (c == '#') {
                while (pos < src.size() && src[pos] != '\n') ++pos;
            } else if (c == '/' && pos + 1u < src.size() && src[pos + 1u] == '/') {
                pos += 2u;
                while (pos < src.size() && src[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] Result<Token> next() {
        skip_ws_and_comments();
        Token tok{};
        tok.line = line;
        if (pos >= src.size()) {
            tok.kind = TokKind::Eof;
            return tok;
        }
        const char c = src[pos];
        switch (c) {
            case '{': ++pos; tok.kind = TokKind::LBrace; return tok;
            case '}': ++pos; tok.kind = TokKind::RBrace; return tok;
            case '[': ++pos; tok.kind = TokKind::LBracket; return tok;
            case ']': ++pos; tok.kind = TokKind::RBracket; return tok;
            case ':': ++pos; tok.kind = TokKind::Colon; return tok;
            case ',': ++pos; tok.kind = TokKind::Comma; return tok;
            default: break;
        }

        if (c == '"') {
            ++pos;
            std::string val;
            while (pos < src.size() && src[pos] != '"') {
                if (src[pos] == '\\') {
                    ++pos;
                    if (pos >= src.size()) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: unterminated string escape", line)));
                    }
                    switch (src[pos]) {
                        case '\\': val.push_back('\\'); break;
                        case '"':  val.push_back('"'); break;
                        case 'n':  val.push_back('\n'); break;
                        case 'r':  val.push_back('\r'); break;
                        case 't':  val.push_back('\t'); break;
                        default:   val.push_back(src[pos]); break;
                    }
                    ++pos;
                } else {
                    if (src[pos] == '\n') ++line;
                    val.push_back(src[pos++]);
                }
            }
            if (pos >= src.size() || src[pos] != '"') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: unterminated string literal", tok.line)));
            }
            ++pos;
            tok.kind = TokKind::String;
            tok.text = std::move(val);
            return tok;
        }

        const bool starts_num = (std::isdigit(static_cast<unsigned char>(c)) != 0) ||
                                ((c == '-' || c == '+') && pos + 1u < src.size() &&
                                 (std::isdigit(static_cast<unsigned char>(src[pos + 1u])) != 0 ||
                                  src[pos + 1u] == '.'));
        if (starts_num) {
            const size_t start = pos;
            if (src[pos] == '-' || src[pos] == '+') ++pos;
            while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos])) != 0) ++pos;
            if (pos < src.size() && src[pos] == '.') {
                ++pos;
                while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos])) != 0) ++pos;
            }
            if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
                ++pos;
                if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) ++pos;
                while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos])) != 0) ++pos;
            }
            const std::string_view sv = src.substr(start, pos - start);
            double num = 0.0;
            const auto [ptr, ec] = stratum::core::from_chars_fp(sv.data(), sv.data() + sv.size(), num);
            if (ec != std::errc{} || ptr != sv.data() + sv.size() || !std::isfinite(num)) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: invalid numeric literal '{}'", tok.line, sv)));
            }
            tok.kind = TokKind::Number;
            tok.number = num;
            tok.text = std::string(sv);
            return tok;
        }

        if (std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_') {
            const size_t start = pos;
            while (pos < src.size() &&
                   (std::isalnum(static_cast<unsigned char>(src[pos])) != 0 ||
                    src[pos] == '_' || src[pos] == '-')) {
                ++pos;
            }
            tok.kind = TokKind::Ident;
            tok.text = std::string(src.substr(start, pos - start));
            return tok;
        }

        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unexpected character '{}'", line, c)));
    }
};

struct Parser {
    std::vector<Token> tokens;
    size_t idx = 0u;

    [[nodiscard]] const Token& peek(size_t offset = 0u) const noexcept {
        static const Token kEof{};
        return (idx + offset < tokens.size()) ? tokens[idx + offset] : kEof;
    }

    const Token& consume() noexcept {
        const Token& t = peek();
        if (idx < tokens.size()) ++idx;
        return t;
    }

    void skip_optional_comma() noexcept {
        while (peek().kind == TokKind::Comma) {
            (void)consume();
        }
    }

    [[nodiscard]] Status expect(TokKind kind, std::string_view desc) {
        if (peek().kind != kind) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected {}", peek().line, desc)));
        }
        (void)consume();
        return {};
    }

    [[nodiscard]] Result<std::string> expect_string_or_ident() {
        const Token& t = peek();
        if (t.kind != TokKind::String && t.kind != TokKind::Ident) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected string or identifier", t.line)));
        }
        std::string v = t.text;
        (void)consume();
        return v;
    }

    [[nodiscard]] Result<float> expect_float() {
        const Token& t = peek();
        if (t.kind != TokKind::Number || !std::isfinite(t.number)) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected finite number", t.line)));
        }
        const double d = t.number;
        if (std::abs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: numeric value out of float range", t.line)));
        }
        float exact_f = static_cast<float>(d);
        if (!t.text.empty()) {
            float parsed_f = 0.0f;
            const auto [ptr, ec] = stratum::core::from_chars_fp(t.text.data(), t.text.data() + t.text.size(), parsed_f);
            if (ec == std::errc{} && ptr == t.text.data() + t.text.size() && std::isfinite(parsed_f)) {
                exact_f = parsed_f;
            }
        }
        (void)consume();
        return exact_f;
    }

    [[nodiscard]] Result<uint32_t> expect_u32() {
        const Token& t = peek();
        if (t.kind != TokKind::Number || !std::isfinite(t.number) ||
            t.number < 0.0 || t.number > static_cast<double>(UINT32_MAX)) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected non-negative integer", t.line)));
        }
        const double rounded = std::round(t.number);
        if (std::abs(rounded - t.number) > 1e-6) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected integer, got '{}'", t.line, t.text)));
        }
        (void)consume();
        return static_cast<uint32_t>(rounded);
    }

    [[nodiscard]] Result<bool> expect_bool() {
        const Token& t = peek();
        if (t.kind == TokKind::Ident && t.text == "true") {
            (void)consume();
            return true;
        }
        if (t.kind == TokKind::Ident && t.text == "false") {
            (void)consume();
            return false;
        }
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected boolean (true/false)", t.line)));
    }

    [[nodiscard]] Result<Float3> expect_f3() {
        if (auto st = expect(TokKind::LBracket, "'['"); !st) return std::unexpected(st.error());
        auto x = expect_float(); if (!x) return std::unexpected(x.error());
        skip_optional_comma();
        auto y = expect_float(); if (!y) return std::unexpected(y.error());
        skip_optional_comma();
        auto z = expect_float(); if (!z) return std::unexpected(z.error());
        skip_optional_comma();
        if (auto st = expect(TokKind::RBracket, "']'"); !st) return std::unexpected(st.error());
        return Float3{*x, *y, *z};
    }

    [[nodiscard]] Result<Float4> expect_color4() {
        if (auto st = expect(TokKind::LBracket, "'['"); !st) return std::unexpected(st.error());
        auto r = expect_float(); if (!r) return std::unexpected(r.error());
        skip_optional_comma();
        auto g = expect_float(); if (!g) return std::unexpected(g.error());
        skip_optional_comma();
        auto b = expect_float(); if (!b) return std::unexpected(b.error());
        skip_optional_comma();
        float a = 1.0f;
        if (peek().kind != TokKind::RBracket) {
            auto av = expect_float(); if (!av) return std::unexpected(av.error());
            a = *av;
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBracket, "']'"); !st) return std::unexpected(st.error());
        return Float4{*r, *g, *b, a};
    }

    [[nodiscard]] Result<Float4> expect_param_val() {
        if (peek().kind == TokKind::Number) {
            auto v = expect_float(); if (!v) return std::unexpected(v.error());
            return Float4{*v, 0.0f, 0.0f, 1.0f};
        }
        if (auto st = expect(TokKind::LBracket, "'['"); !st) return std::unexpected(st.error());
        Float4 out{0.0f, 0.0f, 0.0f, 1.0f};
        auto x = expect_float(); if (!x) return std::unexpected(x.error());
        out.x = *x;
        skip_optional_comma();
        if (peek().kind != TokKind::RBracket) {
            auto y = expect_float(); if (!y) return std::unexpected(y.error());
            out.y = *y;
            skip_optional_comma();
        }
        if (peek().kind != TokKind::RBracket) {
            auto z = expect_float(); if (!z) return std::unexpected(z.error());
            out.z = *z;
            skip_optional_comma();
        }
        if (peek().kind != TokKind::RBracket) {
            auto w = expect_float(); if (!w) return std::unexpected(w.error());
            out.w = *w;
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBracket, "']'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<SequenceEasing> expect_easing() {
        auto s = expect_string_or_ident();
        if (!s) return std::unexpected(s.error());
        auto e = parse_sequence_easing(*s);
        if (!e) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Unknown sequence easing '" + *s + "'"));
        }
        return *e;
    }

    [[nodiscard]] Result<CurveInterpMode> expect_curve_mode() {
        auto s = expect_string_or_ident();
        if (!s) return std::unexpected(s.error());
        auto m = parse_curve_interp_mode(*s);
        if (!m) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Unknown curve interpolation mode '" + *s + "'"));
        }
        return *m;
    }

    [[nodiscard]] Result<KeyTangent> parse_tangent() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        KeyTangent out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "mode") {
                auto ms = expect_string_or_ident(); if (!ms) return std::unexpected(ms.error());
                auto tm = parse_tangent_mode(*ms);
                if (!tm) return std::unexpected(make_error(ErrorCode::ParseError, "Unknown tangent mode '" + *ms + "'"));
                out.mode = *tm;
            } else if (*k == "in" || *k == "in_tangent") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.in_tangent = *v;
            } else if (*k == "out" || *k == "out_tangent") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.out_tangent = *v;
            } else if (*k == "in_weight") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.in_weight = *v;
            } else if (*k == "out_weight") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.out_weight = *v;
            } else {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unknown tangent field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<CameraCutKey> parse_camera_cut_entry() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        CameraCutKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "camera" || *k == "camera_entity") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.camera_entity = std::move(*v);
            } else if (*k == "blend_duration" || *k == "blend_duration_sec" || *k == "blend") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.blend_duration_sec = *v;
            } else if (*k == "blend_easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.blend_easing = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown camera cut field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<CameraRailKey> parse_camera_rail_entry() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        CameraRailKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "pos") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.pos = *v;
            } else if (*k == "look_at") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.look_at = *v;
            } else if (*k == "fov" || *k == "fov_deg") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.fov_deg = *v;
            } else if (*k == "roll" || *k == "roll_deg") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.roll_deg = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown camera rail key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<CameraRigKey> parse_camera_rig_entry() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        CameraRigKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "mode") {
                auto s = expect_string_or_ident(); if (!s) return std::unexpected(s.error());
                auto m = parse_camera_rig_mode(*s);
                if (!m) return std::unexpected(make_error(ErrorCode::ParseError, "Unknown camera rig mode '" + *s + "'"));
                out.mode = *m;
            } else if (*k == "pos") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.pos = *v;
            } else if (*k == "look_at") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.look_at = *v;
            } else if (*k == "crane_pivot" || *k == "pivot") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.crane_pivot = *v;
            } else if (*k == "crane_arm_length" || *k == "crane_arm" || *k == "arm_length") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.crane_arm_length = *v;
            } else if (*k == "crane_pitch_deg" || *k == "crane_pitch") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.crane_pitch_deg = *v;
            } else if (*k == "crane_yaw_deg" || *k == "crane_yaw") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.crane_yaw_deg = *v;
            } else if (*k == "crane_roll_deg" || *k == "crane_roll") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.crane_roll_deg = *v;
            } else if (*k == "fov" || *k == "fov_deg") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.fov_deg = *v;
            } else if (*k == "roll" || *k == "roll_deg") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.roll_deg = *v;
            } else if (*k == "look_at_entity") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.look_at_entity = std::move(*v);
            } else if (*k == "look_at_offset") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.look_at_offset = *v;
            } else if (*k == "shake_amplitude" || *k == "shake_amp") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.shake_amplitude = *v;
            } else if (*k == "shake_frequency" || *k == "shake_freq") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.shake_frequency = *v;
            } else if (*k == "shake_seed") {
                auto v = expect_u32(); if (!v) return std::unexpected(v.error());
                out.shake_seed = *v;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown camera rig key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<PostProcessKey> parse_post_process_key() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        PostProcessKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "exposure") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.exposure = *v;
            } else if (*k == "dof_focus_dist" || *k == "focus_dist") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.dof_focus_dist = *v;
            } else if (*k == "dof_aperture" || *k == "aperture") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.dof_aperture = *v;
            } else if (*k == "dof_focal_length" || *k == "focal_length") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.dof_focal_length = *v;
            } else if (*k == "bloom_intensity" || *k == "bloom") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.bloom_intensity = *v;
            } else if (*k == "letterbox_aspect" || *k == "letterbox") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.letterbox_aspect = *v;
            } else if (*k == "fade_rgba" || *k == "fade") {
                auto v = expect_color4(); if (!v) return std::unexpected(v.error());
                out.fade_rgba = *v;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown post_process key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<TransformKey> parse_transform_key() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        TransformKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "pos") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.pos = *v;
            } else if (*k == "rot" || *k == "rot_deg") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.rot_deg = *v;
            } else if (*k == "scale") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.scale = *v;
            } else if (*k == "visible") {
                auto v = expect_bool(); if (!v) return std::unexpected(v.error());
                out.visible = *v;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown transform key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<MaterialKey> parse_material_key() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        MaterialKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "albedo") {
                auto v = expect_color4(); if (!v) return std::unexpected(v.error());
                out.albedo = *v;
            } else if (*k == "emissive") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.emissive = *v;
            } else if (*k == "roughness") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.roughness = *v;
            } else if (*k == "metallic") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.metallic = *v;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown material key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<MaterialParamKey> parse_material_param_key() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        MaterialParamKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "value") {
                auto v = expect_param_val(); if (!v) return std::unexpected(v.error());
                out.value = *v;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown material_param key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<AnimBlendKey> parse_anim_blend_key() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        AnimBlendKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "clip" || *k == "clip_index") {
                auto v = expect_u32(); if (!v) return std::unexpected(v.error());
                out.clip_index = *v;
                out.has_clip = true;
            } else if (*k == "clip_time" || *k == "clip_time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.clip_time_sec = *v;
            } else if (*k == "layer" || *k == "layer_index") {
                auto v = expect_u32(); if (!v) return std::unexpected(v.error());
                out.layer_index = *v;
            } else if (*k == "layer_weight" || *k == "weight") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.layer_weight = *v;
            } else if (*k == "param" || *k == "param_name") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.param_name = std::move(*v);
                out.has_param = true;
            } else if (*k == "param_value") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.param_value = *v;
                out.has_param = true;
            } else if (*k == "morph" || *k == "morph_index") {
                auto v = expect_u32(); if (!v) return std::unexpected(v.error());
                out.morph_index = *v;
                out.has_morph = true;
            } else if (*k == "morph_weight") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.morph_weight = *v;
                out.has_morph = true;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown anim_blend key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<SubtitleEntry> parse_subtitle_entry() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        SubtitleEntry out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "start" || *k == "start_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.start_sec = *v;
            } else if (*k == "end" || *k == "end_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.end_sec = *v;
            } else if (*k == "speaker") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.speaker = std::move(*v);
            } else if (*k == "text") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.text = std::move(*v);
            } else if (*k == "color") {
                auto v = expect_color4(); if (!v) return std::unexpected(v.error());
                out.color = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown subtitle field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<AtmosphereKey> parse_atmosphere_key() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        AtmosphereKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "sun_elevation_deg" || *k == "sun_elevation") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.sun_elevation_deg = *v;
            } else if (*k == "sun_azimuth_deg" || *k == "sun_azimuth") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.sun_azimuth_deg = *v;
            } else if (*k == "cloud_coverage" || *k == "coverage") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.cloud_coverage = *v;
            } else if (*k == "cloud_wind" || *k == "wind") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.cloud_wind = *v;
            } else if (*k == "aerial_perspective_strength" || *k == "aerial_perspective") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.aerial_perspective_strength = *v;
            } else if (*k == "easing") {
                auto v = expect_easing(); if (!v) return std::unexpected(v.error());
                out.easing = *v;
            } else if (*k == "curve" || *k == "curve_mode") {
                auto v = expect_curve_mode(); if (!v) return std::unexpected(v.error());
                out.curve_mode = *v;
            } else if (*k == "tangent") {
                auto v = parse_tangent(); if (!v) return std::unexpected(v.error());
                out.tangent = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown atmosphere key field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<AnimCueKey> parse_anim_cue() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        AnimCueKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "target" || *k == "target_entity") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.target_entity = std::move(*v);
            } else if (*k == "clip" || *k == "clip_index") {
                auto v = expect_u32(); if (!v) return std::unexpected(v.error());
                out.clip_index = *v;
                out.has_clip = true;
            } else if (*k == "state" || *k == "state_name") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.state_name = std::move(*v);
            } else if (*k == "param" || *k == "param_name") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.param_name = std::move(*v);
                out.has_param = true;
            } else if (*k == "value" || *k == "param_value") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.param_value = *v;
                out.has_param = true;
            } else if (*k == "trigger") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.param_name = std::move(*v);
                out.trigger_param = true;
            } else if (*k == "trigger_param") {
                auto v = expect_bool(); if (!v) return std::unexpected(v.error());
                out.trigger_param = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown anim cue field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<AudioCueKey> parse_audio_cue() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        AudioCueKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "clip" || *k == "clip_uri" || *k == "uri") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.clip_uri = std::move(*v);
            } else if (*k == "target" || *k == "target_entity") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.target_entity = std::move(*v);
            } else if (*k == "pos") {
                auto v = expect_f3(); if (!v) return std::unexpected(v.error());
                out.pos = *v;
            } else if (*k == "volume") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.volume = *v;
            } else if (*k == "pitch") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.pitch = *v;
            } else if (*k == "min_distance") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.min_distance = *v;
            } else if (*k == "max_distance") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.max_distance = *v;
            } else if (*k == "spatial") {
                auto v = expect_bool(); if (!v) return std::unexpected(v.error());
                out.spatial = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown audio cue field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<ParticleCueKey> parse_particle_cue() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        ParticleCueKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "target" || *k == "target_entity") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.target_entity = std::move(*v);
            } else if (*k == "burst" || *k == "burst_count") {
                auto v = expect_u32(); if (!v) return std::unexpected(v.error());
                out.burst_count = *v;
            } else if (*k == "enabled") {
                auto v = expect_bool(); if (!v) return std::unexpected(v.error());
                out.set_enabled = true;
                out.enabled_value = *v;
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown particle cue field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }

    [[nodiscard]] Result<EventCueKey> parse_event_cue() {
        if (auto st = expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
        EventCueKey out{};
        while (peek().kind != TokKind::RBrace && peek().kind != TokKind::Eof) {
            auto k = expect_string_or_ident(); if (!k) return std::unexpected(k.error());
            if (auto st = expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            if (*k == "time" || *k == "time_sec") {
                auto v = expect_float(); if (!v) return std::unexpected(v.error());
                out.time_sec = *v;
            } else if (*k == "name" || *k == "event" || *k == "event_name") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.event_name = std::move(*v);
            } else if (*k == "payload") {
                auto v = expect_string_or_ident(); if (!v) return std::unexpected(v.error());
                out.payload = std::move(*v);
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown event cue field '" + *k + "'"));
            }
            skip_optional_comma();
        }
        if (auto st = expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return out;
    }
};

// JSON helpers
[[nodiscard]] JsonValue f3_to_json(Float3 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(static_cast<double>(canonical_zero(v.x)));
    arr.push_back(static_cast<double>(canonical_zero(v.y)));
    arr.push_back(static_cast<double>(canonical_zero(v.z)));
    return arr;
}

[[nodiscard]] JsonValue f4_to_json(Float4 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(static_cast<double>(canonical_zero(v.x)));
    arr.push_back(static_cast<double>(canonical_zero(v.y)));
    arr.push_back(static_cast<double>(canonical_zero(v.z)));
    arr.push_back(static_cast<double>(canonical_zero(v.w)));
    return arr;
}

[[nodiscard]] JsonValue tangent_to_json(const KeyTangent& t) {
    JsonValue o = JsonValue::make_object();
    o.set("mode", std::string(tangent_mode_name(t.mode)));
    o.set("in_tangent", static_cast<double>(canonical_zero(t.in_tangent)));
    o.set("out_tangent", static_cast<double>(canonical_zero(t.out_tangent)));
    o.set("in_weight", static_cast<double>(canonical_zero(t.in_weight)));
    o.set("out_weight", static_cast<double>(canonical_zero(t.out_weight)));
    return o;
}

[[nodiscard]] bool json_get_f32(const JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (std::abs(v->number_val) > static_cast<double>(std::numeric_limits<float>::max())) return false;
    out = static_cast<float>(v->number_val);
    return true;
}

[[nodiscard]] bool json_get_u32(const JsonValue* v, uint32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (v->number_val < 0.0 || v->number_val > static_cast<double>(UINT32_MAX)) return false;
    const double r = std::round(v->number_val);
    if (std::abs(r - v->number_val) > 1e-6) return false;
    out = static_cast<uint32_t>(r);
    return true;
}

[[nodiscard]] bool json_get_f3(const JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    return json_get_f32(&v->array_val[0], out.x) &&
           json_get_f32(&v->array_val[1], out.y) &&
           json_get_f32(&v->array_val[2], out.z);
}

[[nodiscard]] bool json_get_f4(const JsonValue* v, Float4& out) noexcept {
    if (!v || !v->is_array() || (v->array_val.size() != 3u && v->array_val.size() != 4u)) {
        return false;
    }
    if (!json_get_f32(&v->array_val[0], out.x) ||
        !json_get_f32(&v->array_val[1], out.y) ||
        !json_get_f32(&v->array_val[2], out.z)) {
        return false;
    }
    if (v->array_val.size() == 4u) {
        return json_get_f32(&v->array_val[3], out.w);
    }
    out.w = 1.0f;
    return true;
}

[[nodiscard]] bool json_get_tangent(const JsonValue* v, KeyTangent& out) noexcept {
    if (!v || !v->is_object()) return false;
    if (const JsonValue* jm = v->find("mode")) {
        if (!jm->is_string()) return false;
        auto m = parse_tangent_mode(jm->string_val);
        if (!m) return false;
        out.mode = *m;
    }
    if (const JsonValue* ji = v->find("in_tangent"); ji && !json_get_f32(ji, out.in_tangent)) return false;
    if (const JsonValue* jo = v->find("out_tangent"); jo && !json_get_f32(jo, out.out_tangent)) return false;
    if (const JsonValue* jiw = v->find("in_weight"); jiw && !json_get_f32(jiw, out.in_weight)) return false;
    if (const JsonValue* jow = v->find("out_weight"); jow && !json_get_f32(jow, out.out_weight)) return false;
    return true;
}

[[nodiscard]] bool json_read_optional_curve_fields(const JsonValue& jk,
                                                   KeyTangent& tangent,
                                                   CurveInterpMode& curve_mode) noexcept {
    if (const JsonValue* jc = jk.find("curve_mode")) {
        if (!jc->is_string()) return false;
        auto cm = parse_curve_interp_mode(jc->string_val);
        if (!cm) return false;
        curve_mode = *cm;
    }
    if (const JsonValue* jt = jk.find("tangent")) {
        if (!json_get_tangent(jt, tangent)) return false;
    }
    return true;
}

template <typename KeyT>
void collect_keys_in_interval(const std::vector<KeyT>& keys,
                              float prev_t,
                              float curr_t,
                              bool include_start_zero,
                              std::vector<size_t>& out) {
    for (size_t i = 0; i < keys.size(); ++i) {
        const float kt = keys[i].time_sec;
        if (!std::isfinite(kt)) continue;
        if (include_start_zero && prev_t <= 0.0f) {
            if (kt >= 0.0f && kt <= curr_t) {
                out.push_back(i);
            }
        } else {
            if (kt > prev_t && kt <= curr_t) {
                out.push_back(i);
            }
        }
    }
}

// Evaluates the continuous camera track (`camera_rig` if present, else `camera_rail`) at time_sec.
[[nodiscard]] EvaluatedCamera evaluate_continuous_camera(
    const SequenceDocument& doc,
    float t,
    const EntityPositionLookup& entity_pos_lookup) {
    EvaluatedCamera out{};

    if (!doc.camera_rig.empty()) {
        out.mode = EvaluatedCameraMode::Rig;
        const auto& rig = doc.camera_rig;
        const size_t n = rig.size();

        auto resolve_rig_key_pos = [](const CameraRigKey& k) noexcept -> Float3 {
            if (k.mode == CameraRigMode::Crane) {
                return crane_camera_position(k.crane_pivot, k.crane_arm_length, k.crane_yaw_deg, k.crane_pitch_deg);
            }
            return safe_f3(k.pos);
        };
        auto resolve_rig_key_target = [&](const CameraRigKey& k) -> Float3 {
            const Float3 off = safe_f3(k.look_at_offset);
            if (!k.look_at_entity.empty() && entity_pos_lookup) {
                if (auto ep = entity_pos_lookup(k.look_at_entity); ep && is_finite_f3(*ep)) {
                    const Float3 tgt{ep->x + off.x, ep->y + off.y, ep->z + off.z};
                    if (is_finite_f3(tgt)) return tgt;
                }
            }
            const Float3 base = safe_f3((k.mode == CameraRigMode::Crane) ? k.crane_pivot : k.look_at);
            const Float3 tgt{base.x + off.x, base.y + off.y, base.z + off.z};
            return is_finite_f3(tgt) ? tgt : base;
        };

        auto eval_single_rig = [&](const CameraRigKey& k) {
            out.pos = resolve_rig_key_pos(k);
            out.look_at = resolve_rig_key_target(k);
            out.look_at_entity = k.look_at_entity;
            out.fov_deg = safe_clamp(k.fov_deg, kMinFovDeg, kMaxFovDeg, 60.0f);
            const float base_roll = std::isfinite(k.roll_deg) ? k.roll_deg : 0.0f;
            const float crane_roll = (k.mode == CameraRigMode::Crane && std::isfinite(k.crane_roll_deg))
                ? k.crane_roll_deg
                : 0.0f;
            out.roll_deg = std::isfinite(base_roll + crane_roll) ? (base_roll + crane_roll) : 0.0f;
            out.rotation = sequence_look_at_rotation_with_roll(out.pos, out.look_at, out.roll_deg);
            if (std::isfinite(k.shake_amplitude) && k.shake_amplitude > 0.0f) {
                evaluate_handheld_shake(t, k.shake_amplitude, k.shake_frequency, k.shake_seed,
                                        out.shake_pos_offset, out.shake_rot_deg_offset);
                const Vec3 right = out.rotation.rotate(Vec3(1.0f, 0.0f, 0.0f));
                const Vec3 up = out.rotation.rotate(Vec3(0.0f, 1.0f, 0.0f));
                const Vec3 fwd = out.rotation.rotate(Vec3(0.0f, 0.0f, -1.0f));
                out.pos = (Vec3(out.pos) + right * out.shake_pos_offset.x +
                           up * out.shake_pos_offset.y + fwd * out.shake_pos_offset.z).to_float3();
                const Quat q_shake = Quat::from_euler_xyz(
                    out.shake_rot_deg_offset.x * kDegToRad,
                    out.shake_rot_deg_offset.y * kDegToRad,
                    out.shake_rot_deg_offset.z * kDegToRad).normalized();
                out.rotation = (out.rotation * q_shake).normalized();
            }
        };

        if (n == 1u || t <= rig.front().time_sec) {
            eval_single_rig(rig.front());
            return out;
        }
        if (t >= rig.back().time_sec) {
            eval_single_rig(rig.back());
            return out;
        }

        size_t seg = 0u;
        for (size_t i = 0u; i + 1u < n; ++i) {
            if (rig[i].time_sec <= t) {
                seg = i;
            } else {
                break;
            }
        }
        const CameraRigKey& k0 = rig[seg];
        const CameraRigKey& k1 = rig[seg + 1u];
        const float span = k1.time_sec - k0.time_sec;
        if (!std::isfinite(span) || span <= 1e-7f) {
            eval_single_rig(k1);
            return out;
        }
        const float raw_u = clamp_unit((t - k0.time_sec) / span);

        if (k0.mode == CameraRigMode::Crane && k1.mode == CameraRigMode::Crane) {
            const Float3 pivot{
                eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_pivot.x; }),
                eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_pivot.y; }),
                eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_pivot.z; })
            };
            const float arm = std::max(0.0f, eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_arm_length; }));
            const float yaw = eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_yaw_deg; });
            const float pitch = eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_pitch_deg; });
            const float croll = eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.crane_roll_deg; });
            out.pos = crane_camera_position(pivot, arm, yaw, pitch);
            out.roll_deg = eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.roll_deg; }) + croll;

            if (!k0.look_at_entity.empty() || !k1.look_at_entity.empty()) {
                const Float3 t0 = resolve_rig_key_target(k0);
                const Float3 t1 = resolve_rig_key_target(k1);
                const float eu = (k0.curve_mode == CurveInterpMode::Step || k0.tangent.mode == TangentMode::Step)
                    ? ((raw_u >= 1.0f) ? 1.0f : 0.0f)
                    : evaluate_sequence_easing(k0.easing, raw_u);
                out.look_at = Float3{
                    t0.x + (t1.x - t0.x) * eu,
                    t0.y + (t1.y - t0.y) * eu,
                    t0.z + (t1.z - t0.z) * eu
                };
                out.look_at_entity = !k0.look_at_entity.empty() ? k0.look_at_entity : k1.look_at_entity;
            } else {
                const Float3 off{
                    eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.look_at_offset.x; }),
                    eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.look_at_offset.y; }),
                    eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.look_at_offset.z; })
                };
                out.look_at = Float3{pivot.x + off.x, pivot.y + off.y, pivot.z + off.z};
            }
        } else {
            out.pos = Float3{
                eval_key_channel(rig, seg, t, [&](const CameraRigKey& k) noexcept { return resolve_rig_key_pos(k).x; }),
                eval_key_channel(rig, seg, t, [&](const CameraRigKey& k) noexcept { return resolve_rig_key_pos(k).y; }),
                eval_key_channel(rig, seg, t, [&](const CameraRigKey& k) noexcept { return resolve_rig_key_pos(k).z; })
            };
            const float r0 = k0.roll_deg + (k0.mode == CameraRigMode::Crane ? k0.crane_roll_deg : 0.0f);
            const float r1 = k1.roll_deg + (k1.mode == CameraRigMode::Crane ? k1.crane_roll_deg : 0.0f);
            const float eu = (k0.curve_mode == CurveInterpMode::Step || k0.tangent.mode == TangentMode::Step)
                ? ((raw_u >= 1.0f) ? 1.0f : 0.0f)
                : evaluate_sequence_easing(k0.easing, raw_u);
            out.roll_deg = r0 + (r1 - r0) * eu;

            if (!k0.look_at_entity.empty() || !k1.look_at_entity.empty()) {
                const Float3 t0 = resolve_rig_key_target(k0);
                const Float3 t1 = resolve_rig_key_target(k1);
                out.look_at = Float3{
                    t0.x + (t1.x - t0.x) * eu,
                    t0.y + (t1.y - t0.y) * eu,
                    t0.z + (t1.z - t0.z) * eu
                };
                out.look_at_entity = !k0.look_at_entity.empty() ? k0.look_at_entity : k1.look_at_entity;
            } else {
                out.look_at = Float3{
                    eval_key_channel(rig, seg, t, [&](const CameraRigKey& k) noexcept { return resolve_rig_key_target(k).x; }),
                    eval_key_channel(rig, seg, t, [&](const CameraRigKey& k) noexcept { return resolve_rig_key_target(k).y; }),
                    eval_key_channel(rig, seg, t, [&](const CameraRigKey& k) noexcept { return resolve_rig_key_target(k).z; })
                };
            }
        }

        const float eval_fov = eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.fov_deg; });
        out.fov_deg = std::clamp(eval_fov, kMinFovDeg, kMaxFovDeg);
        out.rotation = sequence_look_at_rotation_with_roll(out.pos, out.look_at, out.roll_deg);

        const float shake_amp = std::max(0.0f, eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.shake_amplitude; }));
        const float shake_freq = std::max(0.05f, eval_key_channel(rig, seg, t, [](const CameraRigKey& k) noexcept { return k.shake_frequency; }));
        if (shake_amp > 0.0f) {
            evaluate_handheld_shake(t, shake_amp, shake_freq, k0.shake_seed,
                                    out.shake_pos_offset, out.shake_rot_deg_offset);
            const Vec3 right = out.rotation.rotate(Vec3(1.0f, 0.0f, 0.0f));
            const Vec3 up = out.rotation.rotate(Vec3(0.0f, 1.0f, 0.0f));
            const Vec3 fwd = out.rotation.rotate(Vec3(0.0f, 0.0f, -1.0f));
            out.pos = (Vec3(out.pos) + right * out.shake_pos_offset.x +
                       up * out.shake_pos_offset.y + fwd * out.shake_pos_offset.z).to_float3();
            const Quat q_shake = Quat::from_euler_xyz(
                out.shake_rot_deg_offset.x * kDegToRad,
                out.shake_rot_deg_offset.y * kDegToRad,
                out.shake_rot_deg_offset.z * kDegToRad).normalized();
            out.rotation = (out.rotation * q_shake).normalized();
        }
        return out;
    }

    // Legacy v1 camera_rail evaluation (100% preserved)
    if (doc.camera_rail.empty()) {
        return out;
    }

    out.mode = EvaluatedCameraMode::Rail;
    const size_t n = doc.camera_rail.size();
    if (n == 1u || t <= doc.camera_rail.front().time_sec) {
        const CameraRailKey& k = doc.camera_rail.front();
        out.pos = k.pos;
        out.look_at = k.look_at;
        out.fov_deg = std::clamp(k.fov_deg, kMinFovDeg, kMaxFovDeg);
        out.roll_deg = k.roll_deg;
        out.rotation = (k.roll_deg == 0.0f)
            ? sequence_look_at_rotation(out.pos, out.look_at)
            : sequence_look_at_rotation_with_roll(out.pos, out.look_at, out.roll_deg);
        return out;
    }
    if (t >= doc.camera_rail.back().time_sec) {
        const CameraRailKey& k = doc.camera_rail.back();
        out.pos = k.pos;
        out.look_at = k.look_at;
        out.fov_deg = std::clamp(k.fov_deg, kMinFovDeg, kMaxFovDeg);
        out.roll_deg = k.roll_deg;
        out.rotation = (k.roll_deg == 0.0f)
            ? sequence_look_at_rotation(out.pos, out.look_at)
            : sequence_look_at_rotation_with_roll(out.pos, out.look_at, out.roll_deg);
        return out;
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < n; ++i) {
        if (doc.camera_rail[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const CameraRailKey& k1 = doc.camera_rail[seg];
    const CameraRailKey& k2 = doc.camera_rail[seg + 1u];
    const float span = k2.time_sec - k1.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        out.pos = k2.pos;
        out.look_at = k2.look_at;
        out.fov_deg = std::clamp(k2.fov_deg, kMinFovDeg, kMaxFovDeg);
        out.roll_deg = k2.roll_deg;
        out.rotation = (k2.roll_deg == 0.0f)
            ? sequence_look_at_rotation(out.pos, out.look_at)
            : sequence_look_at_rotation_with_roll(out.pos, out.look_at, out.roll_deg);
        return out;
    }

    const float u = clamp_unit((t - k1.time_sec) / span);
    const Vec3 p1(k1.pos);
    const Vec3 p2(k2.pos);
    const Vec3 l1(k1.look_at);
    const Vec3 l2(k2.look_at);

    const Float3 p0 = (seg > 0u) ? doc.camera_rail[seg - 1u].pos : (p1 + (p1 - p2)).to_float3();
    const Float3 p3 = (seg + 2u < n) ? doc.camera_rail[seg + 2u].pos : (p2 + (p2 - p1)).to_float3();
    const Float3 l0 = (seg > 0u) ? doc.camera_rail[seg - 1u].look_at : (l1 + (l1 - l2)).to_float3();
    const Float3 l3 = (seg + 2u < n) ? doc.camera_rail[seg + 2u].look_at : (l2 + (l2 - l1)).to_float3();
    const float f0 = (seg > 0u) ? doc.camera_rail[seg - 1u].fov_deg : (k1.fov_deg + (k1.fov_deg - k2.fov_deg));
    const float f3 = (seg + 2u < n) ? doc.camera_rail[seg + 2u].fov_deg : (k2.fov_deg + (k2.fov_deg - k1.fov_deg));

    out.pos = evaluate_centripetal_catmull_rom(p0, k1.pos, k2.pos, p3, u);
    out.look_at = evaluate_centripetal_catmull_rom(l0, k1.look_at, k2.look_at, l3, u);
    const float eval_fov = evaluate_centripetal_catmull_rom_1d(f0, k1.fov_deg, k2.fov_deg, f3, u);
    out.fov_deg = std::clamp(eval_fov, kMinFovDeg, kMaxFovDeg);
    out.roll_deg = k1.roll_deg + (k2.roll_deg - k1.roll_deg) * u;
    out.rotation = (out.roll_deg == 0.0f)
        ? sequence_look_at_rotation(out.pos, out.look_at)
        : sequence_look_at_rotation_with_roll(out.pos, out.look_at, out.roll_deg);
    return out;
}

} // namespace

std::string_view sequence_easing_name(SequenceEasing easing) noexcept {
    switch (easing) {
        case SequenceEasing::Step:           return "step";
        case SequenceEasing::Linear:         return "linear";
        case SequenceEasing::EaseInQuad:     return "ease_in_quad";
        case SequenceEasing::EaseOutQuad:    return "ease_out_quad";
        case SequenceEasing::EaseInOutCubic: return "ease_in_out_cubic";
        case SequenceEasing::Smoothstep:     return "smoothstep";
        case SequenceEasing::EaseInCubic:    return "ease_in_cubic";
        case SequenceEasing::EaseOutCubic:   return "ease_out_cubic";
        case SequenceEasing::EaseInOutSine:  return "ease_in_out_sine";
    }
    return "linear";
}

std::optional<SequenceEasing> parse_sequence_easing(std::string_view name) noexcept {
    if (name == "step" || name == "Step") return SequenceEasing::Step;
    if (name == "linear" || name == "Linear") return SequenceEasing::Linear;
    if (name == "ease_in_quad" || name == "EaseInQuad") return SequenceEasing::EaseInQuad;
    if (name == "ease_out_quad" || name == "EaseOutQuad") return SequenceEasing::EaseOutQuad;
    if (name == "ease_in_out_cubic" || name == "EaseInOutCubic") return SequenceEasing::EaseInOutCubic;
    if (name == "smoothstep" || name == "Smoothstep") return SequenceEasing::Smoothstep;
    if (name == "ease_in_cubic" || name == "EaseInCubic") return SequenceEasing::EaseInCubic;
    if (name == "ease_out_cubic" || name == "EaseOutCubic") return SequenceEasing::EaseOutCubic;
    if (name == "ease_in_out_sine" || name == "EaseInOutSine") return SequenceEasing::EaseInOutSine;
    return std::nullopt;
}

float evaluate_sequence_easing(SequenceEasing easing, float t) noexcept {
    const float u = clamp_unit(t);
    switch (easing) {
        case SequenceEasing::Step:
            return (u >= 1.0f) ? 1.0f : 0.0f;
        case SequenceEasing::Linear:
            return u;
        case SequenceEasing::EaseInQuad:
            return u * u;
        case SequenceEasing::EaseOutQuad:
            return 1.0f - (1.0f - u) * (1.0f - u);
        case SequenceEasing::EaseInOutCubic:
            if (u < 0.5f) {
                return 4.0f * u * u * u;
            }
            {
                const float f = -2.0f * u + 2.0f;
                return 1.0f - (f * f * f) * 0.5f;
            }
        case SequenceEasing::Smoothstep:
            return u * u * (3.0f - 2.0f * u);
        case SequenceEasing::EaseInCubic:
            return u * u * u;
        case SequenceEasing::EaseOutCubic: {
            const float f = 1.0f - u;
            return 1.0f - f * f * f;
        }
        case SequenceEasing::EaseInOutSine:
            return 0.5f * (1.0f - std::cos(std::numbers::pi_v<float> * u));
    }
    return u;
}

std::string_view tangent_mode_name(TangentMode mode) noexcept {
    switch (mode) {
        case TangentMode::Auto:        return "auto";
        case TangentMode::ClampedAuto: return "clamped_auto";
        case TangentMode::Linear:      return "linear";
        case TangentMode::Step:        return "step";
        case TangentMode::Broken:      return "broken";
    }
    return "linear";
}

std::optional<TangentMode> parse_tangent_mode(std::string_view name) noexcept {
    if (name == "auto" || name == "Auto") return TangentMode::Auto;
    if (name == "clamped_auto" || name == "ClampedAuto") return TangentMode::ClampedAuto;
    if (name == "linear" || name == "Linear") return TangentMode::Linear;
    if (name == "step" || name == "Step") return TangentMode::Step;
    if (name == "broken" || name == "Broken") return TangentMode::Broken;
    return std::nullopt;
}

std::string_view curve_interp_mode_name(CurveInterpMode mode) noexcept {
    switch (mode) {
        case CurveInterpMode::Easing:     return "easing";
        case CurveInterpMode::Hermite:    return "hermite";
        case CurveInterpMode::Bezier:     return "bezier";
        case CurveInterpMode::CatmullRom: return "catmull_rom";
        case CurveInterpMode::Step:       return "step";
    }
    return "easing";
}

std::optional<CurveInterpMode> parse_curve_interp_mode(std::string_view name) noexcept {
    if (name == "easing" || name == "Easing") return CurveInterpMode::Easing;
    if (name == "hermite" || name == "Hermite") return CurveInterpMode::Hermite;
    if (name == "bezier" || name == "Bezier") return CurveInterpMode::Bezier;
    if (name == "catmull_rom" || name == "CatmullRom") return CurveInterpMode::CatmullRom;
    if (name == "step" || name == "Step") return CurveInterpMode::Step;
    return std::nullopt;
}

std::string_view camera_rig_mode_name(CameraRigMode mode) noexcept {
    switch (mode) {
        case CameraRigMode::Rail:  return "rail";
        case CameraRigMode::Crane: return "crane";
    }
    return "rail";
}

std::optional<CameraRigMode> parse_camera_rig_mode(std::string_view name) noexcept {
    if (name == "rail" || name == "Rail") return CameraRigMode::Rail;
    if (name == "crane" || name == "Crane") return CameraRigMode::Crane;
    return std::nullopt;
}

float evaluate_cubic_hermite(
    float p0, float m0, float p1, float m1, float dt, float u) noexcept {
    if (!std::isfinite(p0) || !std::isfinite(p1)) {
        return 0.0f;
    }
    const float uc = clamp_unit(u);
    if (!std::isfinite(dt) || dt <= 1e-7f) {
        return p0 + (p1 - p0) * uc;
    }
    const float sm0 = std::isfinite(m0) ? std::clamp(m0, -kMaxTangentAbs, kMaxTangentAbs) : 0.0f;
    const float sm1 = std::isfinite(m1) ? std::clamp(m1, -kMaxTangentAbs, kMaxTangentAbs) : 0.0f;
    const float u2 = uc * uc;
    const float u3 = u2 * uc;
    const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
    const float h10 = u3 - 2.0f * u2 + uc;
    const float h01 = -2.0f * u3 + 3.0f * u2;
    const float h11 = u3 - u2;
    const float res = h00 * p0 + h10 * (dt * sm0) + h01 * p1 + h11 * (dt * sm1);
    return std::isfinite(res) ? res : (p0 + (p1 - p0) * uc);
}

float evaluate_monotone_cubic_bezier(
    float t0, float p0, float t1, float p1,
    const KeyTangent& k0, const KeyTangent& k1, float t) noexcept {
    if (!std::isfinite(p0) || !std::isfinite(p1)) {
        return 0.0f;
    }
    if (!std::isfinite(t0) || !std::isfinite(t1) || !std::isfinite(t)) {
        return p0;
    }
    const float dt = t1 - t0;
    if (dt <= 1e-7f || t <= t0) {
        return (t >= t1 && dt <= 1e-7f) ? p1 : p0;
    }
    if (t >= t1) {
        return p1;
    }
    if (k0.mode == TangentMode::Step) {
        return p0;
    }

    const float w0 = std::isfinite(k0.out_weight) ? std::clamp(k0.out_weight, 0.0f, 1.0f) : (1.0f / 3.0f);
    const float w1 = std::isfinite(k1.in_weight) ? std::clamp(k1.in_weight, 0.0f, 1.0f) : (1.0f / 3.0f);
    const float m0 = std::isfinite(k0.out_tangent) ? std::clamp(k0.out_tangent, -kMaxTangentAbs, kMaxTangentAbs) : 0.0f;
    const float m1 = std::isfinite(k1.in_tangent) ? std::clamp(k1.in_tangent, -kMaxTangentAbs, kMaxTangentAbs) : 0.0f;

    // Normalized X(s) in [0, 1]: x0=0, x1=w0, x2=1-w1, x3=1. Monotonically non-decreasing for all w0,w1 in [0,1].
    const float target_x = clamp_unit((t - t0) / dt);
    const float x1 = w0;
    const float x2 = 1.0f - w1;

    auto eval_x = [&](float s) noexcept -> float {
        const float ms = 1.0f - s;
        return 3.0f * ms * ms * s * x1 + 3.0f * ms * s * s * x2 + s * s * s;
    };
    auto eval_dx = [&](float s) noexcept -> float {
        const float ms = 1.0f - s;
        return 3.0f * ms * ms * x1 + 6.0f * ms * s * (x2 - x1) + 3.0f * s * s * (1.0f - x2);
    };

    float lo = 0.0f;
    float hi = 1.0f;
    float s = target_x;
    for (int iter = 0; iter < 16; ++iter) {
        const float fx = eval_x(s) - target_x;
        if (std::abs(fx) <= 1e-6f) {
            break;
        }
        if (fx < 0.0f) {
            lo = s;
        } else {
            hi = s;
        }
        const float dfx = eval_dx(s);
        float next_s = (std::abs(dfx) > 1e-6f) ? (s - fx / dfx) : (0.5f * (lo + hi));
        if (!std::isfinite(next_s) || next_s <= lo || next_s >= hi) {
            next_s = 0.5f * (lo + hi);
        }
        s = next_s;
    }

    const float y0 = p0;
    const float y1 = p0 + m0 * (w0 * dt);
    const float y2 = p1 - m1 * (w1 * dt);
    const float y3 = p1;

    const float ms = 1.0f - s;
    const float res = ms * ms * ms * y0 +
                      3.0f * ms * ms * s * y1 +
                      3.0f * ms * s * s * y2 +
                      s * s * s * y3;
    return std::isfinite(res) ? res : (p0 + (p1 - p0) * target_x);
}

void compute_auto_tangents(std::span<const float> times,
                           std::span<const float> values,
                           std::span<KeyTangent> tangents) noexcept {
    const size_t n = std::min({times.size(), values.size(), tangents.size()});
    if (n == 0u) return;
    if (n == 1u) {
        if (tangents[0].mode != TangentMode::Broken) {
            tangents[0].in_tangent = 0.0f;
            tangents[0].out_tangent = 0.0f;
        }
        return;
    }

    for (size_t i = 0u; i < n; ++i) {
        KeyTangent& kt = tangents[i];
        if (kt.mode == TangentMode::Broken || kt.mode == TangentMode::Step) {
            continue;
        }
        if (kt.mode == TangentMode::Linear) {
            const float in_s = (i > 0u && (times[i] - times[i - 1u]) > 1e-7f)
                ? ((values[i] - values[i - 1u]) / (times[i] - times[i - 1u]))
                : 0.0f;
            const float out_s = (i + 1u < n && (times[i + 1u] - times[i]) > 1e-7f)
                ? ((values[i + 1u] - values[i]) / (times[i + 1u] - times[i]))
                : 0.0f;
            kt.in_tangent = std::isfinite(in_s) ? in_s : 0.0f;
            kt.out_tangent = std::isfinite(out_s) ? out_s : 0.0f;
            continue;
        }

        float m = 0.0f;
        if (i > 0u && i + 1u < n) {
            const float dt_prev = times[i] - times[i - 1u];
            const float dt_next = times[i + 1u] - times[i];
            const float s_prev = (dt_prev > 1e-7f) ? ((values[i] - values[i - 1u]) / dt_prev) : 0.0f;
            const float s_next = (dt_next > 1e-7f) ? ((values[i + 1u] - values[i]) / dt_next) : 0.0f;
            if (kt.mode == TangentMode::ClampedAuto) {
                if (s_prev * s_next <= 0.0f) {
                    m = 0.0f;
                } else {
                    const float w1 = 2.0f * dt_next + dt_prev;
                    const float w2 = dt_next + 2.0f * dt_prev;
                    const float denom = (w1 / s_prev) + (w2 / s_next);
                    m = (std::isfinite(denom) && std::abs(denom) > 1e-8f) ? ((w1 + w2) / denom) : 0.0f;
                }
            } else {
                const float span = times[i + 1u] - times[i - 1u];
                m = (span > 1e-7f) ? ((values[i + 1u] - values[i - 1u]) / span) : 0.0f;
            }
        } else if (i + 1u < n) {
            const float dt_next = times[i + 1u] - times[i];
            m = (dt_next > 1e-7f) ? ((values[i + 1u] - values[i]) / dt_next) : 0.0f;
        } else if (i > 0u) {
            const float dt_prev = times[i] - times[i - 1u];
            m = (dt_prev > 1e-7f) ? ((values[i] - values[i - 1u]) / dt_prev) : 0.0f;
        }
        if (!std::isfinite(m)) m = 0.0f;
        kt.in_tangent = m;
        kt.out_tangent = m;
    }
}

float evaluate_scalar_curve(
    std::span<const float> times,
    std::span<const float> values,
    std::span<const SequenceEasing> easings,
    std::span<const KeyTangent> tangents,
    std::span<const CurveInterpMode> curve_modes,
    float time_sec) noexcept {
    const size_t n = std::min(times.size(), values.size());
    if (n == 0u) return 0.0f;
    const float t = std::isfinite(time_sec) ? time_sec : 0.0f;
    if (n == 1u || t <= times[0]) {
        return std::isfinite(values[0]) ? values[0] : 0.0f;
    }
    if (t >= times[n - 1u]) {
        return std::isfinite(values[n - 1u]) ? values[n - 1u] : 0.0f;
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < n; ++i) {
        if (times[i] <= t) {
            seg = i;
        } else {
            break;
        }
    }

    const float t0 = times[seg];
    const float t1 = times[seg + 1u];
    const float v0 = values[seg];
    const float v1 = values[seg + 1u];
    if (!std::isfinite(v0) || !std::isfinite(v1)) {
        return std::isfinite(v0) ? v0 : (std::isfinite(v1) ? v1 : 0.0f);
    }
    const float dt = t1 - t0;
    if (!std::isfinite(t0) || !std::isfinite(t1) || !std::isfinite(dt) || dt <= 1e-7f) {
        return v1;
    }
    const float raw_u = clamp_unit((t - t0) / dt);
    const SequenceEasing easing = (seg < easings.size()) ? easings[seg] : SequenceEasing::Linear;
    const KeyTangent kt0 = (seg < tangents.size()) ? tangents[seg] : KeyTangent{};
    const KeyTangent kt1 = (seg + 1u < tangents.size()) ? tangents[seg + 1u] : KeyTangent{};
    CurveInterpMode mode = (seg < curve_modes.size()) ? curve_modes[seg] : CurveInterpMode::Easing;

    if (mode == CurveInterpMode::Easing && !kt0.is_default()) {
        if (kt0.mode == TangentMode::Step) mode = CurveInterpMode::Step;
        else if (std::abs(kt0.out_weight - (1.0f / 3.0f)) > 1e-4f ||
                 std::abs(kt1.in_weight - (1.0f / 3.0f)) > 1e-4f) mode = CurveInterpMode::Bezier;
        else mode = CurveInterpMode::Hermite;
    }

    if (mode == CurveInterpMode::Step || kt0.mode == TangentMode::Step) {
        return (raw_u >= 1.0f) ? v1 : v0;
    }
    if (mode == CurveInterpMode::Easing) {
        const float u = evaluate_sequence_easing(easing, raw_u);
        return safe_lerp_f32(v0, v1, u);
    }
    if (mode == CurveInterpMode::CatmullRom) {
        const float vp = (seg > 0u && std::isfinite(values[seg - 1u])) ? values[seg - 1u] : v0;
        const float vn = (seg + 2u < n && std::isfinite(values[seg + 2u])) ? values[seg + 2u] : v1;
        const float cr = evaluate_centripetal_catmull_rom_1d(vp, v0, v1, vn, raw_u);
        return std::isfinite(cr) ? cr : safe_lerp_f32(v0, v1, raw_u);
    }

    auto resolve = [&](size_t idx, KeyTangent kt) noexcept -> KeyTangent {
        if (kt.mode == TangentMode::Broken) return kt;
        if (kt.mode == TangentMode::Linear) {
            const float in_s = (idx > 0u && (times[idx] - times[idx - 1u]) > 1e-7f)
                ? ((values[idx] - values[idx - 1u]) / (times[idx] - times[idx - 1u]))
                : 0.0f;
            const float out_s = (idx + 1u < n && (times[idx + 1u] - times[idx]) > 1e-7f)
                ? ((values[idx + 1u] - values[idx]) / (times[idx + 1u] - times[idx]))
                : 0.0f;
            kt.in_tangent = std::isfinite(in_s) ? in_s : 0.0f;
            kt.out_tangent = std::isfinite(out_s) ? out_s : 0.0f;
            return kt;
        }
        float m = 0.0f;
        if (idx > 0u && idx + 1u < n) {
            const float dtp = times[idx] - times[idx - 1u];
            const float dtn = times[idx + 1u] - times[idx];
            const float sp = (dtp > 1e-7f) ? ((values[idx] - values[idx - 1u]) / dtp) : 0.0f;
            const float sn = (dtn > 1e-7f) ? ((values[idx + 1u] - values[idx]) / dtn) : 0.0f;
            if (kt.mode == TangentMode::ClampedAuto) {
                if (sp * sn <= 0.0f) {
                    m = 0.0f;
                } else {
                    const float w1 = 2.0f * dtn + dtp;
                    const float w2 = dtn + 2.0f * dtp;
                    const float denom = (w1 / sp) + (w2 / sn);
                    m = (std::isfinite(denom) && std::abs(denom) > 1e-8f) ? ((w1 + w2) / denom) : 0.0f;
                }
            } else {
                const float span = times[idx + 1u] - times[idx - 1u];
                m = (span > 1e-7f) ? ((values[idx + 1u] - values[idx - 1u]) / span) : 0.0f;
            }
        } else if (idx + 1u < n) {
            const float dtn = times[idx + 1u] - times[idx];
            m = (dtn > 1e-7f) ? ((values[idx + 1u] - values[idx]) / dtn) : 0.0f;
        } else if (idx > 0u) {
            const float dtp = times[idx] - times[idx - 1u];
            m = (dtp > 1e-7f) ? ((values[idx] - values[idx - 1u]) / dtp) : 0.0f;
        }
        if (!std::isfinite(m)) m = 0.0f;
        kt.in_tangent = m;
        kt.out_tangent = m;
        return kt;
    };

    const KeyTangent rt0 = resolve(seg, kt0);
    const KeyTangent rt1 = resolve(seg + 1u, kt1);
    if (mode == CurveInterpMode::Bezier) {
        return evaluate_monotone_cubic_bezier(t0, v0, t1, v1, rt0, rt1, t);
    }
    return evaluate_cubic_hermite(v0, rt0.out_tangent, v1, rt1.in_tangent, dt, raw_u);
}

void evaluate_handheld_shake(float time_sec,
                             float amplitude,
                             float frequency,
                             uint32_t seed,
                             Float3& out_pos_offset,
                             Float3& out_rot_deg_offset) noexcept {
    if (!std::isfinite(time_sec) || !std::isfinite(amplitude) || amplitude <= 0.0f ||
        !std::isfinite(frequency) || frequency <= 0.0f) {
        out_pos_offset = Float3{0.0f, 0.0f, 0.0f};
        out_rot_deg_offset = Float3{0.0f, 0.0f, 0.0f};
        return;
    }
    const float amp = std::clamp(amplitude, 0.0f, kMaxShakeAmp);
    const float freq = std::clamp(frequency, 0.05f, kMaxShakeFreq);
    const float t = std::max(0.0f, time_sec);

    out_pos_offset = Float3{
        fbm_shake_channel(t, freq, seed ^ 0x11111111u) * amp,
        fbm_shake_channel(t, freq * 1.13f, seed ^ 0x22222222u) * amp,
        fbm_shake_channel(t, freq * 0.87f, seed ^ 0x33333333u) * amp * 0.5f
    };
    const float rot_scale = amp * 12.0f;
    out_rot_deg_offset = Float3{
        fbm_shake_channel(t, freq * 0.92f, seed ^ 0x44444444u) * rot_scale,
        fbm_shake_channel(t, freq * 1.07f, seed ^ 0x55555555u) * rot_scale,
        fbm_shake_channel(t, freq * 0.78f, seed ^ 0x66666666u) * rot_scale * 0.75f
    };
}

Quat sequence_look_at_rotation(Float3 pos, Float3 look_at) noexcept {
    if (!is_finite_f3(pos) || !is_finite_f3(look_at)) {
        return Quat::identity();
    }
    Vec3 fwd = Vec3(look_at) - Vec3(pos);
    if (length_sq(fwd) <= 1e-12f) {
        return Quat::identity();
    }
    fwd = normalize(fwd);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.999f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    return quat_from_basis(right, cam_up, -fwd);
}

Quat sequence_look_at_rotation_with_roll(Float3 pos, Float3 look_at, float roll_deg) noexcept {
    const Quat base = sequence_look_at_rotation(pos, look_at);
    if (!std::isfinite(roll_deg) || std::abs(roll_deg) <= 1e-6f) {
        return base;
    }
    const Quat roll_q = Quat::from_axis_angle(Vec3(0.0f, 0.0f, -1.0f), roll_deg * kDegToRad);
    return (base * roll_q).normalized();
}

Float3 evaluate_centripetal_catmull_rom(
    Float3 p0, Float3 p1, Float3 p2, Float3 p3, float u) noexcept {
    const float uc = clamp_unit(u);
    if (!is_finite_f3(p1) || !is_finite_f3(p2)) {
        return Float3{0.0f, 0.0f, 0.0f};
    }
    const Vec3 v1(p1);
    const Vec3 v2(p2);
    if (length_sq(v2 - v1) <= 1e-12f) {
        return p1;
    }
    const Vec3 v0 = is_finite_f3(p0) ? Vec3(p0) : (v1 + (v1 - v2));
    const Vec3 v3 = is_finite_f3(p3) ? Vec3(p3) : (v2 + (v2 - v1));

    const float t0 = 0.0f;
    const float t1 = t0 + centripetal_knot_dt(v0, v1);
    const float t2 = t1 + centripetal_knot_dt(v1, v2);
    const float t3 = t2 + centripetal_knot_dt(v2, v3);
    const float t = t1 + uc * (t2 - t1);

    const Vec3 res = eval_barry_goldman(v0, v1, v2, v3, t0, t1, t2, t3, t);
    if (!std::isfinite(res.x) || !std::isfinite(res.y) || !std::isfinite(res.z)) {
        return (v1 * (1.0f - uc) + v2 * uc).to_float3();
    }
    return res.to_float3();
}

namespace {

[[nodiscard]] EvaluatedCamera evaluate_camera_cut_chain(
    const SequenceDocument& doc,
    float t,
    size_t max_cut_exclusive,
    uint32_t depth,
    const EntityPositionLookup& entity_pos_lookup,
    const CameraPoseLookup& camera_pose_lookup) {
    EvaluatedCamera out{};

    // 1. Find latest active camera cut in [0, max_cut_exclusive) at or before t
    std::optional<size_t> active_idx;
    const size_t limit = std::min(max_cut_exclusive, doc.camera_cuts.size());
    for (size_t i = 0u; i < limit; ++i) {
        if (std::isfinite(doc.camera_cuts[i].time_sec) && doc.camera_cuts[i].time_sec <= t + 1e-6f) {
            active_idx = i;
        } else {
            break;
        }
    }

    if (active_idx.has_value()) {
        const CameraCutKey& cut = doc.camera_cuts[*active_idx];
        const bool to_rail = is_rail_camera_alias(cut.camera_entity);
        const bool blending = std::isfinite(cut.blend_duration_sec) &&
                              (cut.blend_duration_sec > 1e-6f) &&
                              (t < cut.time_sec + cut.blend_duration_sec - 1e-6f);

        if (blending) {
            const float raw_u = clamp_unit((t - cut.time_sec) / cut.blend_duration_sec);
            const float alpha = evaluate_sequence_easing(cut.blend_easing, raw_u);

            // Resolve FROM pose:
            // If an earlier cut was STILL cross-blending at `cut.time_sec` (overlapping cuts),
            // evaluate the prior cut chain at `cut.time_sec` (bounded recursion) for seamless C0 continuity!
            std::optional<CameraPose> from_pose;
            std::string from_name;
            if (*active_idx > 0u) {
                const CameraCutKey& prev_cut = doc.camera_cuts[*active_idx - 1u];
                const bool prev_overlapping = (depth < 16u) &&
                                              std::isfinite(prev_cut.blend_duration_sec) &&
                                              (prev_cut.blend_duration_sec > 1e-6f) &&
                                              (cut.time_sec < prev_cut.time_sec + prev_cut.blend_duration_sec - 1e-6f);
                if (prev_overlapping) {
                    const EvaluatedCamera prev_eval = evaluate_camera_cut_chain(
                        doc, cut.time_sec, *active_idx, depth + 1u, entity_pos_lookup, camera_pose_lookup);
                    if (prev_eval.mode != EvaluatedCameraMode::None) {
                        from_pose = CameraPose{prev_eval.pos, prev_eval.rotation, prev_eval.fov_deg};
                        from_name = prev_eval.cut_camera_entity;
                    }
                } else if (!is_rail_camera_alias(prev_cut.camera_entity)) {
                    from_name = prev_cut.camera_entity;
                    if (camera_pose_lookup) {
                        from_pose = camera_pose_lookup(prev_cut.camera_entity);
                    }
                }
            }
            if (!from_pose.has_value() && from_name.empty()) {
                const EvaluatedCamera cont = evaluate_continuous_camera(doc, t, entity_pos_lookup);
                if (cont.mode != EvaluatedCameraMode::None) {
                    from_pose = CameraPose{cont.pos, cont.rotation, cont.fov_deg};
                }
            }

            // Resolve TO pose (target cut camera, or continuous rail/rig)
            std::optional<CameraPose> to_pose;
            if (to_rail) {
                const EvaluatedCamera cont = evaluate_continuous_camera(doc, t, entity_pos_lookup);
                if (cont.mode != EvaluatedCameraMode::None) {
                    to_pose = CameraPose{cont.pos, cont.rotation, cont.fov_deg};
                }
            } else if (camera_pose_lookup) {
                to_pose = camera_pose_lookup(cut.camera_entity);
            }

            out.has_blend = true;
            out.blend_alpha = alpha;
            out.from_camera_entity = std::move(from_name);
            out.cut_camera_entity = to_rail ? std::string{} : cut.camera_entity;

            if (from_pose.has_value() && to_pose.has_value()) {
                out.mode = EvaluatedCameraMode::BlendedCut;
                out.pos = Float3{
                    safe_lerp_f32(from_pose->pos.x, to_pose->pos.x, alpha),
                    safe_lerp_f32(from_pose->pos.y, to_pose->pos.y, alpha),
                    safe_lerp_f32(from_pose->pos.z, to_pose->pos.z, alpha)
                };
                out.rotation = Quat::slerp(from_pose->rotation.normalized(),
                                           to_pose->rotation.normalized(),
                                           alpha).normalized();
                out.fov_deg = safe_clamp(
                    safe_lerp_f32(from_pose->fov_deg, to_pose->fov_deg, alpha),
                    kMinFovDeg, kMaxFovDeg, 60.0f);
                const Vec3 fwd = out.rotation.rotate(Vec3(0.0f, 0.0f, -1.0f));
                out.look_at = (Vec3(out.pos) + fwd * 5.0f).to_float3();
                return out;
            }
            if (to_pose.has_value()) {
                out.mode = EvaluatedCameraMode::BlendedCut;
                out.pos = safe_f3(to_pose->pos);
                out.rotation = to_pose->rotation.normalized();
                out.fov_deg = safe_clamp(to_pose->fov_deg, kMinFovDeg, kMaxFovDeg, 60.0f);
                const Vec3 fwd = out.rotation.rotate(Vec3(0.0f, 0.0f, -1.0f));
                out.look_at = (Vec3(out.pos) + fwd * 5.0f).to_float3();
                return out;
            }
            if (!to_rail) {
                out.mode = EvaluatedCameraMode::Cut;
                return out;
            }
        }

        if (!to_rail) {
            out.mode = EvaluatedCameraMode::Cut;
            out.cut_camera_entity = cut.camera_entity;
            if (camera_pose_lookup) {
                if (auto p = camera_pose_lookup(cut.camera_entity)) {
                    out.pos = safe_f3(p->pos);
                    out.rotation = p->rotation.normalized();
                    out.fov_deg = safe_clamp(p->fov_deg, kMinFovDeg, kMaxFovDeg, 60.0f);
                    const Vec3 fwd = out.rotation.rotate(Vec3(0.0f, 0.0f, -1.0f));
                    out.look_at = (Vec3(out.pos) + fwd * 5.0f).to_float3();
                }
            }
            return out;
        }
    }

    return evaluate_continuous_camera(doc, t, entity_pos_lookup);
}

} // namespace

EvaluatedCamera evaluate_sequence_camera_resolved(
    const SequenceDocument& doc,
    float time_sec,
    const EntityPositionLookup& entity_pos_lookup,
    const CameraPoseLookup& camera_pose_lookup) {
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;
    return evaluate_camera_cut_chain(doc, t, doc.camera_cuts.size(), 0u, entity_pos_lookup, camera_pose_lookup);
}

EvaluatedCamera evaluate_sequence_camera(
    const SequenceDocument& doc, float time_sec) noexcept {
    try {
        return evaluate_sequence_camera_resolved(doc, time_sec, {}, {});
    } catch (...) {
        return EvaluatedCamera{};
    }
}

EvaluatedPostProcess evaluate_post_process_track(
    const SequenceDocument& doc, float time_sec) noexcept {
    EvaluatedPostProcess out{};
    if (doc.post_process_keys.empty()) {
        return out;
    }
    out.active = true;
    const auto& keys = doc.post_process_keys;
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;

    auto from_key = [](const PostProcessKey& k) noexcept -> EvaluatedPostProcess {
        EvaluatedPostProcess ep{};
        ep.active = true;
        ep.exposure = safe_clamp(k.exposure, 0.01f, kMaxExposure, 1.0f);
        ep.dof_focus_dist = safe_clamp(k.dof_focus_dist, 0.05f, kMaxDofFocusDist, 10.0f);
        ep.dof_aperture = safe_clamp(k.dof_aperture, 0.0f, kMaxDofAperture, 0.0f);
        ep.dof_focal_length = safe_clamp(k.dof_focal_length, 10.0f, kMaxDofFocalLength, 50.0f);
        ep.bloom_intensity = (!std::isfinite(k.bloom_intensity) || k.bloom_intensity < 0.0f)
            ? -1.0f
            : std::clamp(k.bloom_intensity, 0.0f, kMaxBloomIntensity);
        ep.letterbox_aspect = (!std::isfinite(k.letterbox_aspect) || k.letterbox_aspect <= 0.0f)
            ? 0.0f
            : std::clamp(k.letterbox_aspect, 0.25f, kMaxLetterboxAspect);
        ep.fade_rgba = Float4{
            safe_clamp(k.fade_rgba.x, 0.0f, 1.0f, 0.0f),
            safe_clamp(k.fade_rgba.y, 0.0f, 1.0f, 0.0f),
            safe_clamp(k.fade_rgba.z, 0.0f, 1.0f, 0.0f),
            safe_clamp(k.fade_rgba.w, 0.0f, 1.0f, 0.0f)
        };
        return ep;
    };

    if (keys.size() == 1u || !std::isfinite(keys.front().time_sec) || t <= keys.front().time_sec) {
        return from_key(keys.front());
    }
    if (!std::isfinite(keys.back().time_sec) || t >= keys.back().time_sec) {
        return from_key(keys.back());
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < keys.size(); ++i) {
        if (std::isfinite(keys[i].time_sec) && keys[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const PostProcessKey& k0 = keys[seg];
    const PostProcessKey& k1 = keys[seg + 1u];
    const float span = k1.time_sec - k0.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        return from_key(k1);
    }

    out.exposure = safe_clamp(
        eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.exposure; }),
        0.01f, kMaxExposure, 1.0f);
    out.dof_focus_dist = safe_clamp(
        eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.dof_focus_dist; }),
        0.05f, kMaxDofFocusDist, 10.0f);
    out.dof_aperture = safe_clamp(
        eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.dof_aperture; }),
        0.0f, kMaxDofAperture, 0.0f);
    out.dof_focal_length = safe_clamp(
        eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.dof_focal_length; }),
        10.0f, kMaxDofFocalLength, 50.0f);
    if ((!std::isfinite(k0.bloom_intensity) || k0.bloom_intensity < 0.0f) &&
        (!std::isfinite(k1.bloom_intensity) || k1.bloom_intensity < 0.0f)) {
        out.bloom_intensity = -1.0f;
    } else {
        const float b = eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept {
            return std::isfinite(k.bloom_intensity) ? std::max(0.0f, k.bloom_intensity) : 0.0f;
        });
        out.bloom_intensity = safe_clamp(b, 0.0f, kMaxBloomIntensity, -1.0f);
    }
    if ((!std::isfinite(k0.letterbox_aspect) || k0.letterbox_aspect <= 0.0f) &&
        (!std::isfinite(k1.letterbox_aspect) || k1.letterbox_aspect <= 0.0f)) {
        out.letterbox_aspect = 0.0f;
    } else if (std::isfinite(k0.letterbox_aspect) && k0.letterbox_aspect > 0.0f &&
               std::isfinite(k1.letterbox_aspect) && k1.letterbox_aspect > 0.0f) {
        out.letterbox_aspect = safe_clamp(
            eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.letterbox_aspect; }),
            0.25f, kMaxLetterboxAspect, 0.0f);
    } else {
        const float raw_u = clamp_unit((t - k0.time_sec) / span);
        const float chosen = (raw_u >= 1.0f) ? k1.letterbox_aspect : k0.letterbox_aspect;
        out.letterbox_aspect = (!std::isfinite(chosen) || chosen <= 0.0f)
            ? 0.0f
            : std::clamp(chosen, 0.25f, kMaxLetterboxAspect);
    }
    out.fade_rgba = Float4{
        safe_clamp(eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.fade_rgba.x; }), 0.0f, 1.0f, 0.0f),
        safe_clamp(eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.fade_rgba.y; }), 0.0f, 1.0f, 0.0f),
        safe_clamp(eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.fade_rgba.z; }), 0.0f, 1.0f, 0.0f),
        safe_clamp(eval_key_channel(keys, seg, t, [](const PostProcessKey& k) noexcept { return k.fade_rgba.w; }), 0.0f, 1.0f, 0.0f)
    };
    return out;
}

std::optional<EvaluatedTransform> evaluate_transform_track(
    const TransformTrack& track, float time_sec) noexcept {
    if (track.keys.empty()) {
        return std::nullopt;
    }
    const auto euler_to_quat = [](Float3 deg) noexcept -> Quat {
        return Quat::from_euler_xyz(deg.x * kDegToRad, deg.y * kDegToRad, deg.z * kDegToRad).normalized();
    };

    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;
    if (track.keys.size() == 1u || t <= track.keys.front().time_sec) {
        const TransformKey& k = track.keys.front();
        return EvaluatedTransform{k.pos, euler_to_quat(k.rot_deg), k.scale, k.visible};
    }
    if (t >= track.keys.back().time_sec) {
        const TransformKey& k = track.keys.back();
        return EvaluatedTransform{k.pos, euler_to_quat(k.rot_deg), k.scale, k.visible};
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < track.keys.size(); ++i) {
        if (track.keys[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const TransformKey& k0 = track.keys[seg];
    const TransformKey& k1 = track.keys[seg + 1u];
    const float span = k1.time_sec - k0.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        return EvaluatedTransform{k1.pos, euler_to_quat(k1.rot_deg), k1.scale, k1.visible};
    }
    const float raw_u = clamp_unit((t - k0.time_sec) / span);
    const float u = evaluate_sequence_easing(k0.easing, raw_u);
    const Quat q0 = euler_to_quat(k0.rot_deg);
    const Quat q1 = euler_to_quat(k1.rot_deg);

    EvaluatedTransform out{};
    if (k0.curve_mode == CurveInterpMode::Easing && k0.tangent.is_default()) {
        out.pos = Float3{
            k0.pos.x + (k1.pos.x - k0.pos.x) * u,
            k0.pos.y + (k1.pos.y - k0.pos.y) * u,
            k0.pos.z + (k1.pos.z - k0.pos.z) * u
        };
        out.scale = Float3{
            k0.scale.x + (k1.scale.x - k0.scale.x) * u,
            k0.scale.y + (k1.scale.y - k0.scale.y) * u,
            k0.scale.z + (k1.scale.z - k0.scale.z) * u
        };
        out.rotation = (k0.easing == SequenceEasing::Step)
            ? ((raw_u >= 1.0f) ? q1 : q0)
            : Quat::slerp(q0, q1, u);
    } else {
        out.pos = Float3{
            eval_key_channel(track.keys, seg, t, [](const TransformKey& k) noexcept { return k.pos.x; }),
            eval_key_channel(track.keys, seg, t, [](const TransformKey& k) noexcept { return k.pos.y; }),
            eval_key_channel(track.keys, seg, t, [](const TransformKey& k) noexcept { return k.pos.z; })
        };
        out.scale = Float3{
            eval_key_channel(track.keys, seg, t, [](const TransformKey& k) noexcept { return k.scale.x; }),
            eval_key_channel(track.keys, seg, t, [](const TransformKey& k) noexcept { return k.scale.y; }),
            eval_key_channel(track.keys, seg, t, [](const TransformKey& k) noexcept { return k.scale.z; })
        };
        if (k0.curve_mode == CurveInterpMode::Step || k0.tangent.mode == TangentMode::Step) {
            out.rotation = (raw_u >= 1.0f) ? q1 : q0;
        } else {
            const float rot_u = clamp_unit(eval_key_channel(
                track.keys, seg, t, [&](const TransformKey& k) noexcept { return (&k == &k0) ? 0.0f : 1.0f; }));
            out.rotation = Quat::slerp(q0, q1, rot_u);
        }
    }
    out.visible = (raw_u >= 1.0f) ? k1.visible : k0.visible;
    return out;
}

std::optional<EvaluatedMaterial> evaluate_material_track(
    const MaterialTrack& track, float time_sec) noexcept {
    if (track.keys.empty()) {
        return std::nullopt;
    }
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;
    if (track.keys.size() == 1u || t <= track.keys.front().time_sec) {
        const MaterialKey& k = track.keys.front();
        return EvaluatedMaterial{k.albedo, k.emissive, k.roughness, k.metallic};
    }
    if (t >= track.keys.back().time_sec) {
        const MaterialKey& k = track.keys.back();
        return EvaluatedMaterial{k.albedo, k.emissive, k.roughness, k.metallic};
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < track.keys.size(); ++i) {
        if (track.keys[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const MaterialKey& k0 = track.keys[seg];
    const MaterialKey& k1 = track.keys[seg + 1u];
    const float span = k1.time_sec - k0.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        return EvaluatedMaterial{k1.albedo, k1.emissive, k1.roughness, k1.metallic};
    }

    EvaluatedMaterial out{};
    if (k0.curve_mode == CurveInterpMode::Easing && k0.tangent.is_default()) {
        const float raw_u = clamp_unit((t - k0.time_sec) / span);
        const float u = evaluate_sequence_easing(k0.easing, raw_u);
        out.albedo = Float4{
            k0.albedo.x + (k1.albedo.x - k0.albedo.x) * u,
            k0.albedo.y + (k1.albedo.y - k0.albedo.y) * u,
            k0.albedo.z + (k1.albedo.z - k0.albedo.z) * u,
            std::clamp(k0.albedo.w + (k1.albedo.w - k0.albedo.w) * u, 0.0f, 1.0f)
        };
        out.emissive = std::max(0.0f, k0.emissive + (k1.emissive - k0.emissive) * u);
        out.roughness = std::clamp(k0.roughness + (k1.roughness - k0.roughness) * u, 0.0f, 1.0f);
        out.metallic = std::clamp(k0.metallic + (k1.metallic - k0.metallic) * u, 0.0f, 1.0f);
    } else {
        out.albedo = Float4{
            std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.albedo.x; }), 0.0f, kMaxAlbedoChannel),
            std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.albedo.y; }), 0.0f, kMaxAlbedoChannel),
            std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.albedo.z; }), 0.0f, kMaxAlbedoChannel),
            std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.albedo.w; }), 0.0f, 1.0f)
        };
        out.emissive = std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.emissive; }), 0.0f, kMaxEmissive);
        out.roughness = std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.roughness; }), 0.0f, 1.0f);
        out.metallic = std::clamp(eval_key_channel(track.keys, seg, t, [](const MaterialKey& k) noexcept { return k.metallic; }), 0.0f, 1.0f);
    }
    return out;
}

std::optional<EvaluatedMaterialParam> evaluate_material_param_track(
    const MaterialParamTrack& track, float time_sec) noexcept {
    if (track.keys.empty()) {
        return std::nullopt;
    }
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;
    EvaluatedMaterialParam out{};
    out.target_entity = track.target_entity;
    out.param_name = track.param_name;
    out.value_kind = track.value_kind;

    if (track.keys.size() == 1u || t <= track.keys.front().time_sec) {
        out.value = track.keys.front().value;
        return out;
    }
    if (t >= track.keys.back().time_sec) {
        out.value = track.keys.back().value;
        return out;
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < track.keys.size(); ++i) {
        if (track.keys[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const MaterialParamKey& k0 = track.keys[seg];
    const MaterialParamKey& k1 = track.keys[seg + 1u];
    const float span = k1.time_sec - k0.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        out.value = k1.value;
        return out;
    }

    out.value = Float4{
        eval_key_channel(track.keys, seg, t, [](const MaterialParamKey& k) noexcept { return k.value.x; }),
        eval_key_channel(track.keys, seg, t, [](const MaterialParamKey& k) noexcept { return k.value.y; }),
        eval_key_channel(track.keys, seg, t, [](const MaterialParamKey& k) noexcept { return k.value.z; }),
        eval_key_channel(track.keys, seg, t, [](const MaterialParamKey& k) noexcept { return k.value.w; })
    };
    return out;
}

std::optional<EvaluatedAnimBlend> evaluate_anim_blend_track(
    const AnimBlendTrack& track, float time_sec) noexcept {
    if (track.keys.empty()) {
        return std::nullopt;
    }
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;
    auto from_key = [&](const AnimBlendKey& k) -> EvaluatedAnimBlend {
        EvaluatedAnimBlend out{};
        out.target_entity = track.target_entity;
        out.clip_index = k.clip_index;
        out.has_clip = k.has_clip;
        out.clip_time_sec = k.clip_time_sec;
        out.layer_index = k.layer_index;
        out.layer_weight = std::clamp(k.layer_weight, 0.0f, 1.0f);
        out.param_name = k.param_name;
        out.param_value = k.param_value;
        out.has_param = k.has_param;
        out.morph_index = k.morph_index;
        out.morph_weight = std::clamp(k.morph_weight, 0.0f, 1.0f);
        out.has_morph = k.has_morph;
        return out;
    };

    if (track.keys.size() == 1u || t <= track.keys.front().time_sec) {
        return from_key(track.keys.front());
    }
    if (t >= track.keys.back().time_sec) {
        return from_key(track.keys.back());
    }

    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < track.keys.size(); ++i) {
        if (track.keys[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const AnimBlendKey& k0 = track.keys[seg];
    const AnimBlendKey& k1 = track.keys[seg + 1u];
    const float span = k1.time_sec - k0.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        return from_key(k1);
    }

    EvaluatedAnimBlend out = from_key(k0);
    out.layer_weight = std::clamp(
        eval_key_channel(track.keys, seg, t, [](const AnimBlendKey& k) noexcept { return k.layer_weight; }),
        0.0f, 1.0f);
    if (k0.clip_time_sec >= 0.0f && k1.clip_time_sec >= 0.0f) {
        out.clip_time_sec = std::max(0.0f, eval_key_channel(
            track.keys, seg, t, [](const AnimBlendKey& k) noexcept { return std::max(0.0f, k.clip_time_sec); }));
    }
    if (k0.has_param || k1.has_param) {
        out.has_param = true;
        out.param_name = !k0.param_name.empty() ? k0.param_name : k1.param_name;
        out.param_value = eval_key_channel(
            track.keys, seg, t, [](const AnimBlendKey& k) noexcept { return k.param_value; });
    }
    if (k0.has_morph || k1.has_morph) {
        out.has_morph = true;
        out.morph_index = k0.has_morph ? k0.morph_index : k1.morph_index;
        out.morph_weight = std::clamp(
            eval_key_channel(track.keys, seg, t, [](const AnimBlendKey& k) noexcept { return k.morph_weight; }),
            0.0f, 1.0f);
    }
    return out;
}

std::optional<EvaluatedAtmosphere> evaluate_atmosphere_track(
    const AtmosphereTrack& track, float time_sec) noexcept {
    if (track.keys.empty()) {
        return std::nullopt;
    }
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;
    auto from_key = [](const AtmosphereKey& k) noexcept {
        return EvaluatedAtmosphere{
            k.sun_elevation_deg, k.sun_azimuth_deg, k.cloud_coverage,
            k.cloud_wind, k.aerial_perspective_strength
        };
    };
    if (track.keys.size() == 1u || t <= track.keys.front().time_sec) {
        return from_key(track.keys.front());
    }
    if (t >= track.keys.back().time_sec) {
        return from_key(track.keys.back());
    }
    size_t seg = 0u;
    for (size_t i = 0u; i + 1u < track.keys.size(); ++i) {
        if (track.keys[i].time_sec <= t) {
            seg = i;
        } else {
            break;
        }
    }
    const AtmosphereKey& k0 = track.keys[seg];
    const AtmosphereKey& k1 = track.keys[seg + 1u];
    const float span = k1.time_sec - k0.time_sec;
    if (!std::isfinite(span) || span <= 1e-7f) {
        return from_key(k1);
    }

    EvaluatedAtmosphere out{};
    if (k0.curve_mode == CurveInterpMode::Easing && k0.tangent.is_default()) {
        const float raw_u = clamp_unit((t - k0.time_sec) / span);
        const float u = evaluate_sequence_easing(k0.easing, raw_u);
        out.sun_elevation_deg = k0.sun_elevation_deg + (k1.sun_elevation_deg - k0.sun_elevation_deg) * u;
        out.sun_azimuth_deg = k0.sun_azimuth_deg + (k1.sun_azimuth_deg - k0.sun_azimuth_deg) * u;
        out.cloud_coverage = std::clamp(k0.cloud_coverage + (k1.cloud_coverage - k0.cloud_coverage) * u, 0.0f, 1.0f);
        out.cloud_wind = Float3{
            k0.cloud_wind.x + (k1.cloud_wind.x - k0.cloud_wind.x) * u,
            k0.cloud_wind.y + (k1.cloud_wind.y - k0.cloud_wind.y) * u,
            k0.cloud_wind.z + (k1.cloud_wind.z - k0.cloud_wind.z) * u
        };
        out.aerial_perspective_strength = std::clamp(
            k0.aerial_perspective_strength + (k1.aerial_perspective_strength - k0.aerial_perspective_strength) * u,
            0.0f, 4.0f);
    } else {
        out.sun_elevation_deg = std::clamp(
            eval_key_channel(track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.sun_elevation_deg; }),
            -90.0f, 90.0f);
        out.sun_azimuth_deg = eval_key_channel(
            track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.sun_azimuth_deg; });
        out.cloud_coverage = std::clamp(
            eval_key_channel(track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.cloud_coverage; }),
            0.0f, 1.0f);
        out.cloud_wind = Float3{
            eval_key_channel(track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.cloud_wind.x; }),
            eval_key_channel(track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.cloud_wind.y; }),
            eval_key_channel(track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.cloud_wind.z; })
        };
        out.aerial_perspective_strength = std::clamp(
            eval_key_channel(track.keys, seg, t, [](const AtmosphereKey& k) noexcept { return k.aerial_perspective_strength; }),
            0.0f, 4.0f);
    }
    return out;
}

std::vector<EvaluatedSubtitle> evaluate_sequence_subtitles(
    const SequenceDocument& doc, float time_sec) {
    std::vector<EvaluatedSubtitle> out;
    if (doc.subtitles.empty() || !std::isfinite(time_sec)) {
        return out;
    }
    const float t = std::max(0.0f, time_sec);
    for (const SubtitleEntry& s : doc.subtitles) {
        if (!std::isfinite(s.start_sec) || !std::isfinite(s.end_sec)) continue;
        if (t + 1e-6f >= s.start_sec && t < s.end_sec - 1e-6f) {
            out.push_back(EvaluatedSubtitle{s.start_sec, s.end_sec, s.speaker, s.text, s.color});
        }
    }
    return out;
}

CollectedCues collect_sequence_cues_in_interval(
    const SequenceDocument& doc,
    float prev_t,
    float curr_t,
    bool include_start_zero) {
    CollectedCues out{};
    if (!std::isfinite(prev_t) || !std::isfinite(curr_t) || curr_t < prev_t) {
        return out;
    }
    collect_keys_in_interval(doc.anim_cues, prev_t, curr_t, include_start_zero, out.anim_indices);
    collect_keys_in_interval(doc.audio_cues, prev_t, curr_t, include_start_zero, out.audio_indices);
    collect_keys_in_interval(doc.particle_cues, prev_t, curr_t, include_start_zero, out.particle_indices);
    collect_keys_in_interval(doc.event_cues, prev_t, curr_t, include_start_zero, out.event_indices);
    return out;
}

Status validate_sequence(const SequenceDocument& doc) {
    auto fail = [](std::string msg) -> Status {
        return std::unexpected(make_error(ErrorCode::ValidationError, std::move(msg)));
    };

    if (doc.name.empty()) {
        return fail("Sequence name cannot be empty");
    }
    if (doc.version == 0u || doc.version > kCurrentSequenceSchemaVersion) {
        return fail(std::format("Unsupported sequence schema version {} (supported: 1..{})",
                                doc.version, kCurrentSequenceSchemaVersion));
    }
    if (!is_finite_f(doc.duration_sec) || doc.duration_sec < 0.0f ||
        doc.duration_sec > kMaxSequenceDurationSec) {
        return fail("Sequence duration_sec must be finite and in [0, 86400]");
    }
    if (doc.camera_cuts.size() > kMaxSequenceKeysPerTrack ||
        doc.camera_rail.size() > kMaxSequenceKeysPerTrack ||
        doc.camera_rig.size() > kMaxSequenceKeysPerTrack ||
        doc.post_process_keys.size() > kMaxSequenceKeysPerTrack ||
        doc.transform_tracks.size() > kMaxSequenceTracks ||
        doc.material_tracks.size() > kMaxSequenceTracks ||
        doc.material_param_tracks.size() > kMaxSequenceTracks ||
        doc.anim_blend_tracks.size() > kMaxSequenceTracks ||
        doc.atmosphere_tracks.size() > kMaxSequenceTracks ||
        doc.subtitles.size() > kMaxSequenceCues ||
        doc.anim_cues.size() > kMaxSequenceCues ||
        doc.audio_cues.size() > kMaxSequenceCues ||
        doc.particle_cues.size() > kMaxSequenceCues ||
        doc.event_cues.size() > kMaxSequenceCues) {
        return fail("Sequence exceeds maximum track or keyframe limits");
    }

    auto check_key_time = [&](float t, float& prev, std::string_view label, size_t idx) -> Status {
        if (!is_finite_f(t) || t < 0.0f) {
            return fail(std::format("{} key {} has invalid negative/non-finite time", label, idx));
        }
        if (t > doc.duration_sec + 1e-5f) {
            return fail(std::format("{} key {} time ({}) exceeds sequence duration ({})",
                                    label, idx, t, doc.duration_sec));
        }
        if (idx > 0u && t < prev) {
            return fail(std::format("{} key {} time ({}) is not monotonically non-decreasing (prev {})",
                                    label, idx, t, prev));
        }
        prev = t;
        return {};
    };

    float prev = 0.0f;
    for (size_t i = 0; i < doc.camera_cuts.size(); ++i) {
        const CameraCutKey& c = doc.camera_cuts[i];
        if (auto st = check_key_time(c.time_sec, prev, "camera_cuts", i); !st) return st;
        if (!is_finite_f(c.blend_duration_sec) || c.blend_duration_sec < 0.0f ||
            c.blend_duration_sec > kMaxSequenceDurationSec) {
            return fail(std::format("camera_cuts key {} has invalid blend_duration_sec", i));
        }
        if (!is_valid_easing(c.blend_easing)) {
            return fail(std::format("camera_cuts key {} has invalid blend_easing", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.camera_rail.size(); ++i) {
        const CameraRailKey& k = doc.camera_rail[i];
        if (auto st = check_key_time(k.time_sec, prev, "camera_rail", i); !st) return st;
        if (!is_bounded_f3(k.pos, kMaxCoordAbs) || !is_bounded_f3(k.look_at, kMaxCoordAbs)) {
            return fail(std::format("camera_rail key {} has out-of-range or non-finite pos/look_at", i));
        }
        if (!is_finite_f(k.fov_deg) || k.fov_deg < kMinFovDeg || k.fov_deg > kMaxFovDeg) {
            return fail(std::format("camera_rail key {} has invalid fov_deg (must be in [1, 179])", i));
        }
        if (!is_finite_f(k.roll_deg) || std::abs(k.roll_deg) > 3600.0f) {
            return fail(std::format("camera_rail key {} has invalid roll_deg", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.camera_rig.size(); ++i) {
        const CameraRigKey& k = doc.camera_rig[i];
        if (auto st = check_key_time(k.time_sec, prev, "camera_rig", i); !st) return st;
        if (static_cast<uint8_t>(k.mode) > static_cast<uint8_t>(CameraRigMode::Crane)) {
            return fail(std::format("camera_rig key {} has invalid mode", i));
        }
        if (!is_bounded_f3(k.pos, kMaxCoordAbs) ||
            !is_bounded_f3(k.look_at, kMaxCoordAbs) ||
            !is_bounded_f3(k.crane_pivot, kMaxCoordAbs) ||
            !is_bounded_f3(k.look_at_offset, kMaxCoordAbs)) {
            return fail(std::format("camera_rig key {} has invalid position/pivot/offset", i));
        }
        if (!is_finite_f(k.crane_arm_length) || k.crane_arm_length < 0.0f || k.crane_arm_length > kMaxCraneArmLength ||
            !is_finite_f(k.crane_pitch_deg) || std::abs(k.crane_pitch_deg) > 3600.0f ||
            !is_finite_f(k.crane_yaw_deg) || std::abs(k.crane_yaw_deg) > 36000.0f ||
            !is_finite_f(k.crane_roll_deg) || std::abs(k.crane_roll_deg) > 3600.0f ||
            !is_finite_f(k.roll_deg) || std::abs(k.roll_deg) > 3600.0f) {
            return fail(std::format("camera_rig key {} has invalid crane/roll values", i));
        }
        if (!is_finite_f(k.fov_deg) || k.fov_deg < kMinFovDeg || k.fov_deg > kMaxFovDeg) {
            return fail(std::format("camera_rig key {} has invalid fov_deg", i));
        }
        if (!is_finite_f(k.shake_amplitude) || k.shake_amplitude < 0.0f || k.shake_amplitude > kMaxShakeAmp ||
            !is_finite_f(k.shake_frequency) || k.shake_frequency < 0.0f || k.shake_frequency > kMaxShakeFreq) {
            return fail(std::format("camera_rig key {} has invalid shake parameters", i));
        }
        if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
            return fail(std::format("camera_rig key {} has invalid curve/tangent", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.post_process_keys.size(); ++i) {
        const PostProcessKey& k = doc.post_process_keys[i];
        if (auto st = check_key_time(k.time_sec, prev, "post_process", i); !st) return st;
        if (!is_finite_f(k.exposure) || k.exposure <= 0.0f || k.exposure > kMaxExposure) {
            return fail(std::format("post_process key {} has invalid exposure", i));
        }
        if (!is_finite_f(k.dof_focus_dist) || k.dof_focus_dist <= 0.0f || k.dof_focus_dist > kMaxDofFocusDist ||
            !is_finite_f(k.dof_aperture) || k.dof_aperture < 0.0f || k.dof_aperture > kMaxDofAperture ||
            !is_finite_f(k.dof_focal_length) || k.dof_focal_length < 10.0f || k.dof_focal_length > kMaxDofFocalLength) {
            return fail(std::format("post_process key {} has invalid DOF parameters", i));
        }
        if (!is_finite_f(k.bloom_intensity) || k.bloom_intensity > kMaxBloomIntensity) {
            return fail(std::format("post_process key {} has invalid bloom_intensity", i));
        }
        if (!is_finite_f(k.letterbox_aspect) || k.letterbox_aspect < 0.0f || k.letterbox_aspect > kMaxLetterboxAspect) {
            return fail(std::format("post_process key {} has invalid letterbox_aspect", i));
        }
        if (!is_finite_f4(k.fade_rgba) ||
            k.fade_rgba.x < 0.0f || k.fade_rgba.x > 1.0f ||
            k.fade_rgba.y < 0.0f || k.fade_rgba.y > 1.0f ||
            k.fade_rgba.z < 0.0f || k.fade_rgba.z > 1.0f ||
            k.fade_rgba.w < 0.0f || k.fade_rgba.w > 1.0f) {
            return fail(std::format("post_process key {} has invalid fade_rgba", i));
        }
        if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
            return fail(std::format("post_process key {} has invalid curve/tangent", i));
        }
    }

    for (size_t ti = 0; ti < doc.transform_tracks.size(); ++ti) {
        const TransformTrack& tr = doc.transform_tracks[ti];
        if (tr.target_entity.empty()) {
            return fail(std::format("transform_track {} has empty target_entity", ti));
        }
        if (tr.keys.size() > kMaxSequenceKeysPerTrack) {
            return fail(std::format("transform_track '{}' exceeds keyframe limit", tr.target_entity));
        }
        prev = 0.0f;
        for (size_t ki = 0; ki < tr.keys.size(); ++ki) {
            const TransformKey& k = tr.keys[ki];
            if (auto st = check_key_time(k.time_sec, prev, "transform_track", ki); !st) return st;
            if (!is_bounded_f3(k.pos, kMaxCoordAbs) ||
                !is_bounded_f3(k.rot_deg, kMaxCoordAbs) ||
                !is_bounded_f3(k.scale, kMaxScaleAbs)) {
                return fail(std::format("transform_track '{}' key {} has invalid transform values",
                                        tr.target_entity, ki));
            }
            if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
                return fail(std::format("transform_track '{}' key {} has invalid easing/curve/tangent",
                                        tr.target_entity, ki));
            }
        }
    }

    for (size_t ti = 0; ti < doc.material_tracks.size(); ++ti) {
        const MaterialTrack& tr = doc.material_tracks[ti];
        if (tr.target_entity.empty()) {
            return fail(std::format("material_track {} has empty target_entity", ti));
        }
        if (tr.keys.size() > kMaxSequenceKeysPerTrack) {
            return fail(std::format("material_track '{}' exceeds keyframe limit", tr.target_entity));
        }
        prev = 0.0f;
        for (size_t ki = 0; ki < tr.keys.size(); ++ki) {
            const MaterialKey& k = tr.keys[ki];
            if (auto st = check_key_time(k.time_sec, prev, "material_track", ki); !st) return st;
            if (!is_finite_f4(k.albedo) ||
                k.albedo.x < 0.0f || k.albedo.x > kMaxAlbedoChannel ||
                k.albedo.y < 0.0f || k.albedo.y > kMaxAlbedoChannel ||
                k.albedo.z < 0.0f || k.albedo.z > kMaxAlbedoChannel ||
                k.albedo.w < 0.0f || k.albedo.w > 1.0f) {
                return fail(std::format("material_track '{}' key {} has invalid albedo",
                                        tr.target_entity, ki));
            }
            if (!is_finite_f(k.emissive) || k.emissive < 0.0f || k.emissive > kMaxEmissive) {
                return fail(std::format("material_track '{}' key {} has invalid emissive",
                                        tr.target_entity, ki));
            }
            if (!is_finite_f(k.roughness) || k.roughness < 0.0f || k.roughness > 1.0f ||
                !is_finite_f(k.metallic) || k.metallic < 0.0f || k.metallic > 1.0f) {
                return fail(std::format("material_track '{}' key {} has invalid roughness/metallic",
                                        tr.target_entity, ki));
            }
            if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
                return fail(std::format("material_track '{}' key {} has invalid easing/curve/tangent",
                                        tr.target_entity, ki));
            }
        }
    }

    for (size_t ti = 0; ti < doc.material_param_tracks.size(); ++ti) {
        const MaterialParamTrack& tr = doc.material_param_tracks[ti];
        if (tr.target_entity.empty() || tr.param_name.empty()) {
            return fail(std::format("material_param_track {} has empty target_entity or param_name", ti));
        }
        if (tr.value_kind != 0u && tr.value_kind != 2u && tr.value_kind != 3u) {
            return fail(std::format("material_param_track '{}' has invalid value_kind", tr.param_name));
        }
        if (tr.keys.size() > kMaxSequenceKeysPerTrack) {
            return fail(std::format("material_param_track '{}' exceeds keyframe limit", tr.param_name));
        }
        prev = 0.0f;
        for (size_t ki = 0; ki < tr.keys.size(); ++ki) {
            const MaterialParamKey& k = tr.keys[ki];
            if (auto st = check_key_time(k.time_sec, prev, "material_param_track", ki); !st) return st;
            if (!is_finite_f4(k.value)) {
                return fail(std::format("material_param_track '{}' key {} has non-finite value", tr.param_name, ki));
            }
            if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
                return fail(std::format("material_param_track '{}' key {} has invalid curve/tangent", tr.param_name, ki));
            }
        }
    }

    for (size_t ti = 0; ti < doc.anim_blend_tracks.size(); ++ti) {
        const AnimBlendTrack& tr = doc.anim_blend_tracks[ti];
        if (tr.target_entity.empty()) {
            return fail(std::format("anim_blend_track {} has empty target_entity", ti));
        }
        if (tr.keys.size() > kMaxSequenceKeysPerTrack) {
            return fail(std::format("anim_blend_track '{}' exceeds keyframe limit", tr.target_entity));
        }
        prev = 0.0f;
        for (size_t ki = 0; ki < tr.keys.size(); ++ki) {
            const AnimBlendKey& k = tr.keys[ki];
            if (auto st = check_key_time(k.time_sec, prev, "anim_blend_track", ki); !st) return st;
            if (!is_finite_f(k.layer_weight) || k.layer_weight < 0.0f || k.layer_weight > 1.0f ||
                !is_finite_f(k.morph_weight) || k.morph_weight < 0.0f || k.morph_weight > 1.0f ||
                !is_finite_f(k.param_value) || !is_finite_f(k.clip_time_sec)) {
                return fail(std::format("anim_blend_track '{}' key {} has invalid weight/param/time", tr.target_entity, ki));
            }
            if (k.has_param && k.param_name.empty()) {
                return fail(std::format("anim_blend_track '{}' key {} sets has_param with empty param_name", tr.target_entity, ki));
            }
            if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
                return fail(std::format("anim_blend_track '{}' key {} has invalid curve/tangent", tr.target_entity, ki));
            }
        }
    }

    for (size_t ti = 0; ti < doc.atmosphere_tracks.size(); ++ti) {
        const AtmosphereTrack& tr = doc.atmosphere_tracks[ti];
        if (tr.target_entity.empty()) {
            return fail(std::format("atmosphere_track {} has empty target_entity", ti));
        }
        if (tr.keys.size() > kMaxSequenceKeysPerTrack) {
            return fail(std::format("atmosphere_track '{}' exceeds keyframe limit", tr.target_entity));
        }
        prev = 0.0f;
        for (size_t ki = 0; ki < tr.keys.size(); ++ki) {
            const AtmosphereKey& k = tr.keys[ki];
            if (auto st = check_key_time(k.time_sec, prev, "atmosphere_track", ki); !st) return st;
            if (!is_finite_f(k.sun_elevation_deg) || k.sun_elevation_deg < -90.0f || k.sun_elevation_deg > 90.0f ||
                !is_finite_f(k.sun_azimuth_deg) ||
                !is_finite_f(k.cloud_coverage) || k.cloud_coverage < 0.0f || k.cloud_coverage > 1.0f ||
                !is_finite_f3(k.cloud_wind) ||
                !is_finite_f(k.aerial_perspective_strength) || k.aerial_perspective_strength < 0.0f || k.aerial_perspective_strength > 4.0f) {
                return fail(std::format("atmosphere_track '{}' key {} has invalid values",
                                        tr.target_entity, ki));
            }
            if (!is_valid_easing(k.easing) || !is_valid_curve_mode(k.curve_mode) || !is_valid_tangent(k.tangent)) {
                return fail(std::format("atmosphere_track '{}' key {} has invalid easing/curve/tangent",
                                        tr.target_entity, ki));
            }
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.subtitles.size(); ++i) {
        const SubtitleEntry& s = doc.subtitles[i];
        if (auto st = check_key_time(s.start_sec, prev, "subtitles", i); !st) return st;
        if (!is_finite_f(s.end_sec) || s.end_sec < s.start_sec || s.end_sec > doc.duration_sec + 1e-5f) {
            return fail(std::format("subtitles entry {} has invalid end_sec ({})", i, s.end_sec));
        }
        if (s.text.empty()) {
            return fail(std::format("subtitles entry {} has empty text", i));
        }
        if (!is_finite_f4(s.color) ||
            s.color.x < 0.0f || s.color.x > 1.0f ||
            s.color.y < 0.0f || s.color.y > 1.0f ||
            s.color.z < 0.0f || s.color.z > 1.0f ||
            s.color.w < 0.0f || s.color.w > 1.0f) {
            return fail(std::format("subtitles entry {} has invalid color", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.anim_cues.size(); ++i) {
        const AnimCueKey& c = doc.anim_cues[i];
        if (auto st = check_key_time(c.time_sec, prev, "anim_cues", i); !st) return st;
        if (c.target_entity.empty()) {
            return fail(std::format("anim_cues key {} has empty target_entity", i));
        }
        if (!is_finite_f(c.param_value)) {
            return fail(std::format("anim_cues key {} has non-finite param_value", i));
        }
        if (!c.has_clip && c.state_name.empty() && !c.has_param && !c.trigger_param) {
            return fail(std::format("anim_cues key {} must specify clip, state, param, or trigger", i));
        }
        if ((c.has_param || c.trigger_param) && c.param_name.empty()) {
            return fail(std::format("anim_cues key {} specifies param/trigger without param_name", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.audio_cues.size(); ++i) {
        const AudioCueKey& c = doc.audio_cues[i];
        if (auto st = check_key_time(c.time_sec, prev, "audio_cues", i); !st) return st;
        if (!validate_uri_string(c.clip_uri)) {
            return fail(std::format("audio_cues key {} has invalid clip_uri '{}'", i, c.clip_uri));
        }
        if (!is_bounded_f3(c.pos, kMaxCoordAbs)) {
            return fail(std::format("audio_cues key {} has invalid pos", i));
        }
        if (!is_finite_f(c.volume) || c.volume < 0.0f || c.volume > 10.0f ||
            !is_finite_f(c.pitch) || c.pitch < 0.01f || c.pitch > 16.0f) {
            return fail(std::format("audio_cues key {} has invalid volume/pitch", i));
        }
        if (!is_finite_f(c.min_distance) || c.min_distance <= 0.0f ||
            !is_finite_f(c.max_distance) || c.max_distance < c.min_distance) {
            return fail(std::format("audio_cues key {} has invalid distance attenuation range", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.particle_cues.size(); ++i) {
        const ParticleCueKey& c = doc.particle_cues[i];
        if (auto st = check_key_time(c.time_sec, prev, "particle_cues", i); !st) return st;
        if (c.target_entity.empty()) {
            return fail(std::format("particle_cues key {} has empty target_entity", i));
        }
        if (c.burst_count > kMaxParticleBurst) {
            return fail(std::format("particle_cues key {} burst_count exceeds limit", i));
        }
    }

    prev = 0.0f;
    for (size_t i = 0; i < doc.event_cues.size(); ++i) {
        const EventCueKey& c = doc.event_cues[i];
        if (auto st = check_key_time(c.time_sec, prev, "event_cues", i); !st) return st;
        if (c.event_name.empty()) {
            return fail(std::format("event_cues key {} has empty event_name", i));
        }
    }

    return {};
}

Result<SequenceDocument> parse_stseq(std::string_view text) {
    Lexer lex{text, 0u, 1u};
    Parser p{};
    for (;;) {
        auto tok = lex.next();
        if (!tok) return std::unexpected(tok.error());
        const bool eof = (tok->kind == TokKind::Eof);
        p.tokens.push_back(std::move(*tok));
        if (eof) break;
        if (p.tokens.size() > 2u * 1024u * 1024u) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Sequence file exceeds token limit"));
        }
    }

    auto kw = p.expect_string_or_ident();
    if (!kw || *kw != "sequence") {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Expected 'sequence \"<Name>\" { ... }' header"));
    }
    auto name = p.expect_string_or_ident();
    if (!name) return std::unexpected(name.error());
    if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());

    SequenceDocument doc{};
    doc.name = std::move(*name);
    doc.version = 1u; // Default to v1 if version field is omitted for legacy compatibility

    while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
        auto field = p.expect_string_or_ident();
        if (!field) return std::unexpected(field.error());

        if (*field == "version") {
            if (auto st = p.expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            auto v = p.expect_u32(); if (!v) return std::unexpected(v.error());
            doc.version = *v;
        } else if (*field == "duration" || *field == "duration_sec") {
            if (auto st = p.expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            auto v = p.expect_float(); if (!v) return std::unexpected(v.error());
            doc.duration_sec = *v;
        } else if (*field == "loop") {
            if (auto st = p.expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
            auto v = p.expect_bool(); if (!v) return std::unexpected(v.error());
            doc.loop = *v;
        } else if (*field == "camera_cuts") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "cut" && *kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'cut' or 'key' inside camera_cuts"));
                }
                auto ck = p.parse_camera_cut_entry(); if (!ck) return std::unexpected(ck.error());
                doc.camera_cuts.push_back(std::move(*ck));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "camera_rail") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside camera_rail"));
                }
                auto rk = p.parse_camera_rail_entry(); if (!rk) return std::unexpected(rk.error());
                doc.camera_rail.push_back(std::move(*rk));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "camera_rig") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside camera_rig"));
                }
                auto rk = p.parse_camera_rig_entry(); if (!rk) return std::unexpected(rk.error());
                doc.camera_rig.push_back(std::move(*rk));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "post_process" || *field == "post_process_track") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside post_process"));
                }
                auto pk = p.parse_post_process_key(); if (!pk) return std::unexpected(pk.error());
                doc.post_process_keys.push_back(std::move(*pk));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "transform_track") {
            auto target = p.expect_string_or_ident(); if (!target) return std::unexpected(target.error());
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            TransformTrack tr{};
            tr.target_entity = std::move(*target);
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside transform_track"));
                }
                auto tk = p.parse_transform_key(); if (!tk) return std::unexpected(tk.error());
                tr.keys.push_back(std::move(*tk));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
            doc.transform_tracks.push_back(std::move(tr));
        } else if (*field == "material_track") {
            auto target = p.expect_string_or_ident(); if (!target) return std::unexpected(target.error());
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            MaterialTrack tr{};
            tr.target_entity = std::move(*target);
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside material_track"));
                }
                auto mk = p.parse_material_key(); if (!mk) return std::unexpected(mk.error());
                tr.keys.push_back(std::move(*mk));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
            doc.material_tracks.push_back(std::move(tr));
        } else if (*field == "material_param_track") {
            auto target = p.expect_string_or_ident(); if (!target) return std::unexpected(target.error());
            auto pname = p.expect_string_or_ident(); if (!pname) return std::unexpected(pname.error());
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            MaterialParamTrack tr{};
            tr.target_entity = std::move(*target);
            tr.param_name = std::move(*pname);
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 == "kind" || *kw2 == "value_kind") {
                    if (auto st = p.expect(TokKind::Colon, "':'"); !st) return std::unexpected(st.error());
                    auto ks = p.expect_string_or_ident(); if (!ks) return std::unexpected(ks.error());
                    auto kv = parse_param_value_kind(*ks);
                    if (!kv) return std::unexpected(make_error(ErrorCode::ParseError, "Unknown material param kind '" + *ks + "'"));
                    tr.value_kind = *kv;
                } else if (*kw2 == "key") {
                    auto mk = p.parse_material_param_key(); if (!mk) return std::unexpected(mk.error());
                    tr.keys.push_back(std::move(*mk));
                } else {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'kind' or 'key' inside material_param_track"));
                }
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
            doc.material_param_tracks.push_back(std::move(tr));
        } else if (*field == "anim_blend_track") {
            auto target = p.expect_string_or_ident(); if (!target) return std::unexpected(target.error());
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            AnimBlendTrack tr{};
            tr.target_entity = std::move(*target);
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside anim_blend_track"));
                }
                auto ak = p.parse_anim_blend_key(); if (!ak) return std::unexpected(ak.error());
                tr.keys.push_back(std::move(*ak));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
            doc.anim_blend_tracks.push_back(std::move(tr));
        } else if (*field == "atmosphere_track") {
            auto target = p.expect_string_or_ident(); if (!target) return std::unexpected(target.error());
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            AtmosphereTrack tr{};
            tr.target_entity = std::move(*target);
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'key' inside atmosphere_track"));
                }
                auto ak = p.parse_atmosphere_key(); if (!ak) return std::unexpected(ak.error());
                tr.keys.push_back(std::move(*ak));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
            doc.atmosphere_tracks.push_back(std::move(tr));
        } else if (*field == "subtitles" || *field == "subtitle_track") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "entry" && *kw2 != "cue" && *kw2 != "key" && *kw2 != "line") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'entry' inside subtitles"));
                }
                auto se = p.parse_subtitle_entry(); if (!se) return std::unexpected(se.error());
                doc.subtitles.push_back(std::move(*se));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "anim_cues") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "cue" && *kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'cue' inside anim_cues"));
                }
                auto ck = p.parse_anim_cue(); if (!ck) return std::unexpected(ck.error());
                doc.anim_cues.push_back(std::move(*ck));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "audio_cues") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "cue" && *kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'cue' inside audio_cues"));
                }
                auto ck = p.parse_audio_cue(); if (!ck) return std::unexpected(ck.error());
                doc.audio_cues.push_back(std::move(*ck));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "particle_cues") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "cue" && *kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'cue' inside particle_cues"));
                }
                auto ck = p.parse_particle_cue(); if (!ck) return std::unexpected(ck.error());
                doc.particle_cues.push_back(std::move(*ck));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else if (*field == "event_cues") {
            if (auto st = p.expect(TokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());
            while (p.peek().kind != TokKind::RBrace && p.peek().kind != TokKind::Eof) {
                auto kw2 = p.expect_string_or_ident(); if (!kw2) return std::unexpected(kw2.error());
                if (*kw2 != "cue" && *kw2 != "key") {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Expected 'cue' inside event_cues"));
                }
                auto ck = p.parse_event_cue(); if (!ck) return std::unexpected(ck.error());
                doc.event_cues.push_back(std::move(*ck));
                p.skip_optional_comma();
            }
            if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        } else {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Unknown sequence block/field '" + *field + "'"));
        }
        p.skip_optional_comma();
    }

    if (auto st = p.expect(TokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
    if (p.peek().kind != TokKind::Eof) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unexpected trailing tokens after sequence block", p.peek().line)));
    }
    if (auto st = validate_sequence(doc); !st) return std::unexpected(st.error());
    return doc;
}

std::string format_stseq(const SequenceDocument& doc) {
    std::ostringstream out;
    out << "sequence " << escape_st_string(doc.name) << " {\n";
    out << "  version: " << doc.version << "\n";
    out << "  duration: " << fmt_f(doc.duration_sec) << "\n";
    out << "  loop: " << (doc.loop ? "true" : "false") << "\n";

    if (!doc.camera_rail.empty()) {
        out << "\n  camera_rail {\n";
        for (const CameraRailKey& k : doc.camera_rail) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", pos: " << fmt_f3(k.pos)
                << ", look_at: " << fmt_f3(k.look_at)
                << ", fov: " << fmt_f(k.fov_deg);
            if (k.roll_deg != 0.0f) {
                out << ", roll: " << fmt_f(k.roll_deg);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.camera_rig.empty()) {
        out << "\n  camera_rig {\n";
        for (const CameraRigKey& k : doc.camera_rig) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", mode: " << escape_st_string(camera_rig_mode_name(k.mode));
            if (k.mode == CameraRigMode::Crane) {
                out << ", crane_pivot: " << fmt_f3(k.crane_pivot)
                    << ", crane_arm_length: " << fmt_f(k.crane_arm_length)
                    << ", crane_pitch_deg: " << fmt_f(k.crane_pitch_deg)
                    << ", crane_yaw_deg: " << fmt_f(k.crane_yaw_deg);
                if (k.crane_roll_deg != 0.0f) out << ", crane_roll_deg: " << fmt_f(k.crane_roll_deg);
            } else {
                out << ", pos: " << fmt_f3(k.pos)
                    << ", look_at: " << fmt_f3(k.look_at);
            }
            out << ", fov: " << fmt_f(k.fov_deg);
            if (k.roll_deg != 0.0f) out << ", roll: " << fmt_f(k.roll_deg);
            if (!k.look_at_entity.empty()) out << ", look_at_entity: " << escape_st_string(k.look_at_entity);
            if (k.look_at_offset.x != 0.0f || k.look_at_offset.y != 0.0f || k.look_at_offset.z != 0.0f) {
                out << ", look_at_offset: " << fmt_f3(k.look_at_offset);
            }
            if (k.shake_amplitude > 0.0f) {
                out << ", shake_amplitude: " << fmt_f(k.shake_amplitude);
            }
            if (k.shake_amplitude > 0.0f || k.shake_frequency != 4.5f) {
                out << ", shake_frequency: " << fmt_f(k.shake_frequency);
            }
            if (k.shake_amplitude > 0.0f || k.shake_seed != 1337u) {
                out << ", shake_seed: " << k.shake_seed;
            }
            if (k.easing != SequenceEasing::Linear) {
                out << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            }
            if (k.curve_mode != CurveInterpMode::CatmullRom) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.camera_cuts.empty()) {
        out << "\n  camera_cuts {\n";
        for (const CameraCutKey& c : doc.camera_cuts) {
            out << "    cut { time: " << fmt_f(c.time_sec)
                << ", camera: " << escape_st_string(c.camera_entity);
            if (c.blend_duration_sec > 0.0f) {
                out << ", blend_duration: " << fmt_f(c.blend_duration_sec)
                    << ", blend_easing: " << escape_st_string(sequence_easing_name(c.blend_easing));
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.post_process_keys.empty()) {
        out << "\n  post_process {\n";
        for (const PostProcessKey& k : doc.post_process_keys) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", exposure: " << fmt_f(k.exposure)
                << ", dof_focus_dist: " << fmt_f(k.dof_focus_dist)
                << ", dof_aperture: " << fmt_f(k.dof_aperture)
                << ", dof_focal_length: " << fmt_f(k.dof_focal_length)
                << ", bloom_intensity: " << fmt_f(k.bloom_intensity)
                << ", letterbox_aspect: " << fmt_f(k.letterbox_aspect)
                << ", fade_rgba: " << fmt_f4(k.fade_rgba)
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            if (k.curve_mode != CurveInterpMode::Easing) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    for (const TransformTrack& tr : doc.transform_tracks) {
        out << "\n  transform_track " << escape_st_string(tr.target_entity) << " {\n";
        for (const TransformKey& k : tr.keys) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", pos: " << fmt_f3(k.pos)
                << ", rot: " << fmt_f3(k.rot_deg)
                << ", scale: " << fmt_f3(k.scale)
                << ", visible: " << (k.visible ? "true" : "false")
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            if (k.curve_mode != CurveInterpMode::Easing) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    for (const MaterialTrack& tr : doc.material_tracks) {
        out << "\n  material_track " << escape_st_string(tr.target_entity) << " {\n";
        for (const MaterialKey& k : tr.keys) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", albedo: " << fmt_f4(k.albedo)
                << ", emissive: " << fmt_f(k.emissive)
                << ", roughness: " << fmt_f(k.roughness)
                << ", metallic: " << fmt_f(k.metallic)
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            if (k.curve_mode != CurveInterpMode::Easing) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    for (const MaterialParamTrack& tr : doc.material_param_tracks) {
        out << "\n  material_param_track " << escape_st_string(tr.target_entity)
            << " " << escape_st_string(tr.param_name) << " {\n";
        out << "    kind: " << escape_st_string(param_value_kind_name(tr.value_kind)) << "\n";
        for (const MaterialParamKey& k : tr.keys) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", value: " << fmt_f4(k.value)
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            if (k.curve_mode != CurveInterpMode::Easing) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    for (const AnimBlendTrack& tr : doc.anim_blend_tracks) {
        out << "\n  anim_blend_track " << escape_st_string(tr.target_entity) << " {\n";
        for (const AnimBlendKey& k : tr.keys) {
            out << "    key { time: " << fmt_f(k.time_sec);
            if (k.has_clip) out << ", clip: " << k.clip_index;
            if (k.clip_time_sec >= 0.0f) out << ", clip_time: " << fmt_f(k.clip_time_sec);
            out << ", layer: " << k.layer_index
                << ", layer_weight: " << fmt_f(k.layer_weight);
            if (k.has_param) {
                out << ", param: " << escape_st_string(k.param_name)
                    << ", param_value: " << fmt_f(k.param_value);
            }
            if (k.has_morph) {
                out << ", morph: " << k.morph_index
                    << ", morph_weight: " << fmt_f(k.morph_weight);
            }
            out << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            if (k.curve_mode != CurveInterpMode::Easing) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    for (const AtmosphereTrack& tr : doc.atmosphere_tracks) {
        out << "\n  atmosphere_track " << escape_st_string(tr.target_entity) << " {\n";
        for (const AtmosphereKey& k : tr.keys) {
            out << "    key { time: " << fmt_f(k.time_sec)
                << ", sun_elevation_deg: " << fmt_f(k.sun_elevation_deg)
                << ", sun_azimuth_deg: " << fmt_f(k.sun_azimuth_deg)
                << ", cloud_coverage: " << fmt_f(k.cloud_coverage)
                << ", cloud_wind: " << fmt_f3(k.cloud_wind)
                << ", aerial_perspective_strength: " << fmt_f(k.aerial_perspective_strength)
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing));
            if (k.curve_mode != CurveInterpMode::Easing) {
                out << ", curve: " << escape_st_string(curve_interp_mode_name(k.curve_mode));
            }
            if (!k.tangent.is_default()) {
                out << ", tangent: " << fmt_tangent(k.tangent);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.subtitles.empty()) {
        out << "\n  subtitles {\n";
        for (const SubtitleEntry& s : doc.subtitles) {
            out << "    entry { start: " << fmt_f(s.start_sec)
                << ", end: " << fmt_f(s.end_sec);
            if (!s.speaker.empty()) {
                out << ", speaker: " << escape_st_string(s.speaker);
            }
            out << ", text: " << escape_st_string(s.text)
                << ", color: " << fmt_f4(s.color) << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.anim_cues.empty()) {
        out << "\n  anim_cues {\n";
        for (const AnimCueKey& c : doc.anim_cues) {
            out << "    cue { time: " << fmt_f(c.time_sec)
                << ", target: " << escape_st_string(c.target_entity);
            if (c.has_clip) out << ", clip: " << c.clip_index;
            if (!c.state_name.empty()) out << ", state: " << escape_st_string(c.state_name);
            if (c.trigger_param) {
                out << ", trigger: " << escape_st_string(c.param_name);
            } else if (c.has_param) {
                out << ", param: " << escape_st_string(c.param_name)
                    << ", value: " << fmt_f(c.param_value);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.audio_cues.empty()) {
        out << "\n  audio_cues {\n";
        for (const AudioCueKey& c : doc.audio_cues) {
            out << "    cue { time: " << fmt_f(c.time_sec)
                << ", clip: " << escape_st_string(c.clip_uri);
            if (!c.target_entity.empty()) {
                out << ", target: " << escape_st_string(c.target_entity);
            }
            out << ", pos: " << fmt_f3(c.pos)
                << ", volume: " << fmt_f(c.volume)
                << ", pitch: " << fmt_f(c.pitch)
                << ", min_distance: " << fmt_f(c.min_distance)
                << ", max_distance: " << fmt_f(c.max_distance)
                << ", spatial: " << (c.spatial ? "true" : "false") << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.particle_cues.empty()) {
        out << "\n  particle_cues {\n";
        for (const ParticleCueKey& c : doc.particle_cues) {
            out << "    cue { time: " << fmt_f(c.time_sec)
                << ", target: " << escape_st_string(c.target_entity)
                << ", burst: " << c.burst_count;
            if (c.set_enabled) {
                out << ", enabled: " << (c.enabled_value ? "true" : "false");
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.event_cues.empty()) {
        out << "\n  event_cues {\n";
        for (const EventCueKey& c : doc.event_cues) {
            out << "    cue { time: " << fmt_f(c.time_sec)
                << ", name: " << escape_st_string(c.event_name);
            if (!c.payload.empty()) {
                out << ", payload: " << escape_st_string(c.payload);
            }
            out << " }\n";
        }
        out << "  }\n";
    }

    out << "}\n";
    return out.str();
}

JsonValue sequence_to_json(const SequenceDocument& doc) {
    JsonValue root = JsonValue::make_object();
    root.set("name", doc.name);
    root.set("version", doc.version);
    root.set("duration_sec", static_cast<double>(canonical_zero(doc.duration_sec)));
    root.set("loop", doc.loop);

    JsonValue jcuts = JsonValue::make_array();
    for (const CameraCutKey& c : doc.camera_cuts) {
        JsonValue jc = JsonValue::make_object();
        jc.set("time_sec", static_cast<double>(canonical_zero(c.time_sec)));
        jc.set("camera_entity", c.camera_entity);
        if (c.blend_duration_sec > 0.0f) {
            jc.set("blend_duration_sec", static_cast<double>(canonical_zero(c.blend_duration_sec)));
            jc.set("blend_easing", std::string(sequence_easing_name(c.blend_easing)));
        }
        jcuts.push_back(std::move(jc));
    }
    root.set("camera_cuts", std::move(jcuts));

    JsonValue jrail = JsonValue::make_array();
    for (const CameraRailKey& k : doc.camera_rail) {
        JsonValue jk = JsonValue::make_object();
        jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
        jk.set("pos", f3_to_json(k.pos));
        jk.set("look_at", f3_to_json(k.look_at));
        jk.set("fov_deg", static_cast<double>(canonical_zero(k.fov_deg)));
        if (k.roll_deg != 0.0f) {
            jk.set("roll_deg", static_cast<double>(canonical_zero(k.roll_deg)));
        }
        jrail.push_back(std::move(jk));
    }
    root.set("camera_rail", std::move(jrail));

    if (!doc.camera_rig.empty()) {
        JsonValue jrig = JsonValue::make_array();
        for (const CameraRigKey& k : doc.camera_rig) {
            JsonValue jk = JsonValue::make_object();
            jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
            jk.set("mode", std::string(camera_rig_mode_name(k.mode)));
            jk.set("pos", f3_to_json(k.pos));
            jk.set("look_at", f3_to_json(k.look_at));
            jk.set("crane_pivot", f3_to_json(k.crane_pivot));
            jk.set("crane_arm_length", static_cast<double>(canonical_zero(k.crane_arm_length)));
            jk.set("crane_pitch_deg", static_cast<double>(canonical_zero(k.crane_pitch_deg)));
            jk.set("crane_yaw_deg", static_cast<double>(canonical_zero(k.crane_yaw_deg)));
            jk.set("crane_roll_deg", static_cast<double>(canonical_zero(k.crane_roll_deg)));
            jk.set("fov_deg", static_cast<double>(canonical_zero(k.fov_deg)));
            jk.set("roll_deg", static_cast<double>(canonical_zero(k.roll_deg)));
            jk.set("look_at_entity", k.look_at_entity);
            jk.set("look_at_offset", f3_to_json(k.look_at_offset));
            jk.set("shake_amplitude", static_cast<double>(canonical_zero(k.shake_amplitude)));
            jk.set("shake_frequency", static_cast<double>(canonical_zero(k.shake_frequency)));
            jk.set("shake_seed", k.shake_seed);
            jk.set("easing", std::string(sequence_easing_name(k.easing)));
            jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
            if (!k.tangent.is_default()) {
                jk.set("tangent", tangent_to_json(k.tangent));
            }
            jrig.push_back(std::move(jk));
        }
        root.set("camera_rig", std::move(jrig));
    }

    if (!doc.post_process_keys.empty()) {
        JsonValue jpp = JsonValue::make_array();
        for (const PostProcessKey& k : doc.post_process_keys) {
            JsonValue jk = JsonValue::make_object();
            jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
            jk.set("exposure", static_cast<double>(canonical_zero(k.exposure)));
            jk.set("dof_focus_dist", static_cast<double>(canonical_zero(k.dof_focus_dist)));
            jk.set("dof_aperture", static_cast<double>(canonical_zero(k.dof_aperture)));
            jk.set("dof_focal_length", static_cast<double>(canonical_zero(k.dof_focal_length)));
            jk.set("bloom_intensity", static_cast<double>(canonical_zero(k.bloom_intensity)));
            jk.set("letterbox_aspect", static_cast<double>(canonical_zero(k.letterbox_aspect)));
            jk.set("fade_rgba", f4_to_json(k.fade_rgba));
            jk.set("easing", std::string(sequence_easing_name(k.easing)));
            if (k.curve_mode != CurveInterpMode::Easing) {
                jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
            }
            if (!k.tangent.is_default()) {
                jk.set("tangent", tangent_to_json(k.tangent));
            }
            jpp.push_back(std::move(jk));
        }
        root.set("post_process_keys", std::move(jpp));
    }

    JsonValue jttracks = JsonValue::make_array();
    for (const TransformTrack& tr : doc.transform_tracks) {
        JsonValue jt = JsonValue::make_object();
        jt.set("target_entity", tr.target_entity);
        JsonValue jkeys = JsonValue::make_array();
        for (const TransformKey& k : tr.keys) {
            JsonValue jk = JsonValue::make_object();
            jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
            jk.set("pos", f3_to_json(k.pos));
            jk.set("rot_deg", f3_to_json(k.rot_deg));
            jk.set("scale", f3_to_json(k.scale));
            jk.set("visible", k.visible);
            jk.set("easing", std::string(sequence_easing_name(k.easing)));
            if (k.curve_mode != CurveInterpMode::Easing) {
                jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
            }
            if (!k.tangent.is_default()) {
                jk.set("tangent", tangent_to_json(k.tangent));
            }
            jkeys.push_back(std::move(jk));
        }
        jt.set("keys", std::move(jkeys));
        jttracks.push_back(std::move(jt));
    }
    root.set("transform_tracks", std::move(jttracks));

    JsonValue jmtracks = JsonValue::make_array();
    for (const MaterialTrack& tr : doc.material_tracks) {
        JsonValue jt = JsonValue::make_object();
        jt.set("target_entity", tr.target_entity);
        JsonValue jkeys = JsonValue::make_array();
        for (const MaterialKey& k : tr.keys) {
            JsonValue jk = JsonValue::make_object();
            jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
            jk.set("albedo", f4_to_json(k.albedo));
            jk.set("emissive", static_cast<double>(canonical_zero(k.emissive)));
            jk.set("roughness", static_cast<double>(canonical_zero(k.roughness)));
            jk.set("metallic", static_cast<double>(canonical_zero(k.metallic)));
            jk.set("easing", std::string(sequence_easing_name(k.easing)));
            if (k.curve_mode != CurveInterpMode::Easing) {
                jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
            }
            if (!k.tangent.is_default()) {
                jk.set("tangent", tangent_to_json(k.tangent));
            }
            jkeys.push_back(std::move(jk));
        }
        jt.set("keys", std::move(jkeys));
        jmtracks.push_back(std::move(jt));
    }
    root.set("material_tracks", std::move(jmtracks));

    if (!doc.material_param_tracks.empty()) {
        JsonValue jmptracks = JsonValue::make_array();
        for (const MaterialParamTrack& tr : doc.material_param_tracks) {
            JsonValue jt = JsonValue::make_object();
            jt.set("target_entity", tr.target_entity);
            jt.set("param_name", tr.param_name);
            jt.set("value_kind", std::string(param_value_kind_name(tr.value_kind)));
            JsonValue jkeys = JsonValue::make_array();
            for (const MaterialParamKey& k : tr.keys) {
                JsonValue jk = JsonValue::make_object();
                jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
                jk.set("value", f4_to_json(k.value));
                jk.set("easing", std::string(sequence_easing_name(k.easing)));
                if (k.curve_mode != CurveInterpMode::Easing) {
                    jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
                }
                if (!k.tangent.is_default()) {
                    jk.set("tangent", tangent_to_json(k.tangent));
                }
                jkeys.push_back(std::move(jk));
            }
            jt.set("keys", std::move(jkeys));
            jmptracks.push_back(std::move(jt));
        }
        root.set("material_param_tracks", std::move(jmptracks));
    }

    if (!doc.anim_blend_tracks.empty()) {
        JsonValue jabtracks = JsonValue::make_array();
        for (const AnimBlendTrack& tr : doc.anim_blend_tracks) {
            JsonValue jt = JsonValue::make_object();
            jt.set("target_entity", tr.target_entity);
            JsonValue jkeys = JsonValue::make_array();
            for (const AnimBlendKey& k : tr.keys) {
                JsonValue jk = JsonValue::make_object();
                jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
                jk.set("clip_index", k.clip_index);
                jk.set("has_clip", k.has_clip);
                jk.set("clip_time_sec", static_cast<double>(canonical_zero(k.clip_time_sec)));
                jk.set("layer_index", k.layer_index);
                jk.set("layer_weight", static_cast<double>(canonical_zero(k.layer_weight)));
                jk.set("param_name", k.param_name);
                jk.set("param_value", static_cast<double>(canonical_zero(k.param_value)));
                jk.set("has_param", k.has_param);
                jk.set("morph_index", k.morph_index);
                jk.set("morph_weight", static_cast<double>(canonical_zero(k.morph_weight)));
                jk.set("has_morph", k.has_morph);
                jk.set("easing", std::string(sequence_easing_name(k.easing)));
                if (k.curve_mode != CurveInterpMode::Easing) {
                    jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
                }
                if (!k.tangent.is_default()) {
                    jk.set("tangent", tangent_to_json(k.tangent));
                }
                jkeys.push_back(std::move(jk));
            }
            jt.set("keys", std::move(jkeys));
            jabtracks.push_back(std::move(jt));
        }
        root.set("anim_blend_tracks", std::move(jabtracks));
    }

    if (!doc.atmosphere_tracks.empty()) {
        JsonValue jatracks = JsonValue::make_array();
        for (const AtmosphereTrack& tr : doc.atmosphere_tracks) {
            JsonValue jt = JsonValue::make_object();
            jt.set("target_entity", tr.target_entity);
            JsonValue jkeys = JsonValue::make_array();
            for (const AtmosphereKey& k : tr.keys) {
                JsonValue jk = JsonValue::make_object();
                jk.set("time_sec", static_cast<double>(canonical_zero(k.time_sec)));
                jk.set("sun_elevation_deg", static_cast<double>(canonical_zero(k.sun_elevation_deg)));
                jk.set("sun_azimuth_deg", static_cast<double>(canonical_zero(k.sun_azimuth_deg)));
                jk.set("cloud_coverage", static_cast<double>(canonical_zero(k.cloud_coverage)));
                jk.set("cloud_wind", f3_to_json(k.cloud_wind));
                jk.set("aerial_perspective_strength", static_cast<double>(canonical_zero(k.aerial_perspective_strength)));
                jk.set("easing", std::string(sequence_easing_name(k.easing)));
                if (k.curve_mode != CurveInterpMode::Easing) {
                    jk.set("curve_mode", std::string(curve_interp_mode_name(k.curve_mode)));
                }
                if (!k.tangent.is_default()) {
                    jk.set("tangent", tangent_to_json(k.tangent));
                }
                jkeys.push_back(std::move(jk));
            }
            jt.set("keys", std::move(jkeys));
            jatracks.push_back(std::move(jt));
        }
        root.set("atmosphere_tracks", std::move(jatracks));
    }

    if (!doc.subtitles.empty()) {
        JsonValue jsubs = JsonValue::make_array();
        for (const SubtitleEntry& s : doc.subtitles) {
            JsonValue js = JsonValue::make_object();
            js.set("start_sec", static_cast<double>(canonical_zero(s.start_sec)));
            js.set("end_sec", static_cast<double>(canonical_zero(s.end_sec)));
            js.set("speaker", s.speaker);
            js.set("text", s.text);
            js.set("color", f4_to_json(s.color));
            jsubs.push_back(std::move(js));
        }
        root.set("subtitles", std::move(jsubs));
    }

    JsonValue janim = JsonValue::make_array();
    for (const AnimCueKey& c : doc.anim_cues) {
        JsonValue jc = JsonValue::make_object();
        jc.set("time_sec", static_cast<double>(canonical_zero(c.time_sec)));
        jc.set("target_entity", c.target_entity);
        jc.set("clip_index", c.clip_index);
        jc.set("has_clip", c.has_clip);
        jc.set("state_name", c.state_name);
        jc.set("param_name", c.param_name);
        jc.set("param_value", static_cast<double>(canonical_zero(c.param_value)));
        jc.set("has_param", c.has_param);
        jc.set("trigger_param", c.trigger_param);
        janim.push_back(std::move(jc));
    }
    root.set("anim_cues", std::move(janim));

    JsonValue jaudio = JsonValue::make_array();
    for (const AudioCueKey& c : doc.audio_cues) {
        JsonValue jc = JsonValue::make_object();
        jc.set("time_sec", static_cast<double>(canonical_zero(c.time_sec)));
        jc.set("clip_uri", c.clip_uri);
        jc.set("target_entity", c.target_entity);
        jc.set("pos", f3_to_json(c.pos));
        jc.set("volume", static_cast<double>(canonical_zero(c.volume)));
        jc.set("pitch", static_cast<double>(canonical_zero(c.pitch)));
        jc.set("min_distance", static_cast<double>(canonical_zero(c.min_distance)));
        jc.set("max_distance", static_cast<double>(canonical_zero(c.max_distance)));
        jc.set("spatial", c.spatial);
        jaudio.push_back(std::move(jc));
    }
    root.set("audio_cues", std::move(jaudio));

    JsonValue jpart = JsonValue::make_array();
    for (const ParticleCueKey& c : doc.particle_cues) {
        JsonValue jc = JsonValue::make_object();
        jc.set("time_sec", static_cast<double>(canonical_zero(c.time_sec)));
        jc.set("target_entity", c.target_entity);
        jc.set("burst_count", c.burst_count);
        jc.set("set_enabled", c.set_enabled);
        jc.set("enabled_value", c.enabled_value);
        jpart.push_back(std::move(jc));
    }
    root.set("particle_cues", std::move(jpart));

    JsonValue jev = JsonValue::make_array();
    for (const EventCueKey& c : doc.event_cues) {
        JsonValue jc = JsonValue::make_object();
        jc.set("time_sec", static_cast<double>(canonical_zero(c.time_sec)));
        jc.set("event_name", c.event_name);
        jc.set("payload", c.payload);
        jev.push_back(std::move(jc));
    }
    root.set("event_cues", std::move(jev));

    return root;
}

Result<SequenceDocument> sequence_from_json(const JsonValue& root) {
    auto fail = [](std::string msg) -> Result<SequenceDocument> {
        return std::unexpected(make_error(ErrorCode::ParseError, std::move(msg)));
    };
    if (!root.is_object()) {
        return fail("Sequence JSON root must be an object");
    }

    SequenceDocument doc{};
    doc.version = 1u;
    const JsonValue* jname = root.find("name");
    if (!jname || !jname->is_string()) return fail("Sequence JSON missing string 'name'");
    doc.name = jname->string_val;

    if (const JsonValue* jv = root.find("version")) {
        if (!json_get_u32(jv, doc.version)) return fail("Invalid sequence JSON 'version'");
    }
    if (!json_get_f32(root.find("duration_sec"), doc.duration_sec)) {
        if (!json_get_f32(root.find("duration"), doc.duration_sec)) {
            return fail("Sequence JSON missing finite 'duration_sec'");
        }
    }
    if (const JsonValue* jloop = root.find("loop")) {
        if (!jloop->is_bool()) return fail("Invalid sequence JSON 'loop'");
        doc.loop = jloop->bool_val;
    }

    if (const JsonValue* jcuts = root.find("camera_cuts")) {
        if (!jcuts->is_array() || jcuts->array_val.size() > kMaxSequenceKeysPerTrack) {
            return fail("Invalid 'camera_cuts' array in sequence JSON");
        }
        doc.camera_cuts.reserve(jcuts->array_val.size());
        for (const JsonValue& jc : jcuts->array_val) {
            if (!jc.is_object()) return fail("camera_cuts entry must be an object");
            CameraCutKey ck{};
            if (!json_get_f32(jc.find("time_sec"), ck.time_sec)) return fail("Invalid camera_cut time_sec");
            if (const JsonValue* cam = jc.find("camera_entity"); cam && cam->is_string()) {
                ck.camera_entity = cam->string_val;
            }
            if (const JsonValue* bd = jc.find("blend_duration_sec")) {
                if (!json_get_f32(bd, ck.blend_duration_sec)) return fail("Invalid camera_cut blend_duration_sec");
            }
            if (const JsonValue* be = jc.find("blend_easing")) {
                if (!be->is_string()) return fail("Invalid camera_cut blend_easing");
                auto ep = parse_sequence_easing(be->string_val);
                if (!ep) return fail("Unknown camera_cut blend_easing: " + be->string_val);
                ck.blend_easing = *ep;
            }
            doc.camera_cuts.push_back(std::move(ck));
        }
    }

    if (const JsonValue* jrail = root.find("camera_rail")) {
        if (!jrail->is_array() || jrail->array_val.size() > kMaxSequenceKeysPerTrack) {
            return fail("Invalid 'camera_rail' array in sequence JSON");
        }
        doc.camera_rail.reserve(jrail->array_val.size());
        for (const JsonValue& jk : jrail->array_val) {
            if (!jk.is_object()) return fail("camera_rail entry must be an object");
            CameraRailKey rk{};
            if (!json_get_f32(jk.find("time_sec"), rk.time_sec) ||
                !json_get_f3(jk.find("pos"), rk.pos) ||
                !json_get_f3(jk.find("look_at"), rk.look_at) ||
                !json_get_f32(jk.find("fov_deg"), rk.fov_deg)) {
                return fail("Invalid camera_rail key in sequence JSON");
            }
            if (const JsonValue* jr = jk.find("roll_deg")) {
                if (!json_get_f32(jr, rk.roll_deg)) return fail("Invalid camera_rail roll_deg");
            }
            doc.camera_rail.push_back(rk);
        }
    }

    if (const JsonValue* jrig = root.find("camera_rig")) {
        if (!jrig->is_array() || jrig->array_val.size() > kMaxSequenceKeysPerTrack) {
            return fail("Invalid 'camera_rig' array in sequence JSON");
        }
        doc.camera_rig.reserve(jrig->array_val.size());
        for (const JsonValue& jk : jrig->array_val) {
            if (!jk.is_object()) return fail("camera_rig entry must be an object");
            CameraRigKey rk{};
            if (!json_get_f32(jk.find("time_sec"), rk.time_sec)) return fail("Invalid camera_rig time_sec");
            if (const JsonValue* jm = jk.find("mode")) {
                if (!jm->is_string()) return fail("Invalid camera_rig mode");
                auto m = parse_camera_rig_mode(jm->string_val);
                if (!m) return fail("Unknown camera_rig mode: " + jm->string_val);
                rk.mode = *m;
            }
            if (const JsonValue* jp = jk.find("pos"); jp && !json_get_f3(jp, rk.pos)) return fail("Invalid camera_rig pos");
            if (const JsonValue* jl = jk.find("look_at"); jl && !json_get_f3(jl, rk.look_at)) return fail("Invalid camera_rig look_at");
            if (const JsonValue* jcp = jk.find("crane_pivot"); jcp && !json_get_f3(jcp, rk.crane_pivot)) return fail("Invalid camera_rig crane_pivot");
            if (const JsonValue* jca = jk.find("crane_arm_length"); jca && !json_get_f32(jca, rk.crane_arm_length)) return fail("Invalid camera_rig crane_arm_length");
            if (const JsonValue* jcpitch = jk.find("crane_pitch_deg"); jcpitch && !json_get_f32(jcpitch, rk.crane_pitch_deg)) return fail("Invalid camera_rig crane_pitch_deg");
            if (const JsonValue* jcyaw = jk.find("crane_yaw_deg"); jcyaw && !json_get_f32(jcyaw, rk.crane_yaw_deg)) return fail("Invalid camera_rig crane_yaw_deg");
            if (const JsonValue* jcroll = jk.find("crane_roll_deg"); jcroll && !json_get_f32(jcroll, rk.crane_roll_deg)) return fail("Invalid camera_rig crane_roll_deg");
            if (const JsonValue* jfov = jk.find("fov_deg"); jfov && !json_get_f32(jfov, rk.fov_deg)) return fail("Invalid camera_rig fov_deg");
            if (const JsonValue* jroll = jk.find("roll_deg"); jroll && !json_get_f32(jroll, rk.roll_deg)) return fail("Invalid camera_rig roll_deg");
            if (const JsonValue* jle = jk.find("look_at_entity"); jle && jle->is_string()) rk.look_at_entity = jle->string_val;
            if (const JsonValue* jlo = jk.find("look_at_offset"); jlo && !json_get_f3(jlo, rk.look_at_offset)) return fail("Invalid camera_rig look_at_offset");
            if (const JsonValue* jsa = jk.find("shake_amplitude"); jsa && !json_get_f32(jsa, rk.shake_amplitude)) return fail("Invalid camera_rig shake_amplitude");
            if (const JsonValue* jsf = jk.find("shake_frequency"); jsf && !json_get_f32(jsf, rk.shake_frequency)) return fail("Invalid camera_rig shake_frequency");
            if (const JsonValue* jss = jk.find("shake_seed"); jss && !json_get_u32(jss, rk.shake_seed)) return fail("Invalid camera_rig shake_seed");
            if (const JsonValue* je = jk.find("easing")) {
                if (!je->is_string()) return fail("Invalid camera_rig easing");
                auto ep = parse_sequence_easing(je->string_val);
                if (!ep) return fail("Unknown camera_rig easing: " + je->string_val);
                rk.easing = *ep;
            }
            if (!json_read_optional_curve_fields(jk, rk.tangent, rk.curve_mode)) {
                return fail("Invalid camera_rig curve/tangent");
            }
            doc.camera_rig.push_back(std::move(rk));
        }
    }

    if (const JsonValue* jpp = root.find("post_process_keys")) {
        if (!jpp->is_array() || jpp->array_val.size() > kMaxSequenceKeysPerTrack) {
            return fail("Invalid 'post_process_keys' array in sequence JSON");
        }
        doc.post_process_keys.reserve(jpp->array_val.size());
        for (const JsonValue& jk : jpp->array_val) {
            if (!jk.is_object()) return fail("post_process_keys entry must be an object");
            PostProcessKey pk{};
            if (!json_get_f32(jk.find("time_sec"), pk.time_sec)) return fail("Invalid post_process time_sec");
            if (const JsonValue* v = jk.find("exposure"); v && !json_get_f32(v, pk.exposure)) return fail("Invalid post_process exposure");
            if (const JsonValue* v = jk.find("dof_focus_dist"); v && !json_get_f32(v, pk.dof_focus_dist)) return fail("Invalid post_process dof_focus_dist");
            if (const JsonValue* v = jk.find("dof_aperture"); v && !json_get_f32(v, pk.dof_aperture)) return fail("Invalid post_process dof_aperture");
            if (const JsonValue* v = jk.find("dof_focal_length"); v && !json_get_f32(v, pk.dof_focal_length)) return fail("Invalid post_process dof_focal_length");
            if (const JsonValue* v = jk.find("bloom_intensity"); v && !json_get_f32(v, pk.bloom_intensity)) return fail("Invalid post_process bloom_intensity");
            if (const JsonValue* v = jk.find("letterbox_aspect"); v && !json_get_f32(v, pk.letterbox_aspect)) return fail("Invalid post_process letterbox_aspect");
            if (const JsonValue* v = jk.find("fade_rgba"); v && !json_get_f4(v, pk.fade_rgba)) return fail("Invalid post_process fade_rgba");
            if (const JsonValue* je = jk.find("easing")) {
                if (!je->is_string()) return fail("Invalid post_process easing");
                auto ep = parse_sequence_easing(je->string_val);
                if (!ep) return fail("Unknown post_process easing: " + je->string_val);
                pk.easing = *ep;
            }
            if (!json_read_optional_curve_fields(jk, pk.tangent, pk.curve_mode)) {
                return fail("Invalid post_process curve/tangent");
            }
            doc.post_process_keys.push_back(pk);
        }
    }

    if (const JsonValue* jtt = root.find("transform_tracks")) {
        if (!jtt->is_array() || jtt->array_val.size() > kMaxSequenceTracks) {
            return fail("Invalid 'transform_tracks' array in sequence JSON");
        }
        doc.transform_tracks.reserve(jtt->array_val.size());
        for (const JsonValue& jt : jtt->array_val) {
            if (!jt.is_object()) return fail("transform_track must be an object");
            const JsonValue* target = jt.find("target_entity");
            const JsonValue* jkeys = jt.find("keys");
            if (!target || !target->is_string() || !jkeys || !jkeys->is_array() ||
                jkeys->array_val.size() > kMaxSequenceKeysPerTrack) {
                return fail("Invalid transform_track entry in sequence JSON");
            }
            TransformTrack tr{};
            tr.target_entity = target->string_val;
            tr.keys.reserve(jkeys->array_val.size());
            for (const JsonValue& jk : jkeys->array_val) {
                if (!jk.is_object()) return fail("transform_track key must be an object");
                TransformKey tk{};
                if (!json_get_f32(jk.find("time_sec"), tk.time_sec) ||
                    !json_get_f3(jk.find("pos"), tk.pos) ||
                    !json_get_f3(jk.find("rot_deg"), tk.rot_deg) ||
                    !json_get_f3(jk.find("scale"), tk.scale)) {
                    return fail("Invalid transform_track key values in sequence JSON");
                }
                if (const JsonValue* jv = jk.find("visible")) {
                    if (!jv->is_bool()) return fail("Invalid transform_track key visible flag");
                    tk.visible = jv->bool_val;
                }
                if (const JsonValue* je = jk.find("easing")) {
                    if (!je->is_string()) return fail("Invalid transform_track key easing");
                    auto ep = parse_sequence_easing(je->string_val);
                    if (!ep) return fail("Unknown transform_track easing: " + je->string_val);
                    tk.easing = *ep;
                }
                if (!json_read_optional_curve_fields(jk, tk.tangent, tk.curve_mode)) {
                    return fail("Invalid transform_track curve/tangent");
                }
                tr.keys.push_back(tk);
            }
            doc.transform_tracks.push_back(std::move(tr));
        }
    }

    if (const JsonValue* jmt = root.find("material_tracks")) {
        if (!jmt->is_array() || jmt->array_val.size() > kMaxSequenceTracks) {
            return fail("Invalid 'material_tracks' array in sequence JSON");
        }
        doc.material_tracks.reserve(jmt->array_val.size());
        for (const JsonValue& jt : jmt->array_val) {
            if (!jt.is_object()) return fail("material_track must be an object");
            const JsonValue* target = jt.find("target_entity");
            const JsonValue* jkeys = jt.find("keys");
            if (!target || !target->is_string() || !jkeys || !jkeys->is_array() ||
                jkeys->array_val.size() > kMaxSequenceKeysPerTrack) {
                return fail("Invalid material_track entry in sequence JSON");
            }
            MaterialTrack tr{};
            tr.target_entity = target->string_val;
            tr.keys.reserve(jkeys->array_val.size());
            for (const JsonValue& jk : jkeys->array_val) {
                if (!jk.is_object()) return fail("material_track key must be an object");
                MaterialKey mk{};
                if (!json_get_f32(jk.find("time_sec"), mk.time_sec) ||
                    !json_get_f4(jk.find("albedo"), mk.albedo) ||
                    !json_get_f32(jk.find("emissive"), mk.emissive) ||
                    !json_get_f32(jk.find("roughness"), mk.roughness) ||
                    !json_get_f32(jk.find("metallic"), mk.metallic)) {
                    return fail("Invalid material_track key values in sequence JSON");
                }
                if (const JsonValue* je = jk.find("easing")) {
                    if (!je->is_string()) return fail("Invalid material_track key easing");
                    auto ep = parse_sequence_easing(je->string_val);
                    if (!ep) return fail("Unknown material_track easing: " + je->string_val);
                    mk.easing = *ep;
                }
                if (!json_read_optional_curve_fields(jk, mk.tangent, mk.curve_mode)) {
                    return fail("Invalid material_track curve/tangent");
                }
                tr.keys.push_back(mk);
            }
            doc.material_tracks.push_back(std::move(tr));
        }
    }

    if (const JsonValue* jmpt = root.find("material_param_tracks")) {
        if (!jmpt->is_array() || jmpt->array_val.size() > kMaxSequenceTracks) {
            return fail("Invalid 'material_param_tracks' array in sequence JSON");
        }
        doc.material_param_tracks.reserve(jmpt->array_val.size());
        for (const JsonValue& jt : jmpt->array_val) {
            if (!jt.is_object()) return fail("material_param_track must be an object");
            const JsonValue* target = jt.find("target_entity");
            const JsonValue* pname = jt.find("param_name");
            const JsonValue* jkeys = jt.find("keys");
            if (!target || !target->is_string() || !pname || !pname->is_string() ||
                !jkeys || !jkeys->is_array() || jkeys->array_val.size() > kMaxSequenceKeysPerTrack) {
                return fail("Invalid material_param_track entry in sequence JSON");
            }
            MaterialParamTrack tr{};
            tr.target_entity = target->string_val;
            tr.param_name = pname->string_val;
            if (const JsonValue* jvk = jt.find("value_kind")) {
                if (jvk->is_string()) {
                    auto kv = parse_param_value_kind(jvk->string_val);
                    if (!kv) return fail("Unknown material_param_track value_kind: " + jvk->string_val);
                    tr.value_kind = *kv;
                } else {
                    uint32_t v = 0u;
                    if (!json_get_u32(jvk, v) || (v != 0u && v != 2u && v != 3u)) return fail("Invalid material_param_track value_kind");
                    tr.value_kind = static_cast<uint8_t>(v);
                }
            }
            tr.keys.reserve(jkeys->array_val.size());
            for (const JsonValue& jk : jkeys->array_val) {
                if (!jk.is_object()) return fail("material_param_track key must be an object");
                MaterialParamKey mk{};
                if (!json_get_f32(jk.find("time_sec"), mk.time_sec)) return fail("Invalid material_param key time_sec");
                const JsonValue* jv = jk.find("value");
                if (jv && jv->is_number()) {
                    float f = 0.0f;
                    if (!json_get_f32(jv, f)) return fail("Invalid material_param scalar value");
                    mk.value = Float4{f, 0.0f, 0.0f, 1.0f};
                } else if (!json_get_f4(jv, mk.value)) {
                    return fail("Invalid material_param key value");
                }
                if (const JsonValue* je = jk.find("easing")) {
                    if (!je->is_string()) return fail("Invalid material_param key easing");
                    auto ep = parse_sequence_easing(je->string_val);
                    if (!ep) return fail("Unknown material_param easing: " + je->string_val);
                    mk.easing = *ep;
                }
                if (!json_read_optional_curve_fields(jk, mk.tangent, mk.curve_mode)) {
                    return fail("Invalid material_param curve/tangent");
                }
                tr.keys.push_back(mk);
            }
            doc.material_param_tracks.push_back(std::move(tr));
        }
    }

    if (const JsonValue* jabt = root.find("anim_blend_tracks")) {
        if (!jabt->is_array() || jabt->array_val.size() > kMaxSequenceTracks) {
            return fail("Invalid 'anim_blend_tracks' array in sequence JSON");
        }
        doc.anim_blend_tracks.reserve(jabt->array_val.size());
        for (const JsonValue& jt : jabt->array_val) {
            if (!jt.is_object()) return fail("anim_blend_track must be an object");
            const JsonValue* target = jt.find("target_entity");
            const JsonValue* jkeys = jt.find("keys");
            if (!target || !target->is_string() || !jkeys || !jkeys->is_array() ||
                jkeys->array_val.size() > kMaxSequenceKeysPerTrack) {
                return fail("Invalid anim_blend_track entry in sequence JSON");
            }
            AnimBlendTrack tr{};
            tr.target_entity = target->string_val;
            tr.keys.reserve(jkeys->array_val.size());
            for (const JsonValue& jk : jkeys->array_val) {
                if (!jk.is_object()) return fail("anim_blend_track key must be an object");
                AnimBlendKey ak{};
                if (!json_get_f32(jk.find("time_sec"), ak.time_sec)) return fail("Invalid anim_blend time_sec");
                if (const JsonValue* v = jk.find("clip_index"); v && !json_get_u32(v, ak.clip_index)) return fail("Invalid anim_blend clip_index");
                if (const JsonValue* v = jk.find("has_clip"); v && v->is_bool()) ak.has_clip = v->bool_val;
                if (const JsonValue* v = jk.find("clip_time_sec"); v && !json_get_f32(v, ak.clip_time_sec)) return fail("Invalid anim_blend clip_time_sec");
                if (const JsonValue* v = jk.find("layer_index"); v && !json_get_u32(v, ak.layer_index)) return fail("Invalid anim_blend layer_index");
                if (const JsonValue* v = jk.find("layer_weight"); v && !json_get_f32(v, ak.layer_weight)) return fail("Invalid anim_blend layer_weight");
                if (const JsonValue* v = jk.find("param_name"); v && v->is_string()) ak.param_name = v->string_val;
                if (const JsonValue* v = jk.find("param_value"); v && !json_get_f32(v, ak.param_value)) return fail("Invalid anim_blend param_value");
                if (const JsonValue* v = jk.find("has_param"); v && v->is_bool()) ak.has_param = v->bool_val;
                if (const JsonValue* v = jk.find("morph_index"); v && !json_get_u32(v, ak.morph_index)) return fail("Invalid anim_blend morph_index");
                if (const JsonValue* v = jk.find("morph_weight"); v && !json_get_f32(v, ak.morph_weight)) return fail("Invalid anim_blend morph_weight");
                if (const JsonValue* v = jk.find("has_morph"); v && v->is_bool()) ak.has_morph = v->bool_val;
                if (const JsonValue* je = jk.find("easing")) {
                    if (!je->is_string()) return fail("Invalid anim_blend key easing");
                    auto ep = parse_sequence_easing(je->string_val);
                    if (!ep) return fail("Unknown anim_blend easing: " + je->string_val);
                    ak.easing = *ep;
                }
                if (!json_read_optional_curve_fields(jk, ak.tangent, ak.curve_mode)) {
                    return fail("Invalid anim_blend curve/tangent");
                }
                tr.keys.push_back(std::move(ak));
            }
            doc.anim_blend_tracks.push_back(std::move(tr));
        }
    }

    if (const JsonValue* jat = root.find("atmosphere_tracks")) {
        if (!jat->is_array() || jat->array_val.size() > kMaxSequenceTracks) {
            return fail("Invalid 'atmosphere_tracks' array in sequence JSON");
        }
        doc.atmosphere_tracks.reserve(jat->array_val.size());
        for (const JsonValue& jt : jat->array_val) {
            if (!jt.is_object()) return fail("atmosphere_track must be an object");
            const JsonValue* target = jt.find("target_entity");
            const JsonValue* jkeys = jt.find("keys");
            if (!target || !target->is_string() || !jkeys || !jkeys->is_array() ||
                jkeys->array_val.size() > kMaxSequenceKeysPerTrack) {
                return fail("Invalid atmosphere_track entry in sequence JSON");
            }
            AtmosphereTrack tr{};
            tr.target_entity = target->string_val;
            tr.keys.reserve(jkeys->array_val.size());
            for (const JsonValue& jk : jkeys->array_val) {
                if (!jk.is_object()) return fail("atmosphere_track key must be an object");
                AtmosphereKey ak{};
                if (!json_get_f32(jk.find("time_sec"), ak.time_sec) ||
                    !json_get_f32(jk.find("sun_elevation_deg"), ak.sun_elevation_deg) ||
                    !json_get_f32(jk.find("sun_azimuth_deg"), ak.sun_azimuth_deg) ||
                    !json_get_f32(jk.find("cloud_coverage"), ak.cloud_coverage) ||
                    !json_get_f3(jk.find("cloud_wind"), ak.cloud_wind) ||
                    !json_get_f32(jk.find("aerial_perspective_strength"), ak.aerial_perspective_strength)) {
                    return fail("Invalid atmosphere_track key values in sequence JSON");
                }
                if (const JsonValue* je = jk.find("easing")) {
                    if (!je->is_string()) return fail("Invalid atmosphere_track key easing");
                    auto ep = parse_sequence_easing(je->string_val);
                    if (!ep) return fail("Unknown atmosphere_track easing: " + je->string_val);
                    ak.easing = *ep;
                }
                if (!json_read_optional_curve_fields(jk, ak.tangent, ak.curve_mode)) {
                    return fail("Invalid atmosphere_track curve/tangent");
                }
                tr.keys.push_back(ak);
            }
            doc.atmosphere_tracks.push_back(std::move(tr));
        }
    }

    if (const JsonValue* jsubs = root.find("subtitles")) {
        if (!jsubs->is_array() || jsubs->array_val.size() > kMaxSequenceCues) {
            return fail("Invalid 'subtitles' array in sequence JSON");
        }
        doc.subtitles.reserve(jsubs->array_val.size());
        for (const JsonValue& js : jsubs->array_val) {
            if (!js.is_object()) return fail("subtitles entry must be an object");
            SubtitleEntry se{};
            const JsonValue* jtxt = js.find("text");
            if (!json_get_f32(js.find("start_sec"), se.start_sec) ||
                !json_get_f32(js.find("end_sec"), se.end_sec) ||
                !jtxt || !jtxt->is_string()) {
                return fail("Invalid subtitle entry in sequence JSON");
            }
            se.text = jtxt->string_val;
            if (const JsonValue* jsp = js.find("speaker"); jsp && jsp->is_string()) se.speaker = jsp->string_val;
            if (const JsonValue* jcol = js.find("color"); jcol && !json_get_f4(jcol, se.color)) return fail("Invalid subtitle color");
            doc.subtitles.push_back(std::move(se));
        }
    }

    if (const JsonValue* janim = root.find("anim_cues")) {
        if (!janim->is_array() || janim->array_val.size() > kMaxSequenceCues) {
            return fail("Invalid 'anim_cues' array in sequence JSON");
        }
        doc.anim_cues.reserve(janim->array_val.size());
        for (const JsonValue& jc : janim->array_val) {
            if (!jc.is_object()) return fail("anim_cue must be an object");
            AnimCueKey c{};
            const JsonValue* target = jc.find("target_entity");
            if (!json_get_f32(jc.find("time_sec"), c.time_sec) || !target || !target->is_string()) {
                return fail("Invalid anim_cue in sequence JSON");
            }
            c.target_entity = target->string_val;
            if (const JsonValue* jhc = jc.find("has_clip"); jhc && jhc->is_bool()) c.has_clip = jhc->bool_val;
            if (const JsonValue* jci = jc.find("clip_index")) {
                if (!json_get_u32(jci, c.clip_index)) return fail("Invalid anim_cue clip_index");
            }
            if (const JsonValue* jst = jc.find("state_name"); jst && jst->is_string()) c.state_name = jst->string_val;
            if (const JsonValue* jpn = jc.find("param_name"); jpn && jpn->is_string()) c.param_name = jpn->string_val;
            if (const JsonValue* jpv = jc.find("param_value")) {
                if (!json_get_f32(jpv, c.param_value)) return fail("Invalid anim_cue param_value");
            }
            if (const JsonValue* jhp = jc.find("has_param"); jhp && jhp->is_bool()) c.has_param = jhp->bool_val;
            if (const JsonValue* jtr = jc.find("trigger_param"); jtr && jtr->is_bool()) c.trigger_param = jtr->bool_val;
            doc.anim_cues.push_back(std::move(c));
        }
    }

    if (const JsonValue* jaudio = root.find("audio_cues")) {
        if (!jaudio->is_array() || jaudio->array_val.size() > kMaxSequenceCues) {
            return fail("Invalid 'audio_cues' array in sequence JSON");
        }
        doc.audio_cues.reserve(jaudio->array_val.size());
        for (const JsonValue& jc : jaudio->array_val) {
            if (!jc.is_object()) return fail("audio_cue must be an object");
            AudioCueKey c{};
            const JsonValue* clip = jc.find("clip_uri");
            if (!json_get_f32(jc.find("time_sec"), c.time_sec) || !clip || !clip->is_string()) {
                return fail("Invalid audio_cue in sequence JSON");
            }
            c.clip_uri = clip->string_val;
            if (const JsonValue* tgt = jc.find("target_entity"); tgt && tgt->is_string()) c.target_entity = tgt->string_val;
            if (const JsonValue* jp = jc.find("pos")) {
                if (!json_get_f3(jp, c.pos)) return fail("Invalid audio_cue pos");
            }
            if (const JsonValue* jv = jc.find("volume")) {
                if (!json_get_f32(jv, c.volume)) return fail("Invalid audio_cue volume");
            }
            if (const JsonValue* jpt = jc.find("pitch")) {
                if (!json_get_f32(jpt, c.pitch)) return fail("Invalid audio_cue pitch");
            }
            if (const JsonValue* jmn = jc.find("min_distance")) {
                if (!json_get_f32(jmn, c.min_distance)) return fail("Invalid audio_cue min_distance");
            }
            if (const JsonValue* jmx = jc.find("max_distance")) {
                if (!json_get_f32(jmx, c.max_distance)) return fail("Invalid audio_cue max_distance");
            }
            if (const JsonValue* jsp = jc.find("spatial"); jsp && jsp->is_bool()) c.spatial = jsp->bool_val;
            doc.audio_cues.push_back(std::move(c));
        }
    }

    if (const JsonValue* jpart = root.find("particle_cues")) {
        if (!jpart->is_array() || jpart->array_val.size() > kMaxSequenceCues) {
            return fail("Invalid 'particle_cues' array in sequence JSON");
        }
        doc.particle_cues.reserve(jpart->array_val.size());
        for (const JsonValue& jc : jpart->array_val) {
            if (!jc.is_object()) return fail("particle_cue must be an object");
            ParticleCueKey c{};
            const JsonValue* tgt = jc.find("target_entity");
            if (!json_get_f32(jc.find("time_sec"), c.time_sec) || !tgt || !tgt->is_string()) {
                return fail("Invalid particle_cue in sequence JSON");
            }
            c.target_entity = tgt->string_val;
            if (const JsonValue* jb = jc.find("burst_count")) {
                if (!json_get_u32(jb, c.burst_count)) return fail("Invalid particle_cue burst_count");
            }
            if (const JsonValue* jse = jc.find("set_enabled"); jse && jse->is_bool()) c.set_enabled = jse->bool_val;
            if (const JsonValue* jev = jc.find("enabled_value"); jev && jev->is_bool()) c.enabled_value = jev->bool_val;
            doc.particle_cues.push_back(std::move(c));
        }
    }

    if (const JsonValue* jev = root.find("event_cues")) {
        if (!jev->is_array() || jev->array_val.size() > kMaxSequenceCues) {
            return fail("Invalid 'event_cues' array in sequence JSON");
        }
        doc.event_cues.reserve(jev->array_val.size());
        for (const JsonValue& jc : jev->array_val) {
            if (!jc.is_object()) return fail("event_cue must be an object");
            EventCueKey c{};
            const JsonValue* en = jc.find("event_name");
            if (!json_get_f32(jc.find("time_sec"), c.time_sec) || !en || !en->is_string()) {
                return fail("Invalid event_cue in sequence JSON");
            }
            c.event_name = en->string_val;
            if (const JsonValue* jp = jc.find("payload"); jp && jp->is_string()) c.payload = jp->string_val;
            doc.event_cues.push_back(std::move(c));
        }
    }

    if (auto st = validate_sequence(doc); !st) return std::unexpected(st.error());
    return doc;
}

Result<SequenceDocument> load_stseq(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open sequence file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to read sequence file: " + path.string()));
    }
    const std::string text = oss.str();

    size_t first = 0u;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first])) != 0) {
        ++first;
    }
    if (first < text.size() && text[first] == '{') {
        auto jres = parse_json(text);
        if (!jres) return std::unexpected(jres.error());
        return sequence_from_json(*jres);
    }
    return parse_stseq(text);
}

Status save_stseq(const std::filesystem::path& path, const SequenceDocument& doc) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty sequence file path"));
    }
    if (auto st = validate_sequence(doc); !st) {
        return st;
    }

    const bool is_json = (path.extension() == ".json");
    const std::string content = is_json
        ? (dump_json(sequence_to_json(doc), 2) + "\n")
        : format_stseq(doc);

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create sequence parent directory: " + ec.message()));
        }
    }

    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp = path;
    tmp += ".tmp." + std::to_string(core::os_pid()) + "." +
           std::to_string(tmp_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to open temp sequence file: " + tmp.string()));
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed writing temp sequence file: " + tmp.string()));
        }
    }

    Status rep = core::os_atomic_replace_file(tmp, path);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return rep;
    }
    return {};
}

uint64_t compute_sequence_hash(const SequenceDocument& doc) {
    return fnv1a_64(format_stseq(doc));
}

std::vector<std::string> extract_sequence_dependencies(const SequenceDocument& doc) {
    std::vector<std::string> deps;
    std::unordered_set<std::string> seen;
    for (const AudioCueKey& c : doc.audio_cues) {
        if (c.clip_uri.empty() || c.clip_uri.starts_with("proc://")) {
            continue;
        }
        if (seen.insert(c.clip_uri).second) {
            deps.push_back(c.clip_uri);
        }
    }
    std::sort(deps.begin(), deps.end());
    return deps;
}

} // namespace stratum::scene
