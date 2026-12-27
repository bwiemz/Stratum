#include "stratum/scene/sequence.hpp"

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
    return name.empty() || name == "rail" || name == "__rail__";
}

[[nodiscard]] float centripetal_knot_dt(Vec3 a, Vec3 b) noexcept {
    const float d2 = length_sq(b - a);
    if (!std::isfinite(d2) || d2 <= 1e-12f) {
        return 1e-4f;
    }
    // alpha = 0.5 -> ||b - a||^0.5 = sqrt(sqrt(d2))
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
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), num);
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
            const auto [ptr, ec] = std::from_chars(t.text.data(), t.text.data() + t.text.size(), parsed_f);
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
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown camera rail key field '" + *k + "'"));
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
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unknown material key field '" + *k + "'"));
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

} // namespace

std::string_view sequence_easing_name(SequenceEasing easing) noexcept {
    switch (easing) {
        case SequenceEasing::Step:           return "step";
        case SequenceEasing::Linear:         return "linear";
        case SequenceEasing::EaseInQuad:     return "ease_in_quad";
        case SequenceEasing::EaseOutQuad:    return "ease_out_quad";
        case SequenceEasing::EaseInOutCubic: return "ease_in_out_cubic";
        case SequenceEasing::Smoothstep:     return "smoothstep";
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
    }
    return u;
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

EvaluatedCamera evaluate_sequence_camera(
    const SequenceDocument& doc, float time_sec) noexcept {
    EvaluatedCamera out{};
    const float t = std::isfinite(time_sec) ? std::max(0.0f, time_sec) : 0.0f;

    // 1. Check latest active camera cut at or before time_sec
    const CameraCutKey* active_cut = nullptr;
    for (const CameraCutKey& cut : doc.camera_cuts) {
        if (cut.time_sec <= t + 1e-6f) {
            active_cut = &cut;
        } else {
            break;
        }
    }
    if (active_cut && !is_rail_camera_alias(active_cut->camera_entity)) {
        out.mode = EvaluatedCameraMode::Cut;
        out.cut_camera_entity = active_cut->camera_entity;
        return out;
    }

    // 2. Evaluate centripetal Catmull-Rom camera rail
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
        out.rotation = sequence_look_at_rotation(out.pos, out.look_at);
        return out;
    }
    if (t >= doc.camera_rail.back().time_sec) {
        const CameraRailKey& k = doc.camera_rail.back();
        out.pos = k.pos;
        out.look_at = k.look_at;
        out.fov_deg = std::clamp(k.fov_deg, kMinFovDeg, kMaxFovDeg);
        out.rotation = sequence_look_at_rotation(out.pos, out.look_at);
        return out;
    }

    // Find segment [i, i+1] where rail[i].time_sec <= t < rail[i+1].time_sec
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
        out.rotation = sequence_look_at_rotation(out.pos, out.look_at);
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

    // Evaluate pos, look_at, and fov_deg each with their OWN centripetal knots so a stationary
    // camera (p0==p1 or p2==p3) panning look_at or zooming fov never divides by pos's knot delta.
    out.pos = evaluate_centripetal_catmull_rom(p0, k1.pos, k2.pos, p3, u);
    out.look_at = evaluate_centripetal_catmull_rom(l0, k1.look_at, k2.look_at, l3, u);
    const float eval_fov = evaluate_centripetal_catmull_rom_1d(f0, k1.fov_deg, k2.fov_deg, f3, u);
    out.fov_deg = std::clamp(eval_fov, kMinFovDeg, kMaxFovDeg);
    out.rotation = sequence_look_at_rotation(out.pos, out.look_at);
    return out;
}

std::optional<EvaluatedTransform> evaluate_transform_track(
    const TransformTrack& track, float time_sec) noexcept {
    if (track.keys.empty()) {
        return std::nullopt;
    }
    constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;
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
    out.pos = Float3{
        k0.pos.x + (k1.pos.x - k0.pos.x) * u,
        k0.pos.y + (k1.pos.y - k0.pos.y) * u,
        k0.pos.z + (k1.pos.z - k0.pos.z) * u
    };
    out.rotation = (k0.easing == SequenceEasing::Step)
        ? ((raw_u >= 1.0f) ? q1 : q0)
        : Quat::slerp(q0, q1, u);
    out.scale = Float3{
        k0.scale.x + (k1.scale.x - k0.scale.x) * u,
        k0.scale.y + (k1.scale.y - k0.scale.y) * u,
        k0.scale.z + (k1.scale.z - k0.scale.z) * u
    };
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
    const float raw_u = clamp_unit((t - k0.time_sec) / span);
    const float u = evaluate_sequence_easing(k0.easing, raw_u);

    EvaluatedMaterial out{};
    out.albedo = Float4{
        k0.albedo.x + (k1.albedo.x - k0.albedo.x) * u,
        k0.albedo.y + (k1.albedo.y - k0.albedo.y) * u,
        k0.albedo.z + (k1.albedo.z - k0.albedo.z) * u,
        std::clamp(k0.albedo.w + (k1.albedo.w - k0.albedo.w) * u, 0.0f, 1.0f)
    };
    out.emissive = std::max(0.0f, k0.emissive + (k1.emissive - k0.emissive) * u);
    out.roughness = std::clamp(k0.roughness + (k1.roughness - k0.roughness) * u, 0.0f, 1.0f);
    out.metallic = std::clamp(k0.metallic + (k1.metallic - k0.metallic) * u, 0.0f, 1.0f);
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
    const float raw_u = clamp_unit((t - k0.time_sec) / span);
    const float u = evaluate_sequence_easing(k0.easing, raw_u);
    EvaluatedAtmosphere out{};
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
        doc.transform_tracks.size() > kMaxSequenceTracks ||
        doc.material_tracks.size() > kMaxSequenceTracks ||
        doc.atmosphere_tracks.size() > kMaxSequenceTracks ||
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
        if (auto st = check_key_time(doc.camera_cuts[i].time_sec, prev, "camera_cuts", i); !st) return st;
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
            if (static_cast<uint8_t>(k.easing) > static_cast<uint8_t>(SequenceEasing::Smoothstep)) {
                return fail(std::format("transform_track '{}' key {} has invalid easing enum",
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
            if (static_cast<uint8_t>(k.easing) > static_cast<uint8_t>(SequenceEasing::Smoothstep)) {
                return fail(std::format("material_track '{}' key {} has invalid easing enum",
                                        tr.target_entity, ki));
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
            if (static_cast<uint8_t>(k.easing) > static_cast<uint8_t>(SequenceEasing::Smoothstep)) {
                return fail(std::format("atmosphere_track '{}' key {} has invalid easing enum",
                                        tr.target_entity, ki));
            }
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
                << ", fov: " << fmt_f(k.fov_deg) << " }\n";
        }
        out << "  }\n";
    }

    if (!doc.camera_cuts.empty()) {
        out << "\n  camera_cuts {\n";
        for (const CameraCutKey& c : doc.camera_cuts) {
            out << "    cut { time: " << fmt_f(c.time_sec)
                << ", camera: " << escape_st_string(c.camera_entity) << " }\n";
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
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing)) << " }\n";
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
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing)) << " }\n";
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
                << ", easing: " << escape_st_string(sequence_easing_name(k.easing)) << " }\n";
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
        jrail.push_back(std::move(jk));
    }
    root.set("camera_rail", std::move(jrail));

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
            jkeys.push_back(std::move(jk));
        }
        jt.set("keys", std::move(jkeys));
        jmtracks.push_back(std::move(jt));
    }
    root.set("material_tracks", std::move(jmtracks));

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
                jkeys.push_back(std::move(jk));
            }
            jt.set("keys", std::move(jkeys));
            jatracks.push_back(std::move(jt));
        }
        root.set("atmosphere_tracks", std::move(jatracks));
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
            doc.camera_rail.push_back(rk);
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
                tr.keys.push_back(mk);
            }
            doc.material_tracks.push_back(std::move(tr));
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
                tr.keys.push_back(ak);
            }
            doc.atmosphere_tracks.push_back(std::move(tr));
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

    // Auto-detect JSON vs DSL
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
