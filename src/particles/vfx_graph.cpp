#include "stratum/particles/vfx_graph.hpp"

#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::particles {

namespace {

namespace fs = std::filesystem;

constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
constexpr float kMaxSafeFloat = 1.0e6f;
constexpr size_t kMaxVfxArrayElements = 1024u;

inline void fnv_mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ULL;
}

inline void fnv_mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (int s = 0; s < 32; s += 8) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (int s = 0; s < 64; s += 8) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_f32(uint64_t& h, float v) noexcept {
    if (v == 0.0f) v = 0.0f;
    fnv_mix_u32(h, std::bit_cast<uint32_t>(v));
}

inline bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool is_finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline Vec3 safe_normalize(Vec3 v, Vec3 fallback) noexcept {
    if (!is_finite_vec3(v)) return fallback;
    const float ls = length_sq(v);
    if (std::isfinite(ls) && ls > 1e-12f) {
        return v * (1.0f / std::sqrt(ls));
    }
    return fallback;
}

inline bool has_control_chars(std::string_view sv) noexcept {
    for (unsigned char c : sv) {
        if (c < 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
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

std::string format_f32(float v) {
    const float clean = (v == 0.0f) ? 0.0f : v;
    return std::format("{:.9g}", clean);
}

std::string format_f3(Float3 v) {
    return std::format("[{}, {}, {}]", format_f32(v.x), format_f32(v.y), format_f32(v.z));
}

std::string format_f4(Float4 v) {
    return std::format("[{}, {}, {}, {}]",
                       format_f32(v.x), format_f32(v.y), format_f32(v.z), format_f32(v.w));
}

// ============================================================================
// Strict RFC-8259 JSON DOM Parser (rejects duplicate keys, NaN/Inf, overflows)
// ============================================================================

struct StrictJsonVal {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double nval = 0.0;
    uint64_t uval = 0ULL;
    bool is_uint = false;
    std::string sval;
    std::vector<StrictJsonVal> aval;
    std::vector<std::string> okeys;
    std::vector<StrictJsonVal> ovals;

    [[nodiscard]] const StrictJsonVal* find(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (size_t i = 0u; i < okeys.size(); ++i) {
            if (okeys[i] == key) return &ovals[i];
        }
        return nullptr;
    }
};

class VfxStrictJsonParser {
public:
    explicit VfxStrictJsonParser(std::string_view src) : src_(src) {}

    [[nodiscard]] Result<StrictJsonVal> parse() {
        if (src_.size() > kMaxVfxJsonBytes) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format(".stvfx JSON exceeds maximum size ({} bytes)", kMaxVfxJsonBytes)));
        }
        skip_ws();
        auto val = parse_value(0u);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Trailing characters after .stvfx JSON root"));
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

    Result<StrictJsonVal> parse_value(uint32_t depth) {
        if (depth > kMaxVfxJsonDepth) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, ".stvfx JSON nesting depth exceeds limit"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Unexpected end of .stvfx JSON input"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1u);
        if (c == '[') return parse_array(depth + 1u);
        if (c == '"') return parse_string_val();
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4u;
            StrictJsonVal v;
            v.kind = StrictJsonVal::Kind::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5u;
            StrictJsonVal v;
            v.kind = StrictJsonVal::Kind::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4u;
            return StrictJsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Unexpected token '{}' in .stvfx JSON at byte {}", c, pos_)));
    }

    Result<StrictJsonVal> parse_string_val() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in .stvfx JSON"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == '"') {
                ++pos_;
                StrictJsonVal v;
                v.kind = StrictJsonVal::Kind::String;
                v.sval = std::move(out);
                return v;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unescaped control character in .stvfx JSON string"));
            }
            ++pos_;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Truncated string escape in .stvfx JSON"));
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
                            return std::unexpected(make_error(
                                ErrorCode::ParseError, "Truncated \\u escape in .stvfx JSON"));
                        }
                        uint32_t cp = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const int n = hex_nibble(src_[pos_++]);
                            if (n < 0) {
                                return std::unexpected(make_error(
                                    ErrorCode::ParseError, "Invalid \\u hex digit in .stvfx JSON"));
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
                        return std::unexpected(make_error(
                            ErrorCode::ParseError, "Invalid escape sequence in .stvfx JSON"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in .stvfx JSON"));
    }

    Result<StrictJsonVal> parse_number() {
        const size_t start = pos_;
        bool has_dot_or_exp = false;
        const bool negative = (src_[pos_] == '-');
        if (negative) ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in .stvfx JSON"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Leading zeros not permitted in .stvfx JSON number"));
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
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Invalid fractional digits in .stvfx JSON number"));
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
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Invalid exponent in .stvfx JSON number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        const std::string_view tok = src_.substr(start, pos_ - start);
        double dval = 0.0;
        const auto [ptr, ec] = core::from_chars_fp(tok.data(), tok.data() + tok.size(), dval);
        if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(dval)) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Out-of-range or non-finite number in .stvfx JSON: " + std::string(tok)));
        }
        // Reject extreme magnitudes before any downstream float/uint conversion (UBSan-safe!)
        if (std::abs(dval) > static_cast<double>(kMaxSafeFloat) && (negative || has_dot_or_exp)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Numeric value exceeds safe float range in .stvfx JSON: " + std::string(tok)));
        }
        StrictJsonVal v;
        v.kind = StrictJsonVal::Kind::Number;
        v.nval = dval;
        if (!negative && !has_dot_or_exp) {
            uint64_t uv = 0ULL;
            const auto [uptr, uec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
            if (uec != std::errc{} || uptr != tok.data() + tok.size()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, "Integer literal overflow in .stvfx JSON: " + std::string(tok)));
            }
            v.uval = uv;
            v.is_uint = true;
        }
        return v;
    }

    Result<StrictJsonVal> parse_array(uint32_t depth) {
        ++pos_; // '['
        StrictJsonVal v;
        v.kind = StrictJsonVal::Kind::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            if (v.aval.size() >= kMaxVfxArrayElements) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, ".stvfx JSON array exceeds element limit"));
            }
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
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Expected ',' or ']' in .stvfx JSON array"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated array in .stvfx JSON"));
    }

    Result<StrictJsonVal> parse_object(uint32_t depth) {
        ++pos_; // '{'
        StrictJsonVal v;
        v.kind = StrictJsonVal::Kind::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            auto key = parse_string_val();
            if (!key) return std::unexpected(key.error());
            for (const std::string& existing : v.okeys) {
                if (existing == key->sval) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        "Duplicate key in .stvfx JSON object: '" + key->sval + "'"));
                }
            }
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Expected ':' after key in .stvfx JSON object"));
            }
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            v.okeys.push_back(std::move(key->sval));
            v.ovals.push_back(std::move(*val));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Expected ',' or '}' in .stvfx JSON object"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated object in .stvfx JSON"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

Status check_allowed_keys(const StrictJsonVal& obj,
                          std::string_view ctx_name,
                          std::initializer_list<std::string_view> allowed) {
    if (obj.kind != StrictJsonVal::Kind::Object) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError, std::string(ctx_name) + " must be a JSON object"));
    }
    for (const std::string& key : obj.okeys) {
        bool ok = false;
        for (std::string_view a : allowed) {
            if (key == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::string(ctx_name) + " contains unknown key '" + key + "'"));
        }
    }
    return {};
}

Status read_bool(const StrictJsonVal& obj, std::string_view key, bool& out, std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) return {};
    if (v->kind != StrictJsonVal::Kind::Bool) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " must be a boolean"));
    }
    out = v->bval;
    return {};
}

Status read_string(const StrictJsonVal& obj, std::string_view key, std::string& out, std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) return {};
    if (v->kind != StrictJsonVal::Kind::String) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " must be a string"));
    }
    if (has_control_chars(v->sval) || v->sval.size() > kMaxVfxUriBytes) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " contains invalid characters or exceeds length cap"));
    }
    out = v->sval;
    return {};
}

Status read_f32(const StrictJsonVal& obj,
                std::string_view key,
                float& out,
                float lo,
                float hi,
                std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) return {};
    if (v->kind != StrictJsonVal::Kind::Number || !std::isfinite(v->nval)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " must be a finite number"));
    }
    if (v->nval < static_cast<double>(lo) || v->nval > static_cast<double>(hi)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("{}.{} ({:.4g}) out of allowed range [{:.4g}, {:.4g}]",
                        ctx, key, v->nval, lo, hi)));
    }
    out = static_cast<float>(v->nval);
    return {};
}

Status read_u32(const StrictJsonVal& obj,
                std::string_view key,
                uint32_t& out,
                uint32_t lo,
                uint32_t hi,
                std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) return {};
    if (v->kind != StrictJsonVal::Kind::Number || !v->is_uint) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " must be an unsigned integer"));
    }
    if (v->uval < static_cast<uint64_t>(lo) || v->uval > static_cast<uint64_t>(hi)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("{}.{} ({}) out of allowed range [{}, {}]",
                        ctx, key, v->uval, lo, hi)));
    }
    out = static_cast<uint32_t>(v->uval);
    return {};
}

Status read_f3(const StrictJsonVal& obj,
               std::string_view key,
               Float3& out,
               float lo,
               float hi,
               std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) return {};
    if (v->kind != StrictJsonVal::Kind::Array || v->aval.size() != 3u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " must be a 3-element array"));
    }
    float vals[3]{};
    for (size_t i = 0u; i < 3u; ++i) {
        const StrictJsonVal& e = v->aval[i];
        if (e.kind != StrictJsonVal::Kind::Number || !std::isfinite(e.nval) ||
            e.nval < static_cast<double>(lo) || e.nval > static_cast<double>(hi)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{}.{}[{}] out of range [{:.4g}, {:.4g}]", ctx, key, i, lo, hi)));
        }
        vals[i] = static_cast<float>(e.nval);
    }
    out = Float3{vals[0], vals[1], vals[2]};
    return {};
}

Status read_f4(const StrictJsonVal& obj,
               std::string_view key,
               Float4& out,
               float lo,
               float hi,
               std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) return {};
    if (v->kind != StrictJsonVal::Kind::Array || v->aval.size() != 4u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string(ctx) + "." + std::string(key) + " must be a 4-element array"));
    }
    float vals[4]{};
    for (size_t i = 0u; i < 4u; ++i) {
        const StrictJsonVal& e = v->aval[i];
        if (e.kind != StrictJsonVal::Kind::Number || !std::isfinite(e.nval) ||
            e.nval < static_cast<double>(lo) || e.nval > static_cast<double>(hi)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{}.{}[{}] out of range [{:.4g}, {:.4g}]", ctx, key, i, lo, hi)));
        }
        vals[i] = static_cast<float>(e.nval);
    }
    out = Float4{vals[0], vals[1], vals[2], vals[3]};
    return {};
}

Status parse_color_curve_obj(const StrictJsonVal& arr, ColorCurve& out, std::string_view ctx) {
    if (arr.kind != StrictJsonVal::Kind::Array || arr.aval.empty() || arr.aval.size() > kMaxCurveKeys) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("{} must contain 1..{} keyframes", ctx, kMaxCurveKeys)));
    }
    out.count = static_cast<uint32_t>(arr.aval.size());
    for (size_t i = 0u; i < arr.aval.size(); ++i) {
        const StrictJsonVal& k = arr.aval[i];
        if (auto st = check_allowed_keys(k, ctx, {"time", "value"}); !st) return st;
        float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, arr.aval.size() - 1u));
        Float4 val{1.0f, 1.0f, 1.0f, 1.0f};
        if (auto st = read_f32(k, "time", t, 0.0f, 1.0f, ctx); !st) return st;
        if (auto st = read_f4(k, "value", val, 0.0f, 100.0f, ctx); !st) return st;
        out.times[i] = t;
        out.values[i] = val;
    }
    return {};
}

Status parse_size_curve_obj(const StrictJsonVal& arr, SizeCurve& out, std::string_view ctx) {
    if (arr.kind != StrictJsonVal::Kind::Array || arr.aval.empty() || arr.aval.size() > kMaxCurveKeys) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("{} must contain 1..{} keyframes", ctx, kMaxCurveKeys)));
    }
    out.count = static_cast<uint32_t>(arr.aval.size());
    for (size_t i = 0u; i < arr.aval.size(); ++i) {
        const StrictJsonVal& k = arr.aval[i];
        if (auto st = check_allowed_keys(k, ctx, {"time", "value"}); !st) return st;
        float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, arr.aval.size() - 1u));
        float val = 0.2f;
        if (auto st = read_f32(k, "time", t, 0.0f, 1.0f, ctx); !st) return st;
        if (auto st = read_f32(k, "value", val, 0.0f, 100.0f, ctx); !st) return st;
        out.times[i] = t;
        out.values[i] = val;
    }
    return {};
}

// Smooth periodic 3D value-noise potential using deterministic trigonometric hash lattice
// (evaluated in double precision so central finite-difference curl is accurately divergence-free).
inline double potential_wave_d(double x, double y, double z, double t, double p0, double p1, double p2) noexcept {
    const double a = std::sin(x * 1.13 + y * 0.71 + t * 0.83 + p0);
    const double b = std::cos(y * 1.29 - z * 0.89 + t * 0.61 + p1);
    const double c = std::sin(z * 1.07 + x * 0.67 - t * 0.79 + p2);
    return a * b + b * c + 0.5 * a * c;
}

inline void curl_potential_d(double x, double y, double z, double t, double out[3]) noexcept {
    out[0] = potential_wave_d(x, y, z, t, 0.00, 1.37, 2.91);
    out[1] = potential_wave_d(x, y, z, t, 4.13, 0.61, 5.27);
    out[2] = potential_wave_d(x, y, z, t, 2.19, 3.83, 1.09);
}

inline Vec3 perturb_dir(Vec3 base_dir, float max_angle_rad, uint32_t& rng) noexcept {
    if (max_angle_rad <= 1e-5f) return base_dir;
    Vec3 right, up, fwd;
    ParticleSystemCpu::build_basis(base_dir, right, up, fwd);
    const float u1 = pcg_unorm(rng);
    const float u2 = pcg_unorm(rng);
    const float cos_max = std::cos(max_angle_rad);
    const float cos_theta = 1.0f + u1 * (cos_max - 1.0f);
    const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
    const float phi = kTwoPi * u2;
    return safe_normalize(
        fwd * cos_theta + (right * std::cos(phi) + up * std::sin(phi)) * sin_theta,
        fwd);
}

inline Vec3 sample_sphere_dir(uint32_t& rng) noexcept {
    const float u = pcg_unorm(rng);
    const float v = pcg_unorm(rng);
    const float z = 1.0f - 2.0f * u;
    const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = kTwoPi * v;
    return Vec3(r * std::cos(phi), z, r * std::sin(phi));
}

inline Float4 eval_stage_color(const VfxEmitterStage& st, float u) noexcept {
    Float4 c = st.color_over_life.evaluate(u);
    float fade = 1.0f;
    if (st.alpha_fade_in > 1e-5f && u < st.alpha_fade_in) {
        fade *= std::clamp(u / st.alpha_fade_in, 0.0f, 1.0f);
    }
    if (st.alpha_fade_out > 1e-5f && u > (1.0f - st.alpha_fade_out)) {
        fade *= std::clamp((1.0f - u) / st.alpha_fade_out, 0.0f, 1.0f);
    }
    c.w = std::clamp(c.w * fade, 0.0f, 1.0f);
    return c;
}

inline Quat quat_from_axis_angle_safe(Vec3 axis, float angle_rad) noexcept {
    const float ls = length_sq(axis);
    if (!std::isfinite(ls) || ls <= 1e-12f || !std::isfinite(angle_rad) || std::abs(angle_rad) <= 1e-7f) {
        return Quat::identity();
    }
    return Quat::from_axis_angle(axis * (1.0f / std::sqrt(ls)), angle_rad);
}

inline Quat normalize_quat_safe(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return Quat::identity();
    }
    const float ls = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!std::isfinite(ls) || ls <= 1e-24f) return Quat::identity();
    const float inv = 1.0f / std::sqrt(ls);
    return Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

} // namespace

// ============================================================================
// Enum Conversions
// ============================================================================

std::string_view vfx_render_mode_to_string(VfxRenderMode mode) noexcept {
    switch (mode) {
        case VfxRenderMode::SoftBillboard: return "soft_billboard";
        case VfxRenderMode::Ribbon:        return "ribbon";
        case VfxRenderMode::Mesh:          return "mesh";
    }
    return "soft_billboard";
}

Result<VfxRenderMode> parse_vfx_render_mode(std::string_view sv) {
    if (sv == "soft_billboard" || sv == "billboard") return VfxRenderMode::SoftBillboard;
    if (sv == "ribbon" || sv == "trail") return VfxRenderMode::Ribbon;
    if (sv == "mesh") return VfxRenderMode::Mesh;
    return std::unexpected(make_error(
        ErrorCode::ValidationError, "Unknown VFX render_mode '" + std::string(sv) + "'"));
}

std::string_view vfx_shape_to_string(VfxEmitterShape shape) noexcept {
    switch (shape) {
        case VfxEmitterShape::Point:  return "point";
        case VfxEmitterShape::Sphere: return "sphere";
        case VfxEmitterShape::Cone:   return "cone";
        case VfxEmitterShape::Box:    return "box";
        case VfxEmitterShape::Ring:   return "ring";
    }
    return "point";
}

Result<VfxEmitterShape> parse_vfx_shape(std::string_view sv) {
    if (sv == "point")  return VfxEmitterShape::Point;
    if (sv == "sphere") return VfxEmitterShape::Sphere;
    if (sv == "cone")   return VfxEmitterShape::Cone;
    if (sv == "box")    return VfxEmitterShape::Box;
    if (sv == "ring")   return VfxEmitterShape::Ring;
    return std::unexpected(make_error(
        ErrorCode::ValidationError, "Unknown VFX emitter shape '" + std::string(sv) + "'"));
}

std::string_view vfx_sub_trigger_to_string(VfxSubEmitterTrigger trigger) noexcept {
    switch (trigger) {
        case VfxSubEmitterTrigger::OnCollision: return "on_collision";
        case VfxSubEmitterTrigger::OnDeath:     return "on_death";
        case VfxSubEmitterTrigger::OnBirth:     return "on_birth";
    }
    return "on_collision";
}

Result<VfxSubEmitterTrigger> parse_vfx_sub_trigger(std::string_view sv) {
    if (sv == "on_collision") return VfxSubEmitterTrigger::OnCollision;
    if (sv == "on_death")     return VfxSubEmitterTrigger::OnDeath;
    if (sv == "on_birth")     return VfxSubEmitterTrigger::OnBirth;
    return std::unexpected(make_error(
        ErrorCode::ValidationError, "Unknown VFX sub-emitter trigger '" + std::string(sv) + "'"));
}

// ============================================================================
// Validation (Strict Ranges, Caps, Iterative Cycle Detection & Chain Depth)
// ============================================================================

Status validate_vfx_asset(const VfxAsset& asset) {
    if (asset.schema_version != kVfxSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Unsupported .stvfx schema_version {} (expected {})",
                        asset.schema_version, kVfxSchemaVersion)));
    }
    if (asset.name.empty() || asset.name.size() > 128u || has_control_chars(asset.name)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError, ".stvfx asset name must be 1..128 printable chars"));
    }
    if (asset.max_total_particles == 0u || asset.max_total_particles > kMaxVfxTotalParticles) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("max_total_particles ({}) must be in [1, {}]",
                        asset.max_total_particles, kMaxVfxTotalParticles)));
    }
    if (asset.max_sub_emitter_depth > kMaxVfxSubDepth) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("max_sub_emitter_depth ({}) exceeds cap {}",
                        asset.max_sub_emitter_depth, kMaxVfxSubDepth)));
    }
    if (asset.stages.empty() || asset.stages.size() > kMaxVfxStages) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format(".stvfx stages count ({}) must be in [1, {}]",
                        asset.stages.size(), kMaxVfxStages)));
    }

    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(asset.stages.size());

    for (size_t i = 0u; i < asset.stages.size(); ++i) {
        const VfxEmitterStage& s = asset.stages[i];
        const std::string ctx = std::format("stage[{}]('{}')", i, s.name);

        if (s.name.empty() || s.name.size() > 64u || has_control_chars(s.name)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, ctx + " name must be 1..64 printable chars"));
        }
        if (!name_to_idx.emplace(s.name, i).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Duplicate stage name '" + s.name + "' in .stvfx asset"));
        }
        if (s.max_particles == 0u || s.max_particles > kMaxVfxParticlesPerStage) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{} max_particles ({}) must be in [1, {}]",
                            ctx, s.max_particles, kMaxVfxParticlesPerStage)));
        }
        if (!std::isfinite(s.spawn_rate) || s.spawn_rate < 0.0f || s.spawn_rate > 1.0e5f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid spawn_rate"));
        }
        if (s.bursts.size() > kMaxVfxBurstsPerStage) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{} exceeds max bursts ({})", ctx, kMaxVfxBurstsPerStage)));
        }
        for (size_t bi = 0u; bi < s.bursts.size(); ++bi) {
            const VfxBurstEvent& b = s.bursts[bi];
            if (!std::isfinite(b.time_sec) || b.time_sec < 0.0f || b.time_sec > 3600.0f ||
                b.count == 0u || b.count > kMaxVfxParticlesPerStage) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, std::format("{} invalid burst[{}]", ctx, bi)));
            }
        }
        if (!std::isfinite(s.lifetime_min) || !std::isfinite(s.lifetime_max) ||
            s.lifetime_min < 0.01f || s.lifetime_max > 3600.0f || s.lifetime_min > s.lifetime_max) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid lifetime range"));
        }
        if (!std::isfinite(s.speed_min) || !std::isfinite(s.speed_max) ||
            s.speed_min < 0.0f || s.speed_max > 1.0e4f || s.speed_min > s.speed_max) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid speed range"));
        }
        if (!std::isfinite(s.spread_deg) || s.spread_deg < 0.0f || s.spread_deg > 180.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid spread_deg"));
        }
        if (!std::isfinite(s.cone_angle_deg) || s.cone_angle_deg < 0.0f || s.cone_angle_deg > 89.5f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid cone_angle_deg"));
        }
        if (!std::isfinite(s.shape_radius) || s.shape_radius < 0.0f || s.shape_radius > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid shape_radius"));
        }
        if (!is_finite_f3(s.box_extents) || s.box_extents.x < 0.0f || s.box_extents.y < 0.0f ||
            s.box_extents.z < 0.0f || s.box_extents.x > 1000.0f || s.box_extents.y > 1000.0f ||
            s.box_extents.z > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid box_extents"));
        }
        if (!is_finite_f3(s.emit_direction)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " non-finite emit_direction"));
        }
        if (!std::isfinite(s.angular_vel_min) || !std::isfinite(s.angular_vel_max) ||
            s.angular_vel_min > s.angular_vel_max ||
            std::abs(s.angular_vel_min) > 1000.0f || std::abs(s.angular_vel_max) > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid angular_vel range"));
        }
        if (!std::isfinite(s.soft_fade_dist) || s.soft_fade_dist < 0.0f || s.soft_fade_dist > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid soft_fade_dist"));
        }
        if (!std::isfinite(s.alpha_fade_in) || !std::isfinite(s.alpha_fade_out) ||
            s.alpha_fade_in < 0.0f || s.alpha_fade_in > 1.0f ||
            s.alpha_fade_out < 0.0f || s.alpha_fade_out > 1.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid alpha fade range"));
        }

        // Validate ColorCurve & SizeCurve monotonicity & finiteness
        if (s.color_over_life.count == 0u || s.color_over_life.count > kMaxCurveKeys) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid color_over_life count"));
        }
        for (uint32_t k = 0u; k < s.color_over_life.count; ++k) {
            const float t = s.color_over_life.times[k];
            if (!std::isfinite(t) || t < 0.0f || t > 1.0f ||
                (k > 0u && t < s.color_over_life.times[k - 1u]) ||
                !is_finite_f4(s.color_over_life.values[k])) {
                return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid color_over_life key"));
            }
        }
        if (s.size_over_life.count == 0u || s.size_over_life.count > kMaxCurveKeys) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid size_over_life count"));
        }
        for (uint32_t k = 0u; k < s.size_over_life.count; ++k) {
            const float t = s.size_over_life.times[k];
            const float v = s.size_over_life.values[k];
            if (!std::isfinite(t) || t < 0.0f || t > 1.0f ||
                (k > 0u && t < s.size_over_life.times[k - 1u]) ||
                !std::isfinite(v) || v < 0.0f || v > 100.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid size_over_life key"));
            }
        }

        // Force field
        const VfxForceField& ff = s.force_field;
        if (!std::isfinite(ff.gravity_scale) || std::abs(ff.gravity_scale) > 100.0f ||
            !std::isfinite(ff.drag) || ff.drag < 0.0f || ff.drag > 100.0f ||
            !is_finite_f3(ff.wind) ||
            !std::isfinite(ff.curl_strength) || ff.curl_strength < 0.0f || ff.curl_strength > 100.0f ||
            !std::isfinite(ff.curl_frequency) || ff.curl_frequency < 0.01f || ff.curl_frequency > 50.0f ||
            !std::isfinite(ff.curl_speed) || ff.curl_speed < 0.0f || ff.curl_speed > 50.0f ||
            ff.curl_octaves == 0u || ff.curl_octaves > 3u ||
            !std::isfinite(ff.vortex_strength) || std::abs(ff.vortex_strength) > 100.0f ||
            !is_finite_f3(ff.vortex_axis) || !is_finite_f3(ff.vortex_center) ||
            !std::isfinite(ff.attractor_strength) || std::abs(ff.attractor_strength) > 100.0f ||
            !is_finite_f3(ff.attractor_pos) ||
            !std::isfinite(ff.attractor_radius) || ff.attractor_radius < 0.01f || ff.attractor_radius > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid force_field parameters"));
        }

        // Collision
        const VfxCollisionConfig& col = s.collision;
        if (!std::isfinite(col.ground_plane_y) || std::abs(col.ground_plane_y) > 1.0e5f ||
            !std::isfinite(col.bounce_restitution) || col.bounce_restitution < 0.0f || col.bounce_restitution > 1.0f ||
            !std::isfinite(col.friction) || col.friction < 0.0f || col.friction > 1.0f ||
            !std::isfinite(col.particle_radius) || col.particle_radius < 0.001f || col.particle_radius > 10.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid collision parameters"));
        }

        // Ribbon
        const VfxRibbonConfig& rib = s.ribbon;
        if (rib.max_points < 2u || rib.max_points > kMaxRibbonPoints ||
            !std::isfinite(rib.lifetime_sec) || rib.lifetime_sec < 0.02f || rib.lifetime_sec > 3600.0f ||
            !std::isfinite(rib.min_vertex_distance) || rib.min_vertex_distance < 0.001f || rib.min_vertex_distance > 1000.0f ||
            !std::isfinite(rib.width_start) || rib.width_start < 0.0f || rib.width_start > 100.0f ||
            !std::isfinite(rib.width_end) || rib.width_end < 0.0f || rib.width_end > 100.0f ||
            !std::isfinite(rib.uv_scroll_speed) || std::abs(rib.uv_scroll_speed) > 100.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid ribbon parameters"));
        }

        // Mesh
        const VfxMeshConfig& mesh = s.mesh;
        if (mesh.mesh_uri.size() > kMaxVfxUriBytes || has_control_chars(mesh.mesh_uri) ||
            !is_finite_f3(mesh.spin_min) || !is_finite_f3(mesh.spin_max) ||
            mesh.spin_min.x > mesh.spin_max.x || mesh.spin_min.y > mesh.spin_max.y || mesh.spin_min.z > mesh.spin_max.z ||
            !std::isfinite(mesh.scale_min) || !std::isfinite(mesh.scale_max) ||
            mesh.scale_min < 0.001f || mesh.scale_max > 100.0f || mesh.scale_min > mesh.scale_max ||
            !is_finite_f4(mesh.tint)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid mesh parameters"));
        }
        if (s.texture_uri.size() > kMaxVfxUriBytes || has_control_chars(s.texture_uri)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ctx + " invalid texture_uri"));
        }
        if (s.sub_emitters.size() > kMaxVfxSubEmittersPerStage) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{} exceeds max sub_emitters ({})", ctx, kMaxVfxSubEmittersPerStage)));
        }
    }

    // Build adjacency list & verify targets exist + valid sub-emitter params
    const size_t n = asset.stages.size();
    std::vector<std::vector<size_t>> adj(n);
    for (size_t i = 0u; i < n; ++i) {
        const VfxEmitterStage& s = asset.stages[i];
        for (size_t si = 0u; si < s.sub_emitters.size(); ++si) {
            const VfxSubEmitterLink& sub = s.sub_emitters[si];
            if (sub.target_stage.empty()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("stage '{}' sub_emitter[{}] has empty target_stage", s.name, si)));
            }
            auto it = name_to_idx.find(sub.target_stage);
            if (it == name_to_idx.end()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("stage '{}' sub_emitter[{}] references unknown target_stage '{}'",
                                s.name, si, sub.target_stage)));
            }
            if (sub.emit_count == 0u || sub.emit_count > 64u ||
                !std::isfinite(sub.inherit_velocity) || sub.inherit_velocity < 0.0f || sub.inherit_velocity > 2.0f ||
                !std::isfinite(sub.speed_scale) || sub.speed_scale < 0.0f || sub.speed_scale > 10.0f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("stage '{}' sub_emitter[{}] has out-of-range parameters", s.name, si)));
            }
            if (it->second == i) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Cyclic sub-emitter self-loop detected on stage '{}'", s.name)));
            }
            adj[i].push_back(it->second);
        }
    }

    // Iterative 3-color DFS cycle detection + longest chain depth computation (zero recursion!)
    std::vector<uint8_t> color(n, 0u); // 0=WHITE, 1=GRAY, 2=BLACK
    std::vector<uint32_t> longest_from(n, 0u);
    struct StackFrame {
        size_t node = 0u;
        size_t next_edge = 0u;
    };
    std::vector<StackFrame> stack;
    stack.reserve(n);

    for (size_t root = 0u; root < n; ++root) {
        if (color[root] != 0u) continue;
        color[root] = 1u;
        stack.push_back(StackFrame{root, 0u});
        size_t iter_guard = 0u;
        const size_t max_iters = n * (kMaxVfxSubEmittersPerStage + 2u) + 16u;
        while (!stack.empty() && iter_guard < max_iters) {
            ++iter_guard;
            StackFrame& top = stack.back();
            if (top.next_edge < adj[top.node].size()) {
                const size_t nxt = adj[top.node][top.next_edge++];
                if (color[nxt] == 1u) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("Cyclic sub-emitter chain detected: '{}' -> '{}'",
                                    asset.stages[top.node].name, asset.stages[nxt].name)));
                }
                if (color[nxt] == 0u) {
                    color[nxt] = 1u;
                    stack.push_back(StackFrame{nxt, 0u});
                }
            } else {
                uint32_t best = 0u;
                for (size_t nxt : adj[top.node]) {
                    best = std::max(best, longest_from[nxt] + 1u);
                }
                longest_from[top.node] = best;
                color[top.node] = 2u;
                stack.pop_back();
            }
        }
        if (iter_guard >= max_iters) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Sub-emitter graph validation exceeded iteration cap"));
        }
    }

    for (size_t i = 0u; i < n; ++i) {
        if (longest_from[i] > asset.max_sub_emitter_depth) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Sub-emitter chain depth from '{}' ({}) exceeds max_sub_emitter_depth ({})",
                            asset.stages[i].name, longest_from[i], asset.max_sub_emitter_depth)));
        }
    }

    return {};
}

// ============================================================================
// Strict .stvfx JSON Codec
// ============================================================================

Result<VfxAsset> parse_stvfx_json(std::string_view json_text) {
    VfxStrictJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) return std::unexpected(root_res.error());
    const StrictJsonVal& root = *root_res;

    if (auto st = check_allowed_keys(root, "stvfx", {
            "schema_version", "name", "seed", "looping",
            "max_total_particles", "max_sub_emitter_depth", "stages"
        }); !st) {
        return std::unexpected(st.error());
    }

    VfxAsset asset{};
    if (auto st = read_u32(root, "schema_version", asset.schema_version, 1u, 999u, "stvfx"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_string(root, "name", asset.name, "stvfx"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_u32(root, "seed", asset.seed, 0u, std::numeric_limits<uint32_t>::max(), "stvfx"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_bool(root, "looping", asset.looping, "stvfx"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_u32(root, "max_total_particles", asset.max_total_particles, 1u, kMaxVfxTotalParticles, "stvfx"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_u32(root, "max_sub_emitter_depth", asset.max_sub_emitter_depth, 0u, kMaxVfxSubDepth, "stvfx"); !st) {
        return std::unexpected(st.error());
    }

    const StrictJsonVal* stages_v = root.find("stages");
    if (!stages_v || stages_v->kind != StrictJsonVal::Kind::Array) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError, ".stvfx requires a 'stages' JSON array"));
    }
    if (stages_v->aval.empty() || stages_v->aval.size() > kMaxVfxStages) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format(".stvfx 'stages' count ({}) must be in [1, {}]",
                        stages_v->aval.size(), kMaxVfxStages)));
    }

    asset.stages.reserve(stages_v->aval.size());
    for (size_t i = 0u; i < stages_v->aval.size(); ++i) {
        const StrictJsonVal& sj = stages_v->aval[i];
        const std::string sctx = std::format("stages[{}]", i);
        if (auto st = check_allowed_keys(sj, sctx, {
                "name", "enabled", "seed_offset", "render_mode", "shape", "space", "blend_mode",
                "max_particles", "spawn_rate", "bursts",
                "lifetime_min", "lifetime_max", "speed_min", "speed_max",
                "spread_deg", "cone_angle_deg", "shape_radius", "box_extents", "emit_direction",
                "angular_vel_min", "angular_vel_max", "soft_fade_dist",
                "color_over_life", "size_over_life", "alpha_fade_in", "alpha_fade_out",
                "force_field", "collision", "sub_emitters", "ribbon", "mesh", "texture_uri"
            }); !st) {
            return std::unexpected(st.error());
        }

        VfxEmitterStage s{};
        if (auto st = read_string(sj, "name", s.name, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_bool(sj, "enabled", s.enabled, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_u32(sj, "seed_offset", s.seed_offset, 0u, std::numeric_limits<uint32_t>::max(), sctx); !st) {
            return std::unexpected(st.error());
        }
        if (const StrictJsonVal* rm = sj.find("render_mode")) {
            if (rm->kind != StrictJsonVal::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".render_mode must be a string"));
            }
            auto parsed = parse_vfx_render_mode(rm->sval);
            if (!parsed) return std::unexpected(parsed.error());
            s.render_mode = *parsed;
        }
        if (const StrictJsonVal* sh = sj.find("shape")) {
            if (sh->kind != StrictJsonVal::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".shape must be a string"));
            }
            auto parsed = parse_vfx_shape(sh->sval);
            if (!parsed) return std::unexpected(parsed.error());
            s.shape = *parsed;
        }
        if (const StrictJsonVal* sp = sj.find("space")) {
            if (sp->kind != StrictJsonVal::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".space must be a string"));
            }
            if (sp->sval == "world") s.space = ParticleSpace::World;
            else if (sp->sval == "local") s.space = ParticleSpace::Local;
            else return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".space must be 'world' or 'local'"));
        }
        if (const StrictJsonVal* bm = sj.find("blend_mode")) {
            if (bm->kind != StrictJsonVal::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".blend_mode must be a string"));
            }
            if (bm->sval == "additive") s.blend_mode = ParticleBlendMode::Additive;
            else if (bm->sval == "alpha_blend") s.blend_mode = ParticleBlendMode::AlphaBlend;
            else return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".blend_mode must be 'additive' or 'alpha_blend'"));
        }
        if (auto st = read_u32(sj, "max_particles", s.max_particles, 1u, kMaxVfxParticlesPerStage, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "spawn_rate", s.spawn_rate, 0.0f, 1.0e5f, sctx); !st) return std::unexpected(st.error());
        if (const StrictJsonVal* bursts = sj.find("bursts")) {
            if (bursts->kind != StrictJsonVal::Kind::Array || bursts->aval.size() > kMaxVfxBurstsPerStage) {
                return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".bursts invalid or exceeds limit"));
            }
            for (size_t bi = 0u; bi < bursts->aval.size(); ++bi) {
                const StrictJsonVal& bj = bursts->aval[bi];
                const std::string bctx = std::format("{}.bursts[{}]", sctx, bi);
                if (auto st = check_allowed_keys(bj, bctx, {"time_sec", "count"}); !st) return std::unexpected(st.error());
                VfxBurstEvent b{};
                if (auto st = read_f32(bj, "time_sec", b.time_sec, 0.0f, 3600.0f, bctx); !st) return std::unexpected(st.error());
                if (auto st = read_u32(bj, "count", b.count, 1u, kMaxVfxParticlesPerStage, bctx); !st) return std::unexpected(st.error());
                s.bursts.push_back(b);
            }
        }
        if (auto st = read_f32(sj, "lifetime_min", s.lifetime_min, 0.01f, 3600.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "lifetime_max", s.lifetime_max, 0.01f, 3600.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "speed_min", s.speed_min, 0.0f, 1.0e4f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "speed_max", s.speed_max, 0.0f, 1.0e4f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "spread_deg", s.spread_deg, 0.0f, 180.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "cone_angle_deg", s.cone_angle_deg, 0.0f, 89.5f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "shape_radius", s.shape_radius, 0.0f, 1000.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f3(sj, "box_extents", s.box_extents, 0.0f, 1000.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f3(sj, "emit_direction", s.emit_direction, -1000.0f, 1000.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "angular_vel_min", s.angular_vel_min, -1000.0f, 1000.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "angular_vel_max", s.angular_vel_max, -1000.0f, 1000.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "soft_fade_dist", s.soft_fade_dist, 0.0f, 1000.0f, sctx); !st) return std::unexpected(st.error());
        if (const StrictJsonVal* cc = sj.find("color_over_life")) {
            if (auto st = parse_color_curve_obj(*cc, s.color_over_life, sctx + ".color_over_life"); !st) {
                return std::unexpected(st.error());
            }
        }
        if (const StrictJsonVal* sc = sj.find("size_over_life")) {
            if (auto st = parse_size_curve_obj(*sc, s.size_over_life, sctx + ".size_over_life"); !st) {
                return std::unexpected(st.error());
            }
        }
        if (auto st = read_f32(sj, "alpha_fade_in", s.alpha_fade_in, 0.0f, 1.0f, sctx); !st) return std::unexpected(st.error());
        if (auto st = read_f32(sj, "alpha_fade_out", s.alpha_fade_out, 0.0f, 1.0f, sctx); !st) return std::unexpected(st.error());
        if (const StrictJsonVal* ffj = sj.find("force_field")) {
            const std::string fctx = sctx + ".force_field";
            if (auto st = check_allowed_keys(*ffj, fctx, {
                    "gravity_scale", "drag", "wind",
                    "curl_strength", "curl_frequency", "curl_speed", "curl_octaves",
                    "vortex_strength", "vortex_axis", "vortex_center",
                    "attractor_strength", "attractor_pos", "attractor_radius"
                }); !st) return std::unexpected(st.error());
            VfxForceField& ff = s.force_field;
            if (auto st = read_f32(*ffj, "gravity_scale", ff.gravity_scale, -100.0f, 100.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "drag", ff.drag, 0.0f, 100.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f3(*ffj, "wind", ff.wind, -1000.0f, 1000.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "curl_strength", ff.curl_strength, 0.0f, 100.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "curl_frequency", ff.curl_frequency, 0.01f, 50.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "curl_speed", ff.curl_speed, 0.0f, 50.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_u32(*ffj, "curl_octaves", ff.curl_octaves, 1u, 3u, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "vortex_strength", ff.vortex_strength, -100.0f, 100.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f3(*ffj, "vortex_axis", ff.vortex_axis, -100.0f, 100.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f3(*ffj, "vortex_center", ff.vortex_center, -1000.0f, 1000.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "attractor_strength", ff.attractor_strength, -100.0f, 100.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f3(*ffj, "attractor_pos", ff.attractor_pos, -1000.0f, 1000.0f, fctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ffj, "attractor_radius", ff.attractor_radius, 0.01f, 1000.0f, fctx); !st) return std::unexpected(st.error());
        }
        if (const StrictJsonVal* colj = sj.find("collision")) {
            const std::string cctx = sctx + ".collision";
            if (auto st = check_allowed_keys(*colj, cctx, {
                    "enabled", "collide_ground_plane", "ground_plane_y", "collide_physics_world",
                    "bounce_restitution", "friction", "kill_on_collision", "particle_radius"
                }); !st) return std::unexpected(st.error());
            VfxCollisionConfig& col = s.collision;
            if (auto st = read_bool(*colj, "enabled", col.enabled, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_bool(*colj, "collide_ground_plane", col.collide_ground_plane, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*colj, "ground_plane_y", col.ground_plane_y, -1.0e5f, 1.0e5f, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_bool(*colj, "collide_physics_world", col.collide_physics_world, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*colj, "bounce_restitution", col.bounce_restitution, 0.0f, 1.0f, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*colj, "friction", col.friction, 0.0f, 1.0f, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_bool(*colj, "kill_on_collision", col.kill_on_collision, cctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*colj, "particle_radius", col.particle_radius, 0.001f, 10.0f, cctx); !st) return std::unexpected(st.error());
        }
        if (const StrictJsonVal* subs = sj.find("sub_emitters")) {
            if (subs->kind != StrictJsonVal::Kind::Array || subs->aval.size() > kMaxVfxSubEmittersPerStage) {
                return std::unexpected(make_error(ErrorCode::ValidationError, sctx + ".sub_emitters invalid or exceeds limit"));
            }
            for (size_t si = 0u; si < subs->aval.size(); ++si) {
                const StrictJsonVal& sub_j = subs->aval[si];
                const std::string subctx = std::format("{}.sub_emitters[{}]", sctx, si);
                if (auto st = check_allowed_keys(sub_j, subctx, {
                        "trigger", "target_stage", "emit_count", "inherit_velocity", "speed_scale"
                    }); !st) return std::unexpected(st.error());
                VfxSubEmitterLink sub{};
                if (const StrictJsonVal* tr = sub_j.find("trigger")) {
                    if (tr->kind != StrictJsonVal::Kind::String) {
                        return std::unexpected(make_error(ErrorCode::ValidationError, subctx + ".trigger must be a string"));
                    }
                    auto parsed = parse_vfx_sub_trigger(tr->sval);
                    if (!parsed) return std::unexpected(parsed.error());
                    sub.trigger = *parsed;
                }
                if (auto st = read_string(sub_j, "target_stage", sub.target_stage, subctx); !st) return std::unexpected(st.error());
                if (auto st = read_u32(sub_j, "emit_count", sub.emit_count, 1u, 64u, subctx); !st) return std::unexpected(st.error());
                if (auto st = read_f32(sub_j, "inherit_velocity", sub.inherit_velocity, 0.0f, 2.0f, subctx); !st) return std::unexpected(st.error());
                if (auto st = read_f32(sub_j, "speed_scale", sub.speed_scale, 0.0f, 10.0f, subctx); !st) return std::unexpected(st.error());
                s.sub_emitters.push_back(std::move(sub));
            }
        }
        if (const StrictJsonVal* ribj = sj.find("ribbon")) {
            const std::string rctx = sctx + ".ribbon";
            if (auto st = check_allowed_keys(*ribj, rctx, {
                    "max_points", "lifetime_sec", "min_vertex_distance",
                    "width_start", "width_end", "uv_scroll_speed"
                }); !st) return std::unexpected(st.error());
            VfxRibbonConfig& rib = s.ribbon;
            if (auto st = read_u32(*ribj, "max_points", rib.max_points, 2u, kMaxRibbonPoints, rctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ribj, "lifetime_sec", rib.lifetime_sec, 0.02f, 3600.0f, rctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ribj, "min_vertex_distance", rib.min_vertex_distance, 0.001f, 1000.0f, rctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ribj, "width_start", rib.width_start, 0.0f, 100.0f, rctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ribj, "width_end", rib.width_end, 0.0f, 100.0f, rctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*ribj, "uv_scroll_speed", rib.uv_scroll_speed, -100.0f, 100.0f, rctx); !st) return std::unexpected(st.error());
        }
        if (const StrictJsonVal* mj = sj.find("mesh")) {
            const std::string mctx = sctx + ".mesh";
            if (auto st = check_allowed_keys(*mj, mctx, {
                    "mesh_uri", "spin_min", "spin_max", "scale_min", "scale_max", "tint"
                }); !st) return std::unexpected(st.error());
            VfxMeshConfig& m = s.mesh;
            if (auto st = read_string(*mj, "mesh_uri", m.mesh_uri, mctx); !st) return std::unexpected(st.error());
            if (auto st = read_f3(*mj, "spin_min", m.spin_min, -1000.0f, 1000.0f, mctx); !st) return std::unexpected(st.error());
            if (auto st = read_f3(*mj, "spin_max", m.spin_max, -1000.0f, 1000.0f, mctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*mj, "scale_min", m.scale_min, 0.001f, 100.0f, mctx); !st) return std::unexpected(st.error());
            if (auto st = read_f32(*mj, "scale_max", m.scale_max, 0.001f, 100.0f, mctx); !st) return std::unexpected(st.error());
            if (auto st = read_f4(*mj, "tint", m.tint, 0.0f, 100.0f, mctx); !st) return std::unexpected(st.error());
        }
        if (auto st = read_string(sj, "texture_uri", s.texture_uri, sctx); !st) return std::unexpected(st.error());

        asset.stages.push_back(std::move(s));
    }

    if (auto st = validate_vfx_asset(asset); !st) {
        return std::unexpected(st.error());
    }
    return asset;
}

std::string serialize_stvfx_json(const VfxAsset& asset, bool pretty) {
    const std::string nl = pretty ? "\n" : "";
    const std::string i1 = pretty ? "  " : "";
    const std::string i2 = pretty ? "    " : "";
    const std::string i3 = pretty ? "      " : "";
    const std::string sp = pretty ? " " : "";

    std::ostringstream out;
    out << "{" << nl;
    out << i1 << "\"schema_version\":" << sp << asset.schema_version << "," << nl;
    out << i1 << "\"name\":" << sp << "\"" << json_escape(asset.name) << "\"," << nl;
    out << i1 << "\"seed\":" << sp << asset.seed << "," << nl;
    out << i1 << "\"looping\":" << sp << (asset.looping ? "true" : "false") << "," << nl;
    out << i1 << "\"max_total_particles\":" << sp << asset.max_total_particles << "," << nl;
    out << i1 << "\"max_sub_emitter_depth\":" << sp << asset.max_sub_emitter_depth << "," << nl;
    out << i1 << "\"stages\":" << sp << "[" << nl;

    for (size_t idx = 0u; idx < asset.stages.size(); ++idx) {
        const VfxEmitterStage& s = asset.stages[idx];
        out << i2 << "{" << nl;
        out << i3 << "\"name\":" << sp << "\"" << json_escape(s.name) << "\"," << nl;
        out << i3 << "\"enabled\":" << sp << (s.enabled ? "true" : "false") << "," << nl;
        out << i3 << "\"seed_offset\":" << sp << s.seed_offset << "," << nl;
        out << i3 << "\"render_mode\":" << sp << "\"" << vfx_render_mode_to_string(s.render_mode) << "\"," << nl;
        out << i3 << "\"shape\":" << sp << "\"" << vfx_shape_to_string(s.shape) << "\"," << nl;
        out << i3 << "\"space\":" << sp << "\"" << (s.space == ParticleSpace::Local ? "local" : "world") << "\"," << nl;
        out << i3 << "\"blend_mode\":" << sp << "\"" << (s.blend_mode == ParticleBlendMode::AlphaBlend ? "alpha_blend" : "additive") << "\"," << nl;
        out << i3 << "\"max_particles\":" << sp << s.max_particles << "," << nl;
        out << i3 << "\"spawn_rate\":" << sp << format_f32(s.spawn_rate) << "," << nl;
        out << i3 << "\"bursts\":" << sp << "[";
        for (size_t bi = 0u; bi < s.bursts.size(); ++bi) {
            if (bi > 0u) out << "," << sp;
            out << "{\"time_sec\":" << sp << format_f32(s.bursts[bi].time_sec)
                << ",\"count\":" << sp << s.bursts[bi].count << "}";
        }
        out << "]," << nl;
        out << i3 << "\"lifetime_min\":" << sp << format_f32(s.lifetime_min) << "," << nl;
        out << i3 << "\"lifetime_max\":" << sp << format_f32(s.lifetime_max) << "," << nl;
        out << i3 << "\"speed_min\":" << sp << format_f32(s.speed_min) << "," << nl;
        out << i3 << "\"speed_max\":" << sp << format_f32(s.speed_max) << "," << nl;
        out << i3 << "\"spread_deg\":" << sp << format_f32(s.spread_deg) << "," << nl;
        out << i3 << "\"cone_angle_deg\":" << sp << format_f32(s.cone_angle_deg) << "," << nl;
        out << i3 << "\"shape_radius\":" << sp << format_f32(s.shape_radius) << "," << nl;
        out << i3 << "\"box_extents\":" << sp << format_f3(s.box_extents) << "," << nl;
        out << i3 << "\"emit_direction\":" << sp << format_f3(s.emit_direction) << "," << nl;
        out << i3 << "\"angular_vel_min\":" << sp << format_f32(s.angular_vel_min) << "," << nl;
        out << i3 << "\"angular_vel_max\":" << sp << format_f32(s.angular_vel_max) << "," << nl;
        out << i3 << "\"soft_fade_dist\":" << sp << format_f32(s.soft_fade_dist) << "," << nl;

        out << i3 << "\"color_over_life\":" << sp << "[";
        const uint32_t ck = std::clamp(s.color_over_life.count, 1u, kMaxCurveKeys);
        for (uint32_t k = 0u; k < ck; ++k) {
            if (k > 0u) out << "," << sp;
            out << "{\"time\":" << sp << format_f32(s.color_over_life.times[k])
                << ",\"value\":" << sp << format_f4(s.color_over_life.values[k]) << "}";
        }
        out << "]," << nl;

        out << i3 << "\"size_over_life\":" << sp << "[";
        const uint32_t sk = std::clamp(s.size_over_life.count, 1u, kMaxCurveKeys);
        for (uint32_t k = 0u; k < sk; ++k) {
            if (k > 0u) out << "," << sp;
            out << "{\"time\":" << sp << format_f32(s.size_over_life.times[k])
                << ",\"value\":" << sp << format_f32(s.size_over_life.values[k]) << "}";
        }
        out << "]," << nl;

        out << i3 << "\"alpha_fade_in\":" << sp << format_f32(s.alpha_fade_in) << "," << nl;
        out << i3 << "\"alpha_fade_out\":" << sp << format_f32(s.alpha_fade_out) << "," << nl;

        const VfxForceField& ff = s.force_field;
        out << i3 << "\"force_field\":" << sp << "{"
            << "\"gravity_scale\":" << sp << format_f32(ff.gravity_scale)
            << ",\"drag\":" << sp << format_f32(ff.drag)
            << ",\"wind\":" << sp << format_f3(ff.wind)
            << ",\"curl_strength\":" << sp << format_f32(ff.curl_strength)
            << ",\"curl_frequency\":" << sp << format_f32(ff.curl_frequency)
            << ",\"curl_speed\":" << sp << format_f32(ff.curl_speed)
            << ",\"curl_octaves\":" << sp << ff.curl_octaves
            << ",\"vortex_strength\":" << sp << format_f32(ff.vortex_strength)
            << ",\"vortex_axis\":" << sp << format_f3(ff.vortex_axis)
            << ",\"vortex_center\":" << sp << format_f3(ff.vortex_center)
            << ",\"attractor_strength\":" << sp << format_f32(ff.attractor_strength)
            << ",\"attractor_pos\":" << sp << format_f3(ff.attractor_pos)
            << ",\"attractor_radius\":" << sp << format_f32(ff.attractor_radius)
            << "}," << nl;

        const VfxCollisionConfig& col = s.collision;
        out << i3 << "\"collision\":" << sp << "{"
            << "\"enabled\":" << sp << (col.enabled ? "true" : "false")
            << ",\"collide_ground_plane\":" << sp << (col.collide_ground_plane ? "true" : "false")
            << ",\"ground_plane_y\":" << sp << format_f32(col.ground_plane_y)
            << ",\"collide_physics_world\":" << sp << (col.collide_physics_world ? "true" : "false")
            << ",\"bounce_restitution\":" << sp << format_f32(col.bounce_restitution)
            << ",\"friction\":" << sp << format_f32(col.friction)
            << ",\"kill_on_collision\":" << sp << (col.kill_on_collision ? "true" : "false")
            << ",\"particle_radius\":" << sp << format_f32(col.particle_radius)
            << "}," << nl;

        out << i3 << "\"sub_emitters\":" << sp << "[";
        for (size_t si = 0u; si < s.sub_emitters.size(); ++si) {
            if (si > 0u) out << "," << sp;
            const VfxSubEmitterLink& sub = s.sub_emitters[si];
            out << "{\"trigger\":" << sp << "\"" << vfx_sub_trigger_to_string(sub.trigger) << "\""
                << ",\"target_stage\":" << sp << "\"" << json_escape(sub.target_stage) << "\""
                << ",\"emit_count\":" << sp << sub.emit_count
                << ",\"inherit_velocity\":" << sp << format_f32(sub.inherit_velocity)
                << ",\"speed_scale\":" << sp << format_f32(sub.speed_scale) << "}";
        }
        out << "]," << nl;

        const VfxRibbonConfig& rib = s.ribbon;
        out << i3 << "\"ribbon\":" << sp << "{"
            << "\"max_points\":" << sp << rib.max_points
            << ",\"lifetime_sec\":" << sp << format_f32(rib.lifetime_sec)
            << ",\"min_vertex_distance\":" << sp << format_f32(rib.min_vertex_distance)
            << ",\"width_start\":" << sp << format_f32(rib.width_start)
            << ",\"width_end\":" << sp << format_f32(rib.width_end)
            << ",\"uv_scroll_speed\":" << sp << format_f32(rib.uv_scroll_speed)
            << "}," << nl;

        const VfxMeshConfig& m = s.mesh;
        out << i3 << "\"mesh\":" << sp << "{"
            << "\"mesh_uri\":" << sp << "\"" << json_escape(m.mesh_uri) << "\""
            << ",\"spin_min\":" << sp << format_f3(m.spin_min)
            << ",\"spin_max\":" << sp << format_f3(m.spin_max)
            << ",\"scale_min\":" << sp << format_f32(m.scale_min)
            << ",\"scale_max\":" << sp << format_f32(m.scale_max)
            << ",\"tint\":" << sp << format_f4(m.tint)
            << "}," << nl;

        out << i3 << "\"texture_uri\":" << sp << "\"" << json_escape(s.texture_uri) << "\"" << nl;
        out << i2 << "}" << (idx + 1u < asset.stages.size() ? "," : "") << nl;
    }

    out << i1 << "]" << nl << "}" << nl;
    return out.str();
}

Result<VfxAsset> load_stvfx_file(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Unable to open .stvfx file: " + path.string()));
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff sz = ifs.tellg();
    if (sz < 0 || static_cast<size_t>(sz) > kMaxVfxJsonBytes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, ".stvfx file exceeds maximum size or is unreadable: " + path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(text.data(), sz)) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "I/O error reading .stvfx file: " + path.string()));
    }
    return parse_stvfx_json(text);
}

Status save_stvfx_atomic(const fs::path& path, const VfxAsset& asset) {
    if (auto st = validate_vfx_asset(asset); !st) {
        return st;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed creating .stvfx parent directory: " + ec.message()));
        }
    }
    const std::string json = serialize_stvfx_json(asset, true);
    const fs::path tmp_path = path.string() + ".tmp." + std::to_string(core::os_pid());
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed opening temp file for atomic .stvfx write: " + tmp_path.string()));
        }
        ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            fs::remove(tmp_path, ec);
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed writing temp .stvfx file: " + tmp_path.string()));
        }
    }
    fs::rename(tmp_path, path, ec);
    if (ec) {
        std::error_code rec;
        fs::remove(tmp_path, rec);
        return std::unexpected(make_error(
            ErrorCode::IoError, "Atomic rename failed for .stvfx file: " + ec.message()));
    }
    return {};
}

std::vector<std::string> collect_vfx_asset_dependencies(const VfxAsset& asset) {
    std::unordered_set<std::string> uniq;
    for (const VfxEmitterStage& s : asset.stages) {
        if (!s.texture_uri.empty() && !s.texture_uri.starts_with("proc://") && !s.texture_uri.starts_with("tex://")) {
            uniq.insert(s.texture_uri);
        }
        if (!s.mesh.mesh_uri.empty() && !s.mesh.mesh_uri.starts_with("proc://")) {
            uniq.insert(s.mesh.mesh_uri);
        }
    }
    std::vector<std::string> out(uniq.begin(), uniq.end());
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// Divergence-Free 3D Curl Noise (Symmetric Central Finite Differences)
// ============================================================================

Vec3 evaluate_curl_noise_3d(Vec3 pos, float time_sec, float frequency, uint32_t octaves) noexcept {
    if (!is_finite_vec3(pos) || !std::isfinite(time_sec) || !std::isfinite(frequency) || frequency <= 0.0f) {
        return Vec3::zero();
    }
    const uint32_t oct = std::clamp(octaves, 1u, 3u);
    constexpr double kEps = 1.0e-4;
    constexpr double kInv2Eps = 1.0 / (2.0 * kEps);

    double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
    double amp = 1.0;
    double freq = static_cast<double>(frequency);
    double norm = 0.0;
    const double t = static_cast<double>(time_sec);

    for (uint32_t o = 0u; o < oct; ++o) {
        const double px = static_cast<double>(pos.x) * freq;
        const double py = static_cast<double>(pos.y) * freq;
        const double pz = static_cast<double>(pos.z) * freq;
        double dxp[3]{}, dxm[3]{}, dyp[3]{}, dym[3]{}, dzp[3]{}, dzm[3]{};
        curl_potential_d(px + kEps, py, pz, t, dxp);
        curl_potential_d(px - kEps, py, pz, t, dxm);
        curl_potential_d(px, py + kEps, pz, t, dyp);
        curl_potential_d(px, py - kEps, pz, t, dym);
        curl_potential_d(px, py, pz + kEps, t, dzp);
        curl_potential_d(px, py, pz - kEps, t, dzm);

        const double dpsi_z_dy = (dyp[2] - dym[2]) * kInv2Eps;
        const double dpsi_y_dz = (dzp[1] - dzm[1]) * kInv2Eps;
        const double dpsi_x_dz = (dzp[0] - dzm[0]) * kInv2Eps;
        const double dpsi_z_dx = (dxp[2] - dxm[2]) * kInv2Eps;
        const double dpsi_y_dx = (dxp[1] - dxm[1]) * kInv2Eps;
        const double dpsi_x_dy = (dyp[0] - dym[0]) * kInv2Eps;

        // Exact discrete curl scaled by frequency so divergence wrt world pos stays ~0 across octaves!
        sum_x += (dpsi_z_dy - dpsi_y_dz) * freq * amp;
        sum_y += (dpsi_x_dz - dpsi_z_dx) * freq * amp;
        sum_z += (dpsi_y_dx - dpsi_x_dy) * freq * amp;
        norm += amp * freq;
        amp *= 0.5;
        freq *= 2.0;
    }

    if (norm > 0.0) {
        sum_x /= norm;
        sum_y /= norm;
        sum_z /= norm;
    }
    const Vec3 out(static_cast<float>(sum_x), static_cast<float>(sum_y), static_cast<float>(sum_z));
    return is_finite_vec3(out) ? out : Vec3::zero();
}

// ============================================================================
// VfxGraphInstance
// ============================================================================

Status VfxGraphInstance::init(VfxAsset asset) {
    if (auto st = validate_vfx_asset(asset); !st) {
        return st;
    }
    clear();
    asset_ = std::move(asset);
    stages_.reserve(asset_.stages.size());
    for (const VfxEmitterStage& s : asset_.stages) {
        VfxStageRuntime rt{};
        rt.stage = s;
        rt.particles.resize(s.max_particles);
        rt.particle_depths.resize(s.max_particles, 0u);
        if (s.render_mode == VfxRenderMode::Mesh) {
            rt.mesh_states.resize(s.max_particles);
        }
        stages_.push_back(std::move(rt));
    }
    initialized_ = true;
    return {};
}

void VfxGraphInstance::clear() noexcept {
    for (VfxStageRuntime& rt : stages_) {
        ParticleVec<GpuParticle>{}.swap(rt.particles);
        ParticleVec<uint32_t>{}.swap(rt.particle_depths);
        ParticleVec<VfxMeshParticleState>{}.swap(rt.mesh_states);
        ParticleVec<VfxPendingBurst>{}.swap(rt.pending_bursts);
        rt.ribbon.clear();
    }
    ParticleVec<VfxStageRuntime>{}.swap(stages_);
    asset_ = VfxAsset{};
    elapsed_sec_ = 0.0f;
    reload_generation_ = 0u;
    failed_reload_count_ = 0u;
    last_reload_error_.clear();
    initialized_ = false;
}

void VfxGraphInstance::set_origin(Vec3 world_pos, Quat world_rot) noexcept {
    if (is_finite_vec3(world_pos)) {
        origin_pos_ = world_pos;
    }
    origin_rot_ = normalize_quat_safe(world_rot);
}

void VfxGraphInstance::rebase_origin(Vec3 local_shift) noexcept {
    if (!is_finite_vec3(local_shift)) return;
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) return;
    origin_pos_ += local_shift;
    for (VfxStageRuntime& rt : stages_) {
        if (rt.stage.space == ParticleSpace::World) {
            for (GpuParticle& p : rt.particles) {
                if (p.is_alive()) {
                    p.pos_age.x += local_shift.x;
                    p.pos_age.y += local_shift.y;
                    p.pos_age.z += local_shift.z;
                }
            }
        }
        for (VfxPendingBurst& b : rt.pending_bursts) {
            if (b.has_override_pos) {
                b.override_pos += local_shift;
            }
        }
        rt.ribbon.rebase_origin(local_shift);
    }
}

uint32_t VfxGraphInstance::current_total_alive() const noexcept {
    uint32_t total = 0u;
    for (const VfxStageRuntime& rt : stages_) {
        total += rt.alive_count;
    }
    return total;
}

float VfxGraphInstance::effective_soft_fade_dist(const VfxStageRuntime& rt) const noexcept {
    return rt.live_override.soft_fade_dist.value_or(rt.stage.soft_fade_dist);
}

float VfxGraphInstance::effective_curl_strength(const VfxStageRuntime& rt) const noexcept {
    return rt.live_override.curl_strength.value_or(rt.stage.force_field.curl_strength);
}

float VfxGraphInstance::effective_spawn_rate(const VfxStageRuntime& rt) const noexcept {
    const float scale = rt.live_override.spawn_rate_scale.value_or(1.0f);
    return std::max(0.0f, rt.stage.spawn_rate * scale);
}

bool VfxGraphInstance::effective_sub_emitters_enabled(const VfxStageRuntime& rt) const noexcept {
    return rt.live_override.sub_emitters_enabled.value_or(true);
}

void VfxGraphInstance::queue_sub_emitters(
    size_t src_stage_idx,
    VfxSubEmitterTrigger trigger,
    uint32_t parent_depth,
    Vec3 world_pos,
    Vec3 parent_vel,
    std::vector<std::pair<size_t, VfxPendingBurst>>& out_sub_bursts) {
    VfxStageRuntime& src = stages_[src_stage_idx];
    if (!effective_sub_emitters_enabled(src)) return;
    if (parent_depth >= asset_.max_sub_emitter_depth) return;
    if (!is_finite_vec3(world_pos)) return;

    for (const VfxSubEmitterLink& sub : src.stage.sub_emitters) {
        if (sub.trigger != trigger) continue;
        for (size_t ti = 0u; ti < stages_.size(); ++ti) {
            if (stages_[ti].stage.name == sub.target_stage) {
                VfxPendingBurst pb{};
                pb.count = sub.emit_count;
                pb.depth = parent_depth + 1u;
                pb.has_override_pos = true;
                pb.override_pos = world_pos;
                if (sub.inherit_velocity > 0.0f && is_finite_vec3(parent_vel)) {
                    pb.has_inherited_vel = true;
                    pb.inherited_vel = parent_vel * sub.inherit_velocity;
                }
                pb.speed_scale = sub.speed_scale;
                out_sub_bursts.emplace_back(ti, pb);
                src.sub_emit_count += sub.emit_count;
                break;
            }
        }
    }
}

void VfxGraphInstance::spawn_particle_in_stage(
    size_t stage_idx,
    uint32_t slot,
    uint32_t depth,
    std::optional<Vec3> override_world_pos,
    std::optional<Vec3> inherited_vel,
    float speed_scale,
    std::vector<std::pair<size_t, VfxPendingBurst>>& out_sub_bursts) {
    VfxStageRuntime& rt = stages_[stage_idx];
    const VfxEmitterStage& s = rt.stage;
    const uint32_t ordinal = static_cast<uint32_t>(rt.total_spawned);
    uint32_t rng = pcg_hash((asset_.seed ^ s.seed_offset) ^
                            (ordinal * 0x9E3779B9u) ^
                            (slot * 1664525u + 1013904223u));

    const Vec3 base_dir = safe_normalize(Vec3(s.emit_direction), Vec3(0.0f, 1.0f, 0.0f));
    Vec3 local_pos = Vec3::zero();
    Vec3 local_dir = base_dir;

    switch (s.shape) {
        case VfxEmitterShape::Point:
            local_pos = Vec3::zero();
            local_dir = perturb_dir(base_dir, radians(s.spread_deg), rng);
            break;
        case VfxEmitterShape::Sphere: {
            const Vec3 sd = sample_sphere_dir(rng);
            local_pos = sd * (s.shape_radius * std::cbrt(pcg_unorm(rng)));
            local_dir = sd;
            break;
        }
        case VfxEmitterShape::Cone: {
            Vec3 right, up, fwd;
            ParticleSystemCpu::build_basis(base_dir, right, up, fwd);
            const float r = s.shape_radius * std::sqrt(pcg_unorm(rng));
            const float th = kTwoPi * pcg_unorm(rng);
            local_pos = right * (r * std::cos(th)) + up * (r * std::sin(th));
            local_dir = perturb_dir(fwd, radians(s.cone_angle_deg), rng);
            break;
        }
        case VfxEmitterShape::Box: {
            const float bx = (pcg_unorm(rng) * 2.0f - 1.0f) * s.box_extents.x;
            const float by = (pcg_unorm(rng) * 2.0f - 1.0f) * s.box_extents.y;
            const float bz = (pcg_unorm(rng) * 2.0f - 1.0f) * s.box_extents.z;
            local_pos = Vec3(bx, by, bz);
            local_dir = perturb_dir(base_dir, radians(s.spread_deg), rng);
            break;
        }
        case VfxEmitterShape::Ring: {
            Vec3 right, up, fwd;
            ParticleSystemCpu::build_basis(base_dir, right, up, fwd);
            const float th = kTwoPi * pcg_unorm(rng);
            local_pos = (right * std::cos(th) + up * std::sin(th)) * s.shape_radius;
            local_dir = perturb_dir(fwd, radians(s.spread_deg), rng);
            break;
        }
    }

    const float spd = pcg_range(rng, s.speed_min, s.speed_max) * speed_scale;
    const float life = pcg_range(rng, s.lifetime_min, s.lifetime_max);
    const float ang_vel = pcg_range(rng, s.angular_vel_min, s.angular_vel_max);
    const float init_rot = pcg_range(rng, 0.0f, kTwoPi);

    Vec3 spawn_pos = local_pos;
    Vec3 spawn_vel = local_dir * spd;
    if (s.space == ParticleSpace::World) {
        const Vec3 base_origin = override_world_pos.value_or(origin_pos_);
        spawn_pos = base_origin + origin_rot_.rotate(local_pos);
        spawn_vel = origin_rot_.rotate(spawn_vel);
    }
    if (inherited_vel.has_value() && is_finite_vec3(*inherited_vel)) {
        spawn_vel += *inherited_vel;
    }

    GpuParticle& p = rt.particles[slot];
    p.pos_age = Float4{spawn_pos.x, spawn_pos.y, spawn_pos.z, 0.0f};
    p.vel_lifetime = Float4{spawn_vel.x, spawn_vel.y, spawn_vel.z, life};
    p.color = eval_stage_color(s, 0.0f);
    const float init_size = (s.render_mode == VfxRenderMode::Mesh)
        ? pcg_range(rng, s.mesh.scale_min, s.mesh.scale_max)
        : s.size_over_life.evaluate(0.0f);
    p.size_rot_ang_flags = Float4{init_size, init_rot, ang_vel, depth > 0u ? 1.0f : 0.0f};
    rt.particle_depths[slot] = depth;

    if (s.render_mode == VfxRenderMode::Mesh && slot < rt.mesh_states.size()) {
        VfxMeshParticleState& ms = rt.mesh_states[slot];
        ms.rotation = quat_from_axis_angle_safe(sample_sphere_dir(rng), init_rot);
        const float sx = pcg_range(rng, s.mesh.spin_min.x, s.mesh.spin_max.x);
        const float sy = pcg_range(rng, s.mesh.spin_min.y, s.mesh.spin_max.y);
        const float sz = pcg_range(rng, s.mesh.spin_min.z, s.mesh.spin_max.z);
        ms.angular_vel = Vec3(sx, sy, sz);
        ms.scale = init_size;
    }

    ++rt.total_spawned;

    const Vec3 world_spawn = (s.space == ParticleSpace::Local)
        ? (origin_pos_ + origin_rot_.rotate(spawn_pos))
        : spawn_pos;
    queue_sub_emitters(stage_idx, VfxSubEmitterTrigger::OnBirth, depth, world_spawn, spawn_vel, out_sub_bursts);
}

void VfxGraphInstance::step(float dt, Vec3 world_gravity, const VfxCollisionQuery* collision_query) {
    if (!initialized_ || !std::isfinite(dt) || dt <= 0.0f) return;
    // Clamp extreme dt values so elapsed_sec_/spawn_accum never overflow to inf/NaN.
    dt = std::min(dt, 1.0f);

    const Vec3 safe_grav = ParticleSystemCpu::sanitize_gravity(world_gravity);
    elapsed_sec_ += dt;

    uint32_t total_alive = current_total_alive();
    std::vector<std::pair<size_t, VfxPendingBurst>> sub_bursts;

    // 1. Update each stage's ribbon, burst schedules, particle integration, curl/vector forces & collisions
    for (size_t si = 0u; si < stages_.size(); ++si) {
        VfxStageRuntime& rt = stages_[si];
        const VfxEmitterStage& s = rt.stage;
        const uint32_t cap = static_cast<uint32_t>(rt.particles.size());
        if (cap == 0u) continue;

        rt.elapsed_sec += dt;
        if (s.render_mode == VfxRenderMode::Ribbon) {
            rt.uv_scroll_offset += s.ribbon.uv_scroll_speed * dt;
            if (std::abs(rt.uv_scroll_offset) > 1000.0f) {
                rt.uv_scroll_offset = std::fmod(rt.uv_scroll_offset, 1.0f);
            }
            RibbonTrailConfig rcfg{};
            rcfg.enabled = s.enabled;
            rcfg.max_points = s.ribbon.max_points;
            rcfg.lifetime_sec = s.ribbon.lifetime_sec;
            rcfg.min_vertex_distance = s.ribbon.min_vertex_distance;
            rcfg.width_start = s.ribbon.width_start;
            rcfg.width_end = s.ribbon.width_end;
            rcfg.color_start = s.color_over_life.evaluate(0.0f);
            rcfg.color_end = s.color_over_life.evaluate(1.0f);
            rcfg.blend_mode = s.blend_mode;
            rcfg.soft_fade_dist = effective_soft_fade_dist(rt);
            // A live spawn rate of zero switches the stage off: the trail fades and gets no new points.
            if (s.enabled && rt.live_override.spawn_rate_scale.value_or(1.0f) > 0.0f) {
                rt.ribbon.step(origin_pos_, dt, rcfg);
            } else {
                rt.ribbon.update_age_only(dt);
            }
        }

        // Advance existing particles
        const VfxForceField& ff = s.force_field;
        const float curl_str = effective_curl_strength(rt);
        const Vec3 stage_grav = safe_grav * ff.gravity_scale;
        const Vec3 wind_acc(ff.wind.x, ff.wind.y, ff.wind.z);
        const Vec3 vortex_axis = safe_normalize(Vec3(ff.vortex_axis), Vec3(0.0f, 1.0f, 0.0f));
        const Vec3 vortex_origin = (s.space == ParticleSpace::World)
            ? (origin_pos_ + Vec3(ff.vortex_center))
            : Vec3(ff.vortex_center);
        const Vec3 attr_origin = (s.space == ParticleSpace::World)
            ? (origin_pos_ + Vec3(ff.attractor_pos))
            : Vec3(ff.attractor_pos);
        const float damp = static_cast<float>(std::max(0.0, 1.0 - static_cast<double>(ff.drag) * static_cast<double>(dt)));
        const VfxCollisionConfig& col = s.collision;

        uint32_t alive_now = 0u;
        for (uint32_t slot = 0u; slot < cap; ++slot) {
            GpuParticle& p = rt.particles[slot];
            if (!p.is_alive()) continue;

            const double new_age_d = static_cast<double>(p.pos_age.w) + static_cast<double>(dt);
            if (!std::isfinite(new_age_d) || new_age_d >= static_cast<double>(p.vel_lifetime.w)) {
                const Vec3 death_pos(p.pos_age.x, p.pos_age.y, p.pos_age.z);
                const Vec3 death_vel(p.vel_lifetime.x, p.vel_lifetime.y, p.vel_lifetime.z);
                const uint32_t pdepth = rt.particle_depths[slot];
                p.vel_lifetime.w = 0.0f;
                p.color.w = 0.0f;
                p.size_rot_ang_flags.x = 0.0f;
                const Vec3 world_death = (s.space == ParticleSpace::Local)
                    ? (origin_pos_ + origin_rot_.rotate(death_pos))
                    : death_pos;
                queue_sub_emitters(si, VfxSubEmitterTrigger::OnDeath, pdepth, world_death, death_vel, sub_bursts);
                continue;
            }

            const float new_age = static_cast<float>(new_age_d);
            Vec3 pos(p.pos_age.x, p.pos_age.y, p.pos_age.z);
            Vec3 vel(p.vel_lifetime.x, p.vel_lifetime.y, p.vel_lifetime.z);

            Vec3 acc = stage_grav + wind_acc;
            if (curl_str > 1e-5f) {
                const Vec3 curl_v = evaluate_curl_noise_3d(
                    pos, elapsed_sec_ * ff.curl_speed, ff.curl_frequency, ff.curl_octaves);
                acc += curl_v * curl_str;
            }
            if (std::abs(ff.vortex_strength) > 1e-5f) {
                const Vec3 rel = pos - vortex_origin;
                const Vec3 tang = cross(vortex_axis, rel);
                if (length_sq(tang) > 1e-8f) {
                    acc += normalize(tang) * ff.vortex_strength;
                }
            }
            if (std::abs(ff.attractor_strength) > 1e-5f) {
                const Vec3 to_attr = attr_origin - pos;
                const float d2 = length_sq(to_attr);
                if (d2 > 1e-6f && d2 <= ff.attractor_radius * ff.attractor_radius) {
                    const float d = std::sqrt(d2);
                    const float falloff = 1.0f - (d / ff.attractor_radius);
                    acc += (to_attr * (1.0f / d)) * (ff.attractor_strength * falloff);
                }
            }

            vel = (vel + acc * dt) * damp;
            Vec3 next_pos = pos + vel * dt;

            if (!is_finite_vec3(vel) || !is_finite_vec3(next_pos)) {
                p.vel_lifetime.w = 0.0f;
                p.color.w = 0.0f;
                p.size_rot_ang_flags.x = 0.0f;
                continue;
            }

            // Collision detection: PhysicsWorld sweep + ground plane (always performed in world space)
            bool collided = false;
            VfxCollisionHit hit{};
            const bool is_local_space = (s.space == ParticleSpace::Local);
            const Vec3 world_vel = is_local_space ? origin_rot_.rotate(vel) : vel;
            if (col.enabled) {
                const Vec3 w_start = is_local_space
                    ? (origin_pos_ + origin_rot_.rotate(pos)) : pos;
                const Vec3 w_end = is_local_space
                    ? (origin_pos_ + origin_rot_.rotate(next_pos)) : next_pos;

                if (col.collide_physics_world && collision_query && collision_query->sweep) {
                    VfxCollisionHit phit{};
                    if (collision_query->sweep(collision_query->user_data, w_start, w_end, col.particle_radius, phit)) {
                        collided = true;
                        hit = phit;
                    }
                }
                if (col.collide_ground_plane) {
                    const float gy = col.ground_plane_y + col.particle_radius;
                    if (w_end.y <= gy && world_vel.y < 0.0f) {
                        const float denom = w_start.y - w_end.y;
                        const float frac = (denom > 1e-6f) ? std::clamp((w_start.y - gy) / denom, 0.0f, 1.0f) : 0.0f;
                        if (!collided || frac < hit.fraction) {
                            collided = true;
                            hit.fraction = frac;
                            hit.point = Vec3(
                                w_start.x + (w_end.x - w_start.x) * frac,
                                col.ground_plane_y,
                                w_start.z + (w_end.z - w_start.z) * frac);
                            hit.normal = Vec3(0.0f, 1.0f, 0.0f);
                        }
                    }
                }
            }

            if (collided) {
                ++rt.collision_count;
                const Vec3 safe_n = safe_normalize(hit.normal, Vec3(0.0f, 1.0f, 0.0f));
                const uint32_t pdepth = rt.particle_depths[slot];
                queue_sub_emitters(si, VfxSubEmitterTrigger::OnCollision, pdepth, hit.point, world_vel, sub_bursts);
                if (col.kill_on_collision) {
                    p.vel_lifetime.w = 0.0f;
                    p.color.w = 0.0f;
                    p.size_rot_ang_flags.x = 0.0f;
                    continue;
                }
                Vec3 post_world_vel = world_vel;
                const float vn = dot(post_world_vel, safe_n);
                if (vn < 0.0f) {
                    const Vec3 v_norm = safe_n * vn;
                    const Vec3 v_tang = post_world_vel - v_norm;
                    post_world_vel = v_tang * (1.0f - col.friction) - v_norm * col.bounce_restitution;
                }
                const Vec3 corrected_world = hit.point + safe_n * col.particle_radius;
                if (is_local_space) {
                    const Quat inv_r = Quat(-origin_rot_.x, -origin_rot_.y, -origin_rot_.z, origin_rot_.w);
                    next_pos = inv_r.rotate(corrected_world - origin_pos_);
                    vel = inv_r.rotate(post_world_vel);
                } else {
                    next_pos = corrected_world;
                    vel = post_world_vel;
                }
            }

            const float t = std::clamp(new_age / p.vel_lifetime.w, 0.0f, 1.0f);
            p.pos_age = Float4{next_pos.x, next_pos.y, next_pos.z, new_age};
            p.vel_lifetime.x = vel.x;
            p.vel_lifetime.y = vel.y;
            p.vel_lifetime.z = vel.z;
            p.color = eval_stage_color(s, t);
            if (s.render_mode == VfxRenderMode::Mesh && slot < rt.mesh_states.size()) {
                VfxMeshParticleState& ms = rt.mesh_states[slot];
                const float spin_len = length(ms.angular_vel);
                if (spin_len > 1e-5f) {
                    const Quat dq = quat_from_axis_angle_safe(ms.angular_vel * (1.0f / spin_len), spin_len * dt);
                    ms.rotation = normalize_quat_safe(dq * ms.rotation);
                }
                const float life_scale = std::max(0.05f, s.size_over_life.evaluate(t) /
                                                         std::max(0.01f, s.size_over_life.evaluate(0.0f)));
                p.size_rot_ang_flags.x = std::clamp(ms.scale * life_scale, 0.005f, 100.0f);
            } else {
                p.size_rot_ang_flags.x = s.size_over_life.evaluate(t);
            }
            const float next_rot = p.size_rot_ang_flags.y + p.size_rot_ang_flags.z * dt;
            p.size_rot_ang_flags.y = std::isfinite(next_rot) ? next_rot : 0.0f;
            ++alive_now;
        }

        // Subtract killed/expired before spawning new
        const uint32_t prev_alive = rt.alive_count;
        if (alive_now <= prev_alive) {
            total_alive -= (prev_alive - alive_now);
        } else {
            total_alive += (alive_now - prev_alive);
        }
        rt.alive_count = alive_now;

        // Spawn continuous + timed bursts + queued bursts (capped by stage & total particle caps)
        uint32_t scheduled_spawns = 0u;
        if (s.enabled) {
            const float rate = effective_spawn_rate(rt);
            if (rate > 0.0f) {
                const double acc_d = static_cast<double>(rt.spawn_accum) +
                                     static_cast<double>(rate) * static_cast<double>(dt);
                const double whole_d = std::floor(acc_d);
                const uint32_t whole = static_cast<uint32_t>(std::min(whole_d, static_cast<double>(cap)));
                rt.spawn_accum = static_cast<float>(std::clamp(acc_d - whole_d, 0.0, 1.0));
                scheduled_spawns = std::min(cap, scheduled_spawns + whole);
            }
            for (size_t bi = 0u; bi < s.bursts.size() && bi < 32u; ++bi) {
                const uint32_t bit = 1u << static_cast<uint32_t>(bi);
                if ((rt.fired_burst_mask & bit) == 0u && rt.elapsed_sec >= s.bursts[bi].time_sec) {
                    rt.fired_burst_mask |= bit;
                    scheduled_spawns = std::min(cap, ParticleSystemCpu::sat_add_u32(scheduled_spawns, s.bursts[bi].count));
                }
            }
            if (asset_.looping && !s.bursts.empty()) {
                float max_bt = 0.0f;
                for (const VfxBurstEvent& b : s.bursts) max_bt = std::max(max_bt, b.time_sec);
                const float cycle_len = std::max(1.0f, max_bt + 1.0f);
                if (rt.elapsed_sec >= cycle_len) {
                    rt.elapsed_sec = std::fmod(rt.elapsed_sec, cycle_len);
                    rt.fired_burst_mask = 0u;
                }
            }
        }

        auto try_spawn = [&](uint32_t depth,
                             std::optional<Vec3> ov_pos,
                             std::optional<Vec3> inh_vel,
                             float spd_scale) {
            const uint32_t slot = rt.ring_cursor % cap;
            const bool slot_was_alive = rt.particles[slot].is_alive();
            if (!slot_was_alive && total_alive >= asset_.max_total_particles) {
                return;
            }
            spawn_particle_in_stage(si, slot, depth, ov_pos, inh_vel, spd_scale, sub_bursts);
            rt.ring_cursor = (slot + 1u) % cap;
            if (!slot_was_alive) {
                ++rt.alive_count;
                ++total_alive;
            }
        };

        for (uint32_t k = 0u; k < scheduled_spawns; ++k) {
            try_spawn(0u, std::nullopt, std::nullopt, 1.0f);
        }

        ParticleVec<VfxPendingBurst> queued;
        queued.swap(rt.pending_bursts);
        if (s.enabled) {
            for (const VfxPendingBurst& qb : queued) {
                const uint32_t n = std::min(qb.count, cap);
                for (uint32_t k = 0u; k < n; ++k) {
                    try_spawn(
                        qb.depth,
                        qb.has_override_pos ? std::optional<Vec3>(qb.override_pos) : std::nullopt,
                        qb.has_inherited_vel ? std::optional<Vec3>(qb.inherited_vel) : std::nullopt,
                        qb.speed_scale);
                }
            }
        }
        ++rt.tick_index;
    }

    // 2. Deliver triggered sub-emitter bursts iteratively (bounded by max_sub_emitter_depth & caps)
    size_t wave_idx = 0u;
    const size_t max_sub_events = static_cast<size_t>(asset_.max_total_particles) * 2u + 256u;
    while (wave_idx < sub_bursts.size() && wave_idx < max_sub_events) {
        const auto [ti, pb] = sub_bursts[wave_idx++];
        if (ti >= stages_.size()) continue;
        VfxStageRuntime& target = stages_[ti];
        if (!target.stage.enabled) continue;
        if (pb.depth > asset_.max_sub_emitter_depth) continue;
        const uint32_t cap = static_cast<uint32_t>(target.particles.size());
        if (cap == 0u) continue;
        const uint32_t count = std::min(pb.count, cap);
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t slot = target.ring_cursor % cap;
            const bool slot_was_alive = target.particles[slot].is_alive();
            if (!slot_was_alive && total_alive >= asset_.max_total_particles) {
                break;
            }
            spawn_particle_in_stage(
                ti, slot, pb.depth,
                pb.has_override_pos ? std::optional<Vec3>(pb.override_pos) : std::nullopt,
                pb.has_inherited_vel ? std::optional<Vec3>(pb.inherited_vel) : std::nullopt,
                pb.speed_scale, sub_bursts);
            target.ring_cursor = (slot + 1u) % cap;
            if (!slot_was_alive) {
                ++target.alive_count;
                ++total_alive;
            }
        }
    }
}

bool VfxGraphInstance::trigger_burst(std::string_view stage_name,
                                     uint32_t count,
                                     std::optional<Vec3> override_world_pos) {
    if (!initialized_ || count == 0u) return false;
    for (VfxStageRuntime& rt : stages_) {
        if (rt.stage.name == stage_name) {
            VfxPendingBurst pb{};
            pb.count = std::min(count, kMaxVfxParticlesPerStage);
            pb.depth = 0u;
            if (override_world_pos.has_value() && is_finite_vec3(*override_world_pos)) {
                pb.has_override_pos = true;
                pb.override_pos = *override_world_pos;
            }
            rt.pending_bursts.push_back(pb);
            return true;
        }
    }
    return false;
}

Status VfxGraphInstance::set_stage_override(std::string_view stage_name, const VfxStageOverride& ov) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "VfxGraphInstance is not initialized"));
    }
    if (ov.spawn_rate_scale.has_value() &&
        (!std::isfinite(*ov.spawn_rate_scale) || *ov.spawn_rate_scale < 0.0f || *ov.spawn_rate_scale > 20.0f)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "spawn_rate_scale must be in [0, 20]"));
    }
    if (ov.curl_strength.has_value() &&
        (!std::isfinite(*ov.curl_strength) || *ov.curl_strength < 0.0f || *ov.curl_strength > 100.0f)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "curl_strength must be in [0, 100]"));
    }
    if (ov.soft_fade_dist.has_value() &&
        (!std::isfinite(*ov.soft_fade_dist) || *ov.soft_fade_dist < 0.0f || *ov.soft_fade_dist > 1000.0f)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "soft_fade_dist must be in [0, 1000]"));
    }
    for (VfxStageRuntime& rt : stages_) {
        if (rt.stage.name == stage_name) {
            if (ov.spawn_rate_scale.has_value()) rt.live_override.spawn_rate_scale = ov.spawn_rate_scale;
            if (ov.curl_strength.has_value()) rt.live_override.curl_strength = ov.curl_strength;
            if (ov.soft_fade_dist.has_value()) rt.live_override.soft_fade_dist = ov.soft_fade_dist;
            if (ov.sub_emitters_enabled.has_value()) rt.live_override.sub_emitters_enabled = ov.sub_emitters_enabled;
            return {};
        }
    }
    return std::unexpected(make_error(
        ErrorCode::NotFound, "VFX stage not found for override: '" + std::string(stage_name) + "'"));
}

void VfxGraphInstance::clear_stage_override(std::string_view stage_name) noexcept {
    for (VfxStageRuntime& rt : stages_) {
        if (rt.stage.name == stage_name) {
            rt.live_override = VfxStageOverride{};
            return;
        }
    }
}

Status VfxGraphInstance::reload_asset(VfxAsset next_asset, std::string* out_error) {
    if (auto st = validate_vfx_asset(next_asset); !st) {
        ++failed_reload_count_;
        last_reload_error_ = st.error().message;
        if (out_error) *out_error = last_reload_error_;
        return st;
    }

    // Build replacement stage list preserving live particles for matching stages & compatible caps
    ParticleVec<VfxStageRuntime> next_stages;
    next_stages.reserve(next_asset.stages.size());
    for (const VfxEmitterStage& ns : next_asset.stages) {
        VfxStageRuntime* prev = nullptr;
        for (VfxStageRuntime& old_rt : stages_) {
            if (old_rt.stage.name == ns.name) {
                prev = &old_rt;
                break;
            }
        }
        if (prev && prev->particles.size() == ns.max_particles &&
            prev->stage.render_mode == ns.render_mode) {
            VfxStageRuntime kept = std::move(*prev);
            kept.stage = ns;
            if (ns.render_mode == VfxRenderMode::Mesh && kept.mesh_states.size() != ns.max_particles) {
                kept.mesh_states.resize(ns.max_particles);
            }
            next_stages.push_back(std::move(kept));
        } else {
            VfxStageRuntime fresh{};
            fresh.stage = ns;
            fresh.particles.resize(ns.max_particles);
            fresh.particle_depths.resize(ns.max_particles, 0u);
            if (ns.render_mode == VfxRenderMode::Mesh) {
                fresh.mesh_states.resize(ns.max_particles);
            }
            next_stages.push_back(std::move(fresh));
        }
    }

    // Atomic commit
    asset_ = std::move(next_asset);
    stages_ = std::move(next_stages);
    ++reload_generation_;
    last_reload_error_.clear();
    initialized_ = true;
    return {};
}

Status VfxGraphInstance::reload_from_json(std::string_view json_text, std::string* out_error) {
    auto parsed = parse_stvfx_json(json_text);
    if (!parsed) {
        ++failed_reload_count_;
        last_reload_error_ = parsed.error().message;
        if (out_error) *out_error = last_reload_error_;
        return std::unexpected(parsed.error());
    }
    return reload_asset(std::move(*parsed), out_error);
}

Status VfxGraphInstance::reload_from_file(const fs::path& path, std::string* out_error) {
    auto parsed = load_stvfx_file(path);
    if (!parsed) {
        ++failed_reload_count_;
        last_reload_error_ = parsed.error().message;
        if (out_error) *out_error = last_reload_error_;
        return std::unexpected(parsed.error());
    }
    return reload_asset(std::move(*parsed), out_error);
}

void VfxGraphInstance::build_render_data(Vec3 camera_pos,
                                         ParticleRenderData& out_particles,
                                         ParticleVec<VfxMeshParticleInstance>& out_meshes,
                                         bool clear_outputs) const {
    if (clear_outputs) {
        out_particles.clear();
        out_meshes.clear();
    }
    if (!initialized_) return;

    struct AlphaItem {
        GpuParticle p;
        float dist_sq = 0.0f;
    };
    ParticleVec<AlphaItem> alpha_sort;

    for (size_t si = 0u; si < stages_.size(); ++si) {
        const VfxStageRuntime& rt = stages_[si];
        const VfxEmitterStage& s = rt.stage;
        if (!s.enabled) continue;
        const bool is_local = (s.space == ParticleSpace::Local);
        const float soft_fade = effective_soft_fade_dist(rt);

        if (s.render_mode == VfxRenderMode::Ribbon) {
            RibbonTrailConfig rcfg{};
            rcfg.enabled = true;
            rcfg.max_points = s.ribbon.max_points;
            rcfg.lifetime_sec = s.ribbon.lifetime_sec;
            rcfg.min_vertex_distance = s.ribbon.min_vertex_distance;
            rcfg.width_start = s.ribbon.width_start;
            rcfg.width_end = s.ribbon.width_end;
            rcfg.color_start = s.color_over_life.evaluate(0.0f);
            rcfg.color_end = s.color_over_life.evaluate(1.0f);
            rcfg.blend_mode = s.blend_mode;
            rcfg.soft_fade_dist = soft_fade;

            ParticleVec<RibbonVertex>& dst_v = (s.blend_mode == ParticleBlendMode::AlphaBlend)
                ? out_particles.alpha_ribbon_verts : out_particles.additive_ribbon_verts;
            ParticleVec<uint32_t>& dst_i = (s.blend_mode == ParticleBlendMode::AlphaBlend)
                ? out_particles.alpha_ribbon_indices : out_particles.additive_ribbon_indices;
            const size_t prev_v = dst_v.size();
            rt.ribbon.build_mesh(camera_pos, rcfg, dst_v, dst_i);
            for (size_t vi = prev_v; vi < dst_v.size(); ++vi) {
                dst_v[vi].u += rt.uv_scroll_offset;
            }
            continue;
        }

        if (s.render_mode == VfxRenderMode::Mesh) {
            for (size_t slot = 0u; slot < rt.particles.size() && slot < rt.mesh_states.size(); ++slot) {
                const GpuParticle& raw = rt.particles[slot];
                if (!raw.is_alive() || raw.size_rot_ang_flags.x <= 0.0f) continue;
                Vec3 wp(raw.pos_age.x, raw.pos_age.y, raw.pos_age.z);
                Quat wr = rt.mesh_states[slot].rotation;
                if (is_local) {
                    wp = origin_pos_ + origin_rot_.rotate(wp);
                    wr = normalize_quat_safe(origin_rot_ * wr);
                }
                VfxMeshParticleInstance mi{};
                mi.gpu.pos_scale = Float4{wp.x, wp.y, wp.z, raw.size_rot_ang_flags.x};
                mi.gpu.rot_quat = Float4{wr.x, wr.y, wr.z, wr.w};
                mi.gpu.color = Float4{
                    raw.color.x * s.mesh.tint.x,
                    raw.color.y * s.mesh.tint.y,
                    raw.color.z * s.mesh.tint.z,
                    raw.color.w * s.mesh.tint.w
                };
                mi.stage_index = static_cast<uint32_t>(si);
                mi.mesh_asset_id = rt.mesh_asset_id;
                out_meshes.push_back(mi);
            }
            continue;
        }

        // SoftBillboard
        const bool is_alpha = (s.blend_mode == ParticleBlendMode::AlphaBlend);
        for (const GpuParticle& raw : rt.particles) {
            if (!raw.is_alive() || raw.size_rot_ang_flags.x <= 0.0f || raw.color.w <= 0.001f) {
                continue;
            }
            GpuParticle gp = raw;
            if (is_local) {
                const Vec3 wp = origin_pos_ + origin_rot_.rotate(Vec3(gp.pos_age.x, gp.pos_age.y, gp.pos_age.z));
                gp.pos_age.x = wp.x;
                gp.pos_age.y = wp.y;
                gp.pos_age.z = wp.z;
            }
            // Encode effective soft_fade_dist metadata for renderer batching via non-breaking copy
            if (is_alpha) {
                const Vec3 p(gp.pos_age.x, gp.pos_age.y, gp.pos_age.z);
                alpha_sort.push_back(AlphaItem{gp, length_sq(p - camera_pos)});
            } else {
                out_particles.additive_billboards.push_back(gp);
            }
        }
    }

    if (!alpha_sort.empty()) {
        std::stable_sort(alpha_sort.begin(), alpha_sort.end(),
                         [](const AlphaItem& a, const AlphaItem& b) { return a.dist_sq > b.dist_sq; });
        for (const AlphaItem& it : alpha_sort) {
            out_particles.alpha_billboards.push_back(it.p);
        }
    }
}

const VfxStageRuntime* VfxGraphInstance::find_stage(std::string_view name) const noexcept {
    for (const VfxStageRuntime& rt : stages_) {
        if (rt.stage.name == name) return &rt;
    }
    return nullptr;
}

VfxGraphStats VfxGraphInstance::stats() const noexcept {
    VfxGraphStats st{};
    st.stage_count = static_cast<uint32_t>(stages_.size());
    st.reload_generation = reload_generation_;
    st.failed_reload_count = failed_reload_count_;
    for (const VfxStageRuntime& rt : stages_) {
        st.total_alive += rt.alive_count;
        if (rt.stage.render_mode == VfxRenderMode::Mesh) {
            st.mesh_alive += rt.alive_count;
        } else if (rt.stage.render_mode == VfxRenderMode::SoftBillboard) {
            st.billboard_alive += rt.alive_count;
        }
        if (rt.stage.render_mode == VfxRenderMode::Ribbon && rt.ribbon.point_count() >= 2u) {
            ++st.active_ribbons;
            st.ribbon_verts += rt.ribbon.vertex_count();
        }
        st.total_spawned += rt.total_spawned;
        st.collision_events += rt.collision_count;
        st.sub_emitter_events += rt.sub_emit_count;
    }
    return st;
}

uint64_t VfxGraphInstance::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    fnv_mix_u32(h, asset_.schema_version);
    fnv_mix_u32(h, asset_.seed);
    fnv_mix_f32(h, elapsed_sec_);
    fnv_mix_f32(h, origin_pos_.x);
    fnv_mix_f32(h, origin_pos_.y);
    fnv_mix_f32(h, origin_pos_.z);
    fnv_mix_u32(h, static_cast<uint32_t>(stages_.size()));

    for (const VfxStageRuntime& rt : stages_) {
        fnv_mix_u64(h, static_cast<uint64_t>(rt.stage.name.size()));
        for (char c : rt.stage.name) fnv_mix_u8(h, static_cast<uint8_t>(c));
        fnv_mix_u32(h, rt.ring_cursor);
        fnv_mix_u32(h, rt.tick_index);
        fnv_mix_u32(h, rt.alive_count);
        fnv_mix_u64(h, rt.total_spawned);
        fnv_mix_u64(h, rt.collision_count);
        fnv_mix_u64(h, rt.sub_emit_count);
        fnv_mix_f32(h, rt.uv_scroll_offset);
        for (size_t i = 0u; i < rt.particles.size(); ++i) {
            const GpuParticle& p = rt.particles[i];
            fnv_mix_u8(h, p.is_alive() ? 1u : 0u);
            if (p.is_alive()) {
                fnv_mix_f32(h, p.pos_age.x);
                fnv_mix_f32(h, p.pos_age.y);
                fnv_mix_f32(h, p.pos_age.z);
                fnv_mix_f32(h, p.pos_age.w);
                fnv_mix_f32(h, p.vel_lifetime.x);
                fnv_mix_f32(h, p.vel_lifetime.y);
                fnv_mix_f32(h, p.vel_lifetime.z);
                fnv_mix_f32(h, p.vel_lifetime.w);
                fnv_mix_f32(h, p.size_rot_ang_flags.x);
                fnv_mix_f32(h, p.size_rot_ang_flags.y);
                if (i < rt.mesh_states.size()) {
                    fnv_mix_f32(h, rt.mesh_states[i].rotation.x);
                    fnv_mix_f32(h, rt.mesh_states[i].rotation.y);
                    fnv_mix_f32(h, rt.mesh_states[i].rotation.z);
                    fnv_mix_f32(h, rt.mesh_states[i].rotation.w);
                }
            }
        }
        fnv_mix_u32(h, rt.ribbon.point_count());
        for (const RibbonPoint& rp : rt.ribbon.points()) {
            fnv_mix_f32(h, rp.position.x);
            fnv_mix_f32(h, rp.position.y);
            fnv_mix_f32(h, rp.position.z);
            fnv_mix_f32(h, rp.age);
        }
    }
    return h;
}

VfxGraphInstance::Snapshot VfxGraphInstance::capture_snapshot() const {
    Snapshot s{};
    s.asset = asset_;
    s.stages = stages_;
    s.origin_pos = origin_pos_;
    s.origin_rot = origin_rot_;
    s.elapsed_sec = elapsed_sec_;
    s.reload_generation = reload_generation_;
    s.failed_reload_count = failed_reload_count_;
    s.last_reload_error = last_reload_error_;
    s.initialized = initialized_;
    return s;
}

void VfxGraphInstance::restore_snapshot(const Snapshot& snap) {
    // Reject corrupt/out-of-bounds snapshots transactionally (leave live state untouched).
    if (!snap.initialized) {
        clear();
        return;
    }
    if (!validate_vfx_asset(snap.asset).has_value() ||
        snap.stages.size() != snap.asset.stages.size() ||
        snap.stages.size() > kMaxVfxStages ||
        !is_finite_vec3(snap.origin_pos) ||
        !std::isfinite(snap.elapsed_sec) || snap.elapsed_sec < 0.0f) {
        return;
    }
    for (size_t i = 0u; i < snap.stages.size(); ++i) {
        const VfxStageRuntime& rt = snap.stages[i];
        const uint32_t cap = snap.asset.stages[i].max_particles;
        if (rt.particles.size() != cap ||
            rt.particle_depths.size() != cap ||
            (snap.asset.stages[i].render_mode == VfxRenderMode::Mesh && rt.mesh_states.size() != cap) ||
            rt.alive_count > cap ||
            !std::isfinite(rt.elapsed_sec) || !std::isfinite(rt.spawn_accum) || !std::isfinite(rt.uv_scroll_offset)) {
            return;
        }
    }
    asset_ = snap.asset;
    stages_ = snap.stages;
    origin_pos_ = snap.origin_pos;
    origin_rot_ = normalize_quat_safe(snap.origin_rot);
    elapsed_sec_ = snap.elapsed_sec;
    reload_generation_ = snap.reload_generation;
    failed_reload_count_ = snap.failed_reload_count;
    last_reload_error_ = snap.last_reload_error;
    initialized_ = snap.initialized;
}

} // namespace stratum::particles
