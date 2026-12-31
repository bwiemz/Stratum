#include "stratum/runtime/gameplay_debugger.hpp"

#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <system_error>
#include <unordered_set>

namespace stratum::runtime {

namespace {

namespace fs = std::filesystem;
using scene::JsonValue;

constexpr size_t kMaxBundleFileBytes = 64u * 1024u * 1024u;
constexpr size_t kMaxBundleNameBytes = 128u;
constexpr size_t kMaxBundleExtraFiles = 32u;

[[nodiscard]] bool has_control_chars(std::string_view sv) noexcept {
    for (unsigned char c : sv) {
        if (c < 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

[[nodiscard]] bool is_finite_world_coord(const WorldCoord3& p) noexcept {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
           std::abs(p.x) <= kMaxSafeWorldCoordM &&
           std::abs(p.y) <= kMaxSafeWorldCoordM &&
           std::abs(p.z) <= kMaxSafeWorldCoordM;
}

[[nodiscard]] bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
           std::abs(v.x) <= kMaxSafeTraceFloat &&
           std::abs(v.y) <= kMaxSafeTraceFloat &&
           std::abs(v.z) <= kMaxSafeTraceFloat;
}

[[nodiscard]] std::string json_escape_str(std::string_view s) {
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

[[nodiscard]] std::string format_f64_json(double v) {
    const double clean = (v == 0.0 || !std::isfinite(v)) ? 0.0 : v;
    return std::format("{:.15g}", clean);
}

[[nodiscard]] std::string format_f32_json(float v) {
    const float clean = (v == 0.0f || !std::isfinite(v)) ? 0.0f : v;
    return std::format("{:.7g}", clean);
}

[[nodiscard]] bool is_valid_trace_string(std::string_view s, bool require_non_empty = false) noexcept {
    if (require_non_empty && s.empty()) return false;
    return s.size() <= kMaxEventStringBytes && !has_control_chars(s);
}

[[nodiscard]] bool is_reserved_repro_filename(std::string_view rel_lower) noexcept {
    static constexpr std::array<std::string_view, 7> kReserved = {
        "repro_manifest.json",
        "actual_trace.sttrace",
        "expected_trace.sttrace",
        "scene.stscene",
        "input_replay.strep",
        "divergence_diff.json",
        "causal_analysis.json"
    };
    return std::find(kReserved.begin(), kReserved.end(), rel_lower) != kReserved.end();
}

[[nodiscard]] bool is_apple_os_root_symlink(const fs::path& p) noexcept {
#if defined(__APPLE__)
    const std::string g = p.generic_string();
    return g == "/var" || g == "/tmp" || g == "/etc";
#else
    (void)p;
    return false;
#endif
}

[[nodiscard]] std::string format_hex_u64(uint64_t v) {
    return std::format("0x{:016x}", v);
}

[[nodiscard]] double world_coord_distance(const WorldCoord3& a, const WorldCoord3& b) noexcept {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    const double dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

[[nodiscard]] float float3_distance(Float3 a, Float3 b) noexcept {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

[[nodiscard]] std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

[[nodiscard]] bool contains_icase(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return true;
    return to_lower_ascii(haystack).find(to_lower_ascii(needle)) != std::string::npos;
}

[[nodiscard]] int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

[[nodiscard]] std::string sanitize_event_string(std::string_view sv) {
    std::string out;
    const size_t lim = std::min(sv.size(), kMaxEventStringBytes);
    out.reserve(lim);
    for (size_t i = 0u; i < lim; ++i) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        if (c < 0x20u || c == 0x7Fu) {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

[[nodiscard]] bool parse_hex_or_dec_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    int base = 10;
    if (sv.starts_with("0x") || sv.starts_with("0X")) {
        sv.remove_prefix(2u);
        base = 16;
    }
    if (sv.empty()) return false;
    uint64_t val = 0ULL;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val, base);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = val;
    return true;
}

// ============================================================================
// Strict RFC-8259 JSON DOM Parser for `.sttrace`
// Rejects duplicate keys, unknown keys, NaN/Inf, extreme exponents (1e100/1e20),
// and OOM array/string sizes before any float/int conversion.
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

class TraceStrictJsonParser {
public:
    explicit TraceStrictJsonParser(std::string_view src) : src_(src) {}

    [[nodiscard]] Result<StrictJsonVal> parse() {
        if (src_.size() > kMaxTraceJsonBytes) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format(".sttrace JSON exceeds maximum size ({} bytes)", kMaxTraceJsonBytes)));
        }
        skip_ws();
        auto val = parse_value(0u);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Trailing characters after .sttrace JSON root"));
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
        if (depth > kMaxTraceJsonDepth) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, ".sttrace JSON nesting depth exceeds limit"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Unexpected end of .sttrace JSON input"));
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
            std::format("Unexpected token '{}' in .sttrace JSON at byte {}", c, pos_)));
    }

    Result<StrictJsonVal> parse_string_val() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in .sttrace JSON"));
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
                    ErrorCode::ParseError, "Unescaped control character in .sttrace JSON string"));
            }
            ++pos_;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError, "Truncated string escape in .sttrace JSON"));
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
                                ErrorCode::ParseError, "Truncated \\u escape in .sttrace JSON"));
                        }
                        uint32_t cp = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const int n = hex_nibble(src_[pos_++]);
                            if (n < 0) {
                                return std::unexpected(make_error(
                                    ErrorCode::ParseError, "Invalid \\u hex digit in .sttrace JSON"));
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
                            ErrorCode::ParseError, "Invalid escape sequence in .sttrace JSON"));
                }
            } else {
                out.push_back(c);
            }
            if (out.size() > kMaxEventStringBytes * 4u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, ".sttrace JSON string exceeds maximum length"));
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated string in .sttrace JSON"));
    }

    Result<StrictJsonVal> parse_number() {
        const size_t start = pos_;
        bool has_dot_or_exp = false;
        const bool negative = (src_[pos_] == '-');
        if (negative) ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid number in .sttrace JSON"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Leading zeros not permitted in .sttrace JSON number"));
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
                    ErrorCode::ParseError, "Invalid fractional digits in .sttrace JSON number"));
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
                    ErrorCode::ParseError, "Invalid exponent in .sttrace JSON number"));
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
                ErrorCode::ParseError, "Out-of-range or non-finite number in .sttrace JSON: " + std::string(tok)));
        }
        // Reject extreme magnitudes before any downstream float/uint cast (UBSan-safe for 1e100/1e20!)
        if ((negative || has_dot_or_exp) && std::abs(dval) > kMaxSafeWorldCoordM) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Numeric value exceeds safe trace range in .sttrace JSON: " + std::string(tok)));
        }
        StrictJsonVal v;
        v.kind = StrictJsonVal::Kind::Number;
        v.nval = dval;
        if (!negative && !has_dot_or_exp) {
            uint64_t uv = 0ULL;
            const auto [uptr, uec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
            if (uec != std::errc{} || uptr != tok.data() + tok.size()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, "Integer literal overflow in .sttrace JSON: " + std::string(tok)));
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
        const size_t max_elems = static_cast<size_t>(kMaxEventRingCapacity);
        while (pos_ < src_.size()) {
            if (v.aval.size() >= max_elems) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, ".sttrace JSON array exceeds element limit"));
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
                ErrorCode::ParseError, "Expected ',' or ']' in .sttrace JSON array"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated array in .sttrace JSON"));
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
                        "Duplicate key in .sttrace JSON object: '" + key->sval + "'"));
                }
            }
            if (v.okeys.size() >= 64u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, ".sttrace JSON object exceeds key count limit"));
            }
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Expected ':' after key in .sttrace JSON object"));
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
                ErrorCode::ParseError, "Expected ',' or '}' in .sttrace JSON object"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated object in .sttrace JSON"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

[[nodiscard]] Status check_allowed_keys(const StrictJsonVal& obj,
                                        std::span<const std::string_view> allowed,
                                        std::string_view ctx) {
    for (const std::string& k : obj.okeys) {
        if (std::find(allowed.begin(), allowed.end(), k) == allowed.end()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Unknown key '{}' in .sttrace {}", k, ctx)));
        }
    }
    return {};
}

[[nodiscard]] Status req_str(const StrictJsonVal& obj,
                             std::string_view key,
                             std::string& out,
                             bool required,
                             std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) {
        if (required) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Missing required string '{}' in .sttrace {}", key, ctx)));
        }
        return {};
    }
    if (v->kind != StrictJsonVal::Kind::String) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' must be string in .sttrace {}", key, ctx)));
    }
    if (v->sval.size() > kMaxEventStringBytes || has_control_chars(v->sval)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' exceeds length limit or has control characters in .sttrace {}", key, ctx)));
    }
    out = v->sval;
    return {};
}

[[nodiscard]] Status req_bool(const StrictJsonVal& obj,
                              std::string_view key,
                              bool& out,
                              bool required,
                              std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) {
        if (required) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Missing required boolean '{}' in .sttrace {}", key, ctx)));
        }
        return {};
    }
    if (v->kind != StrictJsonVal::Kind::Bool) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' must be boolean in .sttrace {}", key, ctx)));
    }
    out = v->bval;
    return {};
}

[[nodiscard]] Status req_u64(const StrictJsonVal& obj,
                             std::string_view key,
                             uint64_t& out,
                             bool required,
                             std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) {
        if (required) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Missing required uint64 '{}' in .sttrace {}", key, ctx)));
        }
        return {};
    }
    if (v->kind == StrictJsonVal::Kind::Number && v->is_uint) {
        out = v->uval;
        return {};
    }
    if (v->kind == StrictJsonVal::Kind::String) {
        uint64_t parsed = 0ULL;
        if (parse_hex_or_dec_u64(v->sval, parsed)) {
            out = parsed;
            return {};
        }
    }
    return std::unexpected(make_error(
        ErrorCode::ValidationError,
        std::format("Field '{}' must be uint64 or 0x hex string in .sttrace {}", key, ctx)));
}

[[nodiscard]] Status req_u32(const StrictJsonVal& obj,
                             std::string_view key,
                             uint32_t& out,
                             bool required,
                             std::string_view ctx) {
    uint64_t tmp = 0ULL;
    if (auto st = req_u64(obj, key, tmp, required, ctx); !st) return st;
    if (!obj.find(key)) return {};
    if (tmp > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' exceeds uint32 range in .sttrace {}", key, ctx)));
    }
    out = static_cast<uint32_t>(tmp);
    return {};
}

[[nodiscard]] Status req_f64_range(const StrictJsonVal& obj,
                                   std::string_view key,
                                   double min_v,
                                   double max_v,
                                   double& out,
                                   bool required,
                                   std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) {
        if (required) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Missing required number '{}' in .sttrace {}", key, ctx)));
        }
        return {};
    }
    if (v->kind != StrictJsonVal::Kind::Number || !std::isfinite(v->nval) ||
        v->nval < min_v || v->nval > max_v) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' out of range [{}, {}] in .sttrace {}", key, min_v, max_v, ctx)));
    }
    out = v->nval;
    return {};
}

[[nodiscard]] Status req_f32_range(const StrictJsonVal& obj,
                                   std::string_view key,
                                   float min_v,
                                   float max_v,
                                   float& out,
                                   bool required,
                                   std::string_view ctx) {
    double d = 0.0;
    if (auto st = req_f64_range(obj, key, static_cast<double>(min_v), static_cast<double>(max_v), d, required, ctx); !st) {
        return st;
    }
    if (obj.find(key)) {
        out = static_cast<float>(d);
    }
    return {};
}

[[nodiscard]] Status req_world_pos(const StrictJsonVal& obj,
                                   std::string_view key,
                                   WorldCoord3& out,
                                   bool required,
                                   std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) {
        if (required) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Missing required world_pos '{}' in .sttrace {}", key, ctx)));
        }
        return {};
    }
    if (v->kind != StrictJsonVal::Kind::Array || v->aval.size() != 3u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' must be [x,y,z] array in .sttrace {}", key, ctx)));
    }
    std::array<double, 3> coords{};
    for (size_t i = 0u; i < 3u; ++i) {
        const StrictJsonVal& e = v->aval[i];
        if (e.kind != StrictJsonVal::Kind::Number || !std::isfinite(e.nval) ||
            std::abs(e.nval) > kMaxSafeWorldCoordM) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Invalid coordinate in '{}' in .sttrace {}", key, ctx)));
        }
        coords[i] = e.nval;
    }
    out = WorldCoord3{coords[0], coords[1], coords[2]};
    return {};
}

[[nodiscard]] Status req_float3(const StrictJsonVal& obj,
                                std::string_view key,
                                Float3& out,
                                bool required,
                                std::string_view ctx) {
    const StrictJsonVal* v = obj.find(key);
    if (!v) {
        if (required) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Missing required vec3 '{}' in .sttrace {}", key, ctx)));
        }
        return {};
    }
    if (v->kind != StrictJsonVal::Kind::Array || v->aval.size() != 3u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Field '{}' must be [x,y,z] array in .sttrace {}", key, ctx)));
    }
    std::array<float, 3> coords{};
    for (size_t i = 0u; i < 3u; ++i) {
        const StrictJsonVal& e = v->aval[i];
        if (e.kind != StrictJsonVal::Kind::Number || !std::isfinite(e.nval) ||
            std::abs(e.nval) > static_cast<double>(kMaxSafeTraceFloat)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Invalid float component in '{}' in .sttrace {}", key, ctx)));
        }
        coords[i] = static_cast<float>(e.nval);
    }
    out = Float3{coords[0], coords[1], coords[2]};
    return {};
}

[[nodiscard]] bool events_canonically_match(const GameplayEvent& a,
                                            const GameplayEvent& b,
                                            double pos_eps) noexcept {
    if (a.fixed_tick != b.fixed_tick ||
        a.category != b.category ||
        a.entity_name != b.entity_name ||
        a.peer_entity_name != b.peer_entity_name ||
        a.state_tag != b.state_tag ||
        a.detail != b.detail) {
        return false;
    }
    if (std::abs(a.value_f32 - b.value_f32) > 1e-3f) {
        return false;
    }
    if (world_coord_distance(a.world_pos, b.world_pos) > std::max(pos_eps, 1e-3)) {
        return false;
    }
    return true;
}

[[nodiscard]] uint32_t category_root_priority(GameplayEventCategory cat) noexcept {
    switch (cat) {
        case GameplayEventCategory::Input:            return 0u;
        case GameplayEventCategory::SaveLoad:         return 1u;
        case GameplayEventCategory::NetworkSnapshot:  return 2u;
        case GameplayEventCategory::Trigger:          return 3u;
        case GameplayEventCategory::CombatHit:        return 4u;
        case GameplayEventCategory::Destruction:      return 5u;
        case GameplayEventCategory::MotionWarp:       return 6u;
        case GameplayEventCategory::AiTransition:     return 7u;
        case GameplayEventCategory::PhysicsContact:   return 8u;
        case GameplayEventCategory::AnimState:        return 9u;
        case GameplayEventCategory::Custom:           return 10u;
        case GameplayEventCategory::AssertionFailure: return 11u;
    }
    return 12u;
}

[[nodiscard]] bool looks_like_anomaly_tag(std::string_view tag, std::string_view detail) {
    static constexpr std::array<std::string_view, 10> kAnomalyTokens = {
        "fail", "defeat", "obstruct", "abort", "miss", "timeout", "blocked", "error", "desync", "reject"
    };
    for (std::string_view tok : kAnomalyTokens) {
        if (contains_icase(tag, tok) || contains_icase(detail, tok)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] Status read_file_bounded(const fs::path& p, size_t max_bytes, std::string& out) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(p, ec);
    if (ec || !fs::exists(st)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "File not found: " + p.string()));
    }
    if (fs::is_symlink(st)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Refusing symlink input file: " + p.string()));
    }
    if (!fs::is_regular_file(st)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Path is not a regular file: " + p.string()));
    }
    const uint64_t fsz = fs::file_size(p, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed sizing file: " + p.string()));
    }
    if (fsz > static_cast<uint64_t>(max_bytes)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("File '{}' exceeds size ceiling ({} > {} bytes)", p.string(), fsz, max_bytes)));
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed opening file: " + p.string()));
    }
    out.resize(static_cast<size_t>(fsz));
    if (fsz > 0ULL) {
        ifs.read(out.data(), static_cast<std::streamsize>(fsz));
        if (!ifs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed reading file: " + p.string()));
        }
    }
    return {};
}

} // namespace

// ============================================================================
// Category Enum Conversion
// ============================================================================

std::string_view gameplay_event_category_to_string(GameplayEventCategory cat) noexcept {
    switch (cat) {
        case GameplayEventCategory::Input:            return "Input";
        case GameplayEventCategory::PhysicsContact:   return "PhysicsContact";
        case GameplayEventCategory::Trigger:          return "Trigger";
        case GameplayEventCategory::CombatHit:        return "CombatHit";
        case GameplayEventCategory::AiTransition:     return "AiTransition";
        case GameplayEventCategory::AnimState:        return "AnimState";
        case GameplayEventCategory::MotionWarp:       return "MotionWarp";
        case GameplayEventCategory::Destruction:      return "Destruction";
        case GameplayEventCategory::NetworkSnapshot:  return "NetworkSnapshot";
        case GameplayEventCategory::SaveLoad:         return "SaveLoad";
        case GameplayEventCategory::AssertionFailure: return "AssertionFailure";
        case GameplayEventCategory::Custom:           return "Custom";
    }
    return "Custom";
}

std::optional<GameplayEventCategory> parse_gameplay_event_category(std::string_view text) noexcept {
    if (text == "Input")            return GameplayEventCategory::Input;
    if (text == "PhysicsContact")   return GameplayEventCategory::PhysicsContact;
    if (text == "Trigger")          return GameplayEventCategory::Trigger;
    if (text == "CombatHit")        return GameplayEventCategory::CombatHit;
    if (text == "AiTransition")     return GameplayEventCategory::AiTransition;
    if (text == "AnimState")        return GameplayEventCategory::AnimState;
    if (text == "MotionWarp")       return GameplayEventCategory::MotionWarp;
    if (text == "Destruction")      return GameplayEventCategory::Destruction;
    if (text == "NetworkSnapshot")  return GameplayEventCategory::NetworkSnapshot;
    if (text == "SaveLoad")         return GameplayEventCategory::SaveLoad;
    if (text == "AssertionFailure") return GameplayEventCategory::AssertionFailure;
    if (text == "Custom")           return GameplayEventCategory::Custom;
    return std::nullopt;
}

// ============================================================================
// GameplayEventRing
// ============================================================================

GameplayEventRing::GameplayEventRing(uint32_t cap) {
    if (cap >= 1u && cap <= kMaxEventRingCapacity) {
        capacity_ = cap;
    } else {
        capacity_ = kDefaultEventRingCapacity;
    }
}

Status GameplayEventRing::configure(uint32_t cap) {
    if (cap == 0u || cap > kMaxEventRingCapacity) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("GameplayEventRing capacity {} out of range [1, {}]", cap, kMaxEventRingCapacity)));
    }
    clear();
    capacity_ = cap;
    return {};
}

uint64_t GameplayEventRing::push(GameplayEvent ev) {
    if (capacity_ == 0u) {
        capacity_ = kDefaultEventRingCapacity;
    }
    if (buffer_.size() != static_cast<size_t>(capacity_)) {
        buffer_.resize(static_cast<size_t>(capacity_));
    }
    ev.seq = next_seq_++;
    ev.entity_name = sanitize_event_string(ev.entity_name);
    ev.peer_entity_name = sanitize_event_string(ev.peer_entity_name);
    ev.state_tag = sanitize_event_string(ev.state_tag);
    ev.detail = sanitize_event_string(ev.detail);
    if (!is_finite_world_coord(ev.world_pos)) {
        ev.world_pos = WorldCoord3{};
    }
    if (!std::isfinite(ev.value_f32) || std::abs(ev.value_f32) > kMaxSafeTraceFloat) {
        ev.value_f32 = 0.0f;
    }

    buffer_[head_] = std::move(ev);
    head_ = (head_ + 1u) % capacity_;
    ++total_recorded_;
    if (count_ < capacity_) {
        ++count_;
    } else {
        ++evicted_count_;
    }
    return next_seq_ - 1ULL;
}

void GameplayEventRing::clear() noexcept {
    buffer_.clear();
    buffer_.shrink_to_fit();
    head_ = 0u;
    count_ = 0u;
    next_seq_ = 1ULL;
    total_recorded_ = 0ULL;
    evicted_count_ = 0ULL;
}

void GameplayEventRing::reset() noexcept {
    head_ = 0u;
    count_ = 0u;
    next_seq_ = 1ULL;
    total_recorded_ = 0ULL;
    evicted_count_ = 0ULL;
    buffer_.clear();
}

std::vector<GameplayEvent> GameplayEventRing::ordered_events() const {
    std::vector<GameplayEvent> out;
    if (count_ == 0u || buffer_.empty()) {
        return out;
    }
    out.reserve(count_);
    const uint32_t oldest = (count_ == capacity_) ? head_ : 0u;
    for (uint32_t i = 0u; i < count_; ++i) {
        const uint32_t idx = (oldest + i) % capacity_;
        out.push_back(buffer_[idx]);
    }
    return out;
}

const GameplayEvent* GameplayEventRing::find_by_seq(uint64_t seq) const noexcept {
    if (count_ == 0u || buffer_.empty() || seq == 0ULL || seq >= next_seq_) {
        return nullptr;
    }
    const uint64_t first_live_seq = next_seq_ - static_cast<uint64_t>(count_);
    if (seq < first_live_seq) {
        return nullptr;
    }
    const uint64_t offset = seq - first_live_seq;
    const uint32_t oldest = (count_ == capacity_) ? head_ : 0u;
    const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(oldest) + offset) % capacity_);
    const GameplayEvent& candidate = buffer_[idx];
    return (candidate.seq == seq) ? &candidate : nullptr;
}

// ============================================================================
// GameplayDebugger
// ============================================================================

Status GameplayDebugger::configure(const GameplayDebuggerConfig& cfg) {
    if (cfg.event_ring_capacity == 0u || cfg.event_ring_capacity > kMaxEventRingCapacity) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("event_ring_capacity {} out of range [1, {}]",
                        cfg.event_ring_capacity, kMaxEventRingCapacity)));
    }
    if (cfg.checkpoint_capacity == 0u || cfg.checkpoint_capacity > kMaxCheckpointCapacity) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("checkpoint_capacity {} out of range [1, {}]",
                        cfg.checkpoint_capacity, kMaxCheckpointCapacity)));
    }
    if (cfg.checkpoint_interval == 0u) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "checkpoint_interval must be >= 1"));
    }
    if (cfg.max_entities_per_checkpoint == 0u || cfg.max_entities_per_checkpoint > kMaxEntitiesPerCheckpoint) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("max_entities_per_checkpoint {} out of range [1, {}]",
                        cfg.max_entities_per_checkpoint, kMaxEntitiesPerCheckpoint)));
    }
    if (auto st = event_ring_.configure(cfg.event_ring_capacity); !st) {
        return st;
    }
    config_ = cfg;
    enabled_ = cfg.enabled;
    cp_buffer_.clear();
    cp_buffer_.shrink_to_fit();
    cp_head_ = 0u;
    cp_count_ = 0u;
    cp_evicted_ = 0ULL;
    prev_action_bits_ = 0u;
    has_prev_action_bits_ = false;
    prev_ai_states_.clear();
    prev_anim_states_.clear();
    prev_warp_states_.clear();
    prev_entity_positions_.clear();
    return {};
}

void GameplayDebugger::reset() noexcept {
    event_ring_.reset();
    cp_buffer_.clear();
    cp_head_ = 0u;
    cp_count_ = 0u;
    cp_evicted_ = 0ULL;
    completed_ = false;
    outcome_tag_.clear();
    prev_action_bits_ = 0u;
    has_prev_action_bits_ = false;
    prev_ai_states_.clear();
    prev_anim_states_.clear();
    prev_warp_states_.clear();
    prev_entity_positions_.clear();
}

void GameplayDebugger::clear() noexcept {
    enabled_ = false;
    config_.enabled = false;
    event_ring_.clear();
    cp_buffer_.clear();
    cp_buffer_.shrink_to_fit();
    cp_head_ = 0u;
    cp_count_ = 0u;
    cp_evicted_ = 0ULL;
    session_name_.clear();
    scene_name_.clear();
    scene_hash_ = 0ULL;
    rng_seed_ = 0ULL;
    fixed_dt_ = SimulationClock::kDefaultFixedDt;
    completed_ = false;
    outcome_tag_.clear();
    prev_action_bits_ = 0u;
    has_prev_action_bits_ = false;
    prev_ai_states_.clear();
    prev_anim_states_.clear();
    prev_warp_states_.clear();
    prev_entity_positions_.clear();
}

void GameplayDebugger::set_session_info(std::string session_name,
                                        std::string scene_name,
                                        uint64_t scene_hash,
                                        uint64_t rng_seed,
                                        double fixed_dt) {
    session_name_ = sanitize_event_string(session_name);
    scene_name_ = sanitize_event_string(scene_name);
    scene_hash_ = scene_hash;
    rng_seed_ = rng_seed;
    if (std::isfinite(fixed_dt) &&
        fixed_dt >= SimulationClock::kMinFixedDt &&
        fixed_dt <= SimulationClock::kMaxFixedDt) {
        fixed_dt_ = fixed_dt;
    }
}

void GameplayDebugger::set_outcome(bool completed, std::string outcome_tag) {
    completed_ = completed;
    outcome_tag_ = sanitize_event_string(outcome_tag);
}

uint64_t GameplayDebugger::record_event(GameplayEvent ev) {
    if (!enabled_) [[likely]] {
        return 0ULL;
    }
    return event_ring_.push(std::move(ev));
}

void GameplayDebugger::record_checkpoint(TickCheckpoint cp) {
    if (!enabled_) [[likely]] {
        return;
    }
    const uint32_t cap = std::clamp(config_.checkpoint_capacity, 1u, kMaxCheckpointCapacity);
    if (cp_buffer_.size() != static_cast<size_t>(cap)) {
        cp_buffer_.resize(static_cast<size_t>(cap));
    }
    if (cp.entities.size() > static_cast<size_t>(config_.max_entities_per_checkpoint)) {
        cp.entities.resize(static_cast<size_t>(config_.max_entities_per_checkpoint));
    }
    for (EntityCheckpointSample& ent : cp.entities) {
        ent.entity_name = sanitize_event_string(ent.entity_name);
        ent.state_tag = sanitize_event_string(ent.state_tag);
        if (!is_finite_world_coord(ent.world_pos)) ent.world_pos = WorldCoord3{};
        if (!is_finite_f3(ent.velocity)) ent.velocity = Float3{0.0f, 0.0f, 0.0f};
    }
    std::sort(cp.entities.begin(), cp.entities.end(),
              [](const EntityCheckpointSample& a, const EntityCheckpointSample& b) {
                  if (a.entity_name != b.entity_name) return a.entity_name < b.entity_name;
                  return a.entity_id < b.entity_id;
              });

    cp_buffer_[cp_head_] = std::move(cp);
    cp_head_ = (cp_head_ + 1u) % cap;
    if (cp_count_ < cap) {
        ++cp_count_;
    } else {
        ++cp_evicted_;
    }
}

std::vector<TickCheckpoint> GameplayDebugger::ordered_checkpoints() const {
    std::vector<TickCheckpoint> out;
    if (cp_count_ == 0u || cp_buffer_.empty()) {
        return out;
    }
    const uint32_t cap = static_cast<uint32_t>(cp_buffer_.size());
    out.reserve(cp_count_);
    const uint32_t oldest = (cp_count_ == cap) ? cp_head_ : 0u;
    for (uint32_t i = 0u; i < cp_count_; ++i) {
        out.push_back(cp_buffer_[(oldest + i) % cap]);
    }
    return out;
}

GameplayTrace GameplayDebugger::export_trace(uint64_t current_tick,
                                             uint64_t final_state_hash) const {
    GameplayTrace trace{};
    trace.meta.schema_version = kGameplayTraceSchemaVersion;
    trace.meta.session_name = session_name_;
    trace.meta.scene_name = scene_name_;
    trace.meta.scene_hash = scene_hash_;
    trace.meta.rng_seed = rng_seed_;
    trace.meta.fixed_dt = fixed_dt_;
    trace.meta.total_ticks = current_tick;
    trace.meta.final_state_hash = final_state_hash;
    trace.meta.total_events_recorded = event_ring_.total_recorded();
    trace.meta.evicted_events = event_ring_.evicted_count();
    trace.meta.evicted_checkpoints = cp_evicted_;
    trace.meta.completed = completed_;
    trace.meta.outcome_tag = outcome_tag_;
    trace.checkpoints = ordered_checkpoints();
    trace.events = event_ring_.ordered_events();
    return trace;
}

bool GameplayDebugger::update_ai_state(uint64_t entity_key,
                                       std::string_view next_state,
                                       std::string& out_prev) {
    auto it = prev_ai_states_.find(entity_key);
    if (it == prev_ai_states_.end()) {
        out_prev.clear();
        prev_ai_states_.emplace(entity_key, std::string(next_state));
        return true;
    }
    if (it->second == next_state) {
        return false;
    }
    out_prev = it->second;
    it->second.assign(next_state);
    return true;
}

bool GameplayDebugger::update_anim_state(uint64_t entity_key,
                                         std::string_view next_state,
                                         std::string& out_prev) {
    auto it = prev_anim_states_.find(entity_key);
    if (it == prev_anim_states_.end()) {
        out_prev.clear();
        prev_anim_states_.emplace(entity_key, std::string(next_state));
        return true;
    }
    if (it->second == next_state) {
        return false;
    }
    out_prev = it->second;
    it->second.assign(next_state);
    return true;
}

bool GameplayDebugger::update_warp_state(uint64_t entity_key,
                                         std::string_view next_state,
                                         std::string& out_prev) {
    auto it = prev_warp_states_.find(entity_key);
    if (it == prev_warp_states_.end()) {
        out_prev.clear();
        prev_warp_states_.emplace(entity_key, std::string(next_state));
        return !next_state.empty() && next_state != "inactive";
    }
    if (it->second == next_state) {
        return false;
    }
    out_prev = it->second;
    it->second.assign(next_state);
    return true;
}

bool GameplayDebugger::lookup_and_update_entity_pos(uint64_t entity_key,
                                                    WorldCoord3 next_pos,
                                                    WorldCoord3& out_prev_pos) {
    auto it = prev_entity_positions_.find(entity_key);
    if (it == prev_entity_positions_.end()) {
        prev_entity_positions_.emplace(entity_key, next_pos);
        out_prev_pos = next_pos;
        return false;
    }
    out_prev_pos = it->second;
    it->second = next_pos;
    return true;
}

// ============================================================================
// JSON Serialization & Strict Validation / Parsing
// ============================================================================

JsonValue gameplay_event_to_json(const GameplayEvent& ev) {
    JsonValue j = JsonValue::make_object();
    j.set("seq", ev.seq);
    j.set("fixed_tick", ev.fixed_tick);
    j.set("category", std::string(gameplay_event_category_to_string(ev.category)));
    j.set("entity_id", format_hex_u64(ev.entity_id));
    j.set("entity_name", ev.entity_name);
    j.set("peer_entity_name", ev.peer_entity_name);
    JsonValue wp = JsonValue::make_array();
    wp.push_back(ev.world_pos.x);
    wp.push_back(ev.world_pos.y);
    wp.push_back(ev.world_pos.z);
    j.set("world_pos", std::move(wp));
    j.set("value_f32", static_cast<double>(ev.value_f32));
    j.set("state_tag", ev.state_tag);
    j.set("detail", ev.detail);
    return j;
}

JsonValue entity_checkpoint_sample_to_json(const EntityCheckpointSample& sample) {
    JsonValue j = JsonValue::make_object();
    j.set("entity_id", format_hex_u64(sample.entity_id));
    j.set("entity_name", sample.entity_name);
    JsonValue wp = JsonValue::make_array();
    wp.push_back(sample.world_pos.x);
    wp.push_back(sample.world_pos.y);
    wp.push_back(sample.world_pos.z);
    j.set("world_pos", std::move(wp));
    JsonValue vel = JsonValue::make_array();
    vel.push_back(static_cast<double>(sample.velocity.x));
    vel.push_back(static_cast<double>(sample.velocity.y));
    vel.push_back(static_cast<double>(sample.velocity.z));
    j.set("velocity", std::move(vel));
    j.set("state_tag", sample.state_tag);
    return j;
}

JsonValue tick_checkpoint_to_json(const TickCheckpoint& cp) {
    JsonValue j = JsonValue::make_object();
    j.set("tick", cp.tick);
    j.set("sim_time", cp.sim_time);
    j.set("state_hash", format_hex_u64(cp.state_hash));
    JsonValue ents = JsonValue::make_array();
    ents.array_val.reserve(cp.entities.size());
    for (const EntityCheckpointSample& s : cp.entities) {
        ents.push_back(entity_checkpoint_sample_to_json(s));
    }
    j.set("entities", std::move(ents));
    return j;
}

JsonValue gameplay_trace_metadata_to_json(const GameplayTraceMetadata& meta) {
    JsonValue m = JsonValue::make_object();
    m.set("schema_version", meta.schema_version);
    m.set("session_name", meta.session_name);
    m.set("scene_name", meta.scene_name);
    m.set("scene_hash", format_hex_u64(meta.scene_hash));
    m.set("rng_seed", format_hex_u64(meta.rng_seed));
    m.set("fixed_dt", meta.fixed_dt);
    m.set("total_ticks", meta.total_ticks);
    m.set("final_state_hash", format_hex_u64(meta.final_state_hash));
    m.set("total_events_recorded", meta.total_events_recorded);
    m.set("evicted_events", meta.evicted_events);
    m.set("evicted_checkpoints", meta.evicted_checkpoints);
    m.set("completed", meta.completed);
    m.set("outcome_tag", meta.outcome_tag);
    return m;
}

Status validate_gameplay_trace(const GameplayTrace& trace) {
    if (trace.meta.schema_version != kGameplayTraceSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Unsupported .sttrace schema_version {} (expected {})",
                        trace.meta.schema_version, kGameplayTraceSchemaVersion)));
    }
    if (!is_valid_trace_string(trace.meta.session_name) ||
        !is_valid_trace_string(trace.meta.scene_name) ||
        !is_valid_trace_string(trace.meta.outcome_tag)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid .sttrace metadata string (exceeds max length or contains control chars)"));
    }
    if (!std::isfinite(trace.meta.fixed_dt) ||
        trace.meta.fixed_dt < SimulationClock::kMinFixedDt ||
        trace.meta.fixed_dt > SimulationClock::kMaxFixedDt) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError, "Invalid .sttrace metadata.fixed_dt"));
    }
    if (trace.checkpoints.size() > static_cast<size_t>(kMaxCheckpointCapacity)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format(".sttrace checkpoints count {} exceeds cap {}",
                        trace.checkpoints.size(), kMaxCheckpointCapacity)));
    }
    if (trace.events.size() > static_cast<size_t>(kMaxEventRingCapacity)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format(".sttrace events count {} exceeds cap {}",
                        trace.events.size(), kMaxEventRingCapacity)));
    }
    for (const TickCheckpoint& cp : trace.checkpoints) {
        if (!std::isfinite(cp.sim_time) || cp.sim_time < 0.0 || cp.sim_time > 1.0e9) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid checkpoint sim_time"));
        }
        if (cp.entities.size() > static_cast<size_t>(kMaxEntitiesPerCheckpoint)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Checkpoint entities count exceeds cap"));
        }
        for (const EntityCheckpointSample& e : cp.entities) {
            if (!is_valid_trace_string(e.entity_name, true) ||
                !is_valid_trace_string(e.state_tag)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Invalid entity_name or state_tag in checkpoint (empty, too long, or control chars)"));
            }
            if (!is_finite_world_coord(e.world_pos) || !is_finite_f3(e.velocity)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError, "Non-finite or out-of-range entity pose in checkpoint"));
            }
        }
    }
    for (const GameplayEvent& ev : trace.events) {
        if (!is_valid_trace_string(ev.entity_name) ||
            !is_valid_trace_string(ev.peer_entity_name) ||
            !is_valid_trace_string(ev.state_tag) ||
            !is_valid_trace_string(ev.detail)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Invalid string field in gameplay event (exceeds max length or contains control chars)"));
        }
        if (!is_finite_world_coord(ev.world_pos) ||
            !std::isfinite(ev.value_f32) ||
            std::abs(ev.value_f32) > kMaxSafeTraceFloat) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Non-finite or out-of-range value in gameplay event"));
        }
    }
    return {};
}

std::string serialize_gameplay_trace_json(const GameplayTrace& trace, bool pretty) {
    // Emit exact decimal uint64_t literals directly (NEVER via JsonValue double scientific notation!)
    std::string out;
    out.reserve(512u + trace.checkpoints.size() * 256u + trace.events.size() * 256u);
    const std::string_view nl = pretty ? "\n" : "";
    const std::string_view sp = pretty ? " " : "";
    auto ind = [&](uint32_t level) {
        if (pretty && level > 0u) {
            out.append(static_cast<size_t>(level) * 2u, ' ');
        }
    };
    auto append_qstr = [&](std::string_view s) {
        out.push_back('"');
        out += json_escape_str(s);
        out.push_back('"');
    };

    out += '{'; out += nl;
    ind(1u); out += "\"schema_version\":"; out += sp; out += std::to_string(trace.meta.schema_version); out += ','; out += nl;

    // metadata
    ind(1u); out += "\"metadata\":"; out += sp; out += '{'; out += nl;
    ind(2u); out += "\"schema_version\":"; out += sp; out += std::to_string(trace.meta.schema_version); out += ','; out += nl;
    ind(2u); out += "\"session_name\":"; out += sp; append_qstr(trace.meta.session_name); out += ','; out += nl;
    ind(2u); out += "\"scene_name\":"; out += sp; append_qstr(trace.meta.scene_name); out += ','; out += nl;
    ind(2u); out += "\"scene_hash\":"; out += sp; append_qstr(format_hex_u64(trace.meta.scene_hash)); out += ','; out += nl;
    ind(2u); out += "\"rng_seed\":"; out += sp; append_qstr(format_hex_u64(trace.meta.rng_seed)); out += ','; out += nl;
    ind(2u); out += "\"fixed_dt\":"; out += sp; out += format_f64_json(trace.meta.fixed_dt); out += ','; out += nl;
    ind(2u); out += "\"total_ticks\":"; out += sp; out += std::to_string(trace.meta.total_ticks); out += ','; out += nl;
    ind(2u); out += "\"final_state_hash\":"; out += sp; append_qstr(format_hex_u64(trace.meta.final_state_hash)); out += ','; out += nl;
    ind(2u); out += "\"total_events_recorded\":"; out += sp; out += std::to_string(trace.meta.total_events_recorded); out += ','; out += nl;
    ind(2u); out += "\"evicted_events\":"; out += sp; out += std::to_string(trace.meta.evicted_events); out += ','; out += nl;
    ind(2u); out += "\"evicted_checkpoints\":"; out += sp; out += std::to_string(trace.meta.evicted_checkpoints); out += ','; out += nl;
    ind(2u); out += "\"completed\":"; out += sp; out += (trace.meta.completed ? "true" : "false"); out += ','; out += nl;
    ind(2u); out += "\"outcome_tag\":"; out += sp; append_qstr(trace.meta.outcome_tag); out += nl;
    ind(1u); out += "},"; out += nl;

    // checkpoints
    ind(1u); out += "\"checkpoints\":"; out += sp; out += '[';
    if (!trace.checkpoints.empty()) {
        out += nl;
        for (size_t ci = 0u; ci < trace.checkpoints.size(); ++ci) {
            const TickCheckpoint& cp = trace.checkpoints[ci];
            ind(2u); out += '{'; out += nl;
            ind(3u); out += "\"tick\":"; out += sp; out += std::to_string(cp.tick); out += ','; out += nl;
            ind(3u); out += "\"sim_time\":"; out += sp; out += format_f64_json(cp.sim_time); out += ','; out += nl;
            ind(3u); out += "\"state_hash\":"; out += sp; append_qstr(format_hex_u64(cp.state_hash)); out += ','; out += nl;
            ind(3u); out += "\"entities\":"; out += sp; out += '[';
            if (!cp.entities.empty()) {
                out += nl;
                for (size_t ei = 0u; ei < cp.entities.size(); ++ei) {
                    const EntityCheckpointSample& s = cp.entities[ei];
                    ind(4u); out += '{';
                    out += "\"entity_id\":"; out += sp; append_qstr(format_hex_u64(s.entity_id)); out += ','; out += sp;
                    out += "\"entity_name\":"; out += sp; append_qstr(s.entity_name); out += ','; out += sp;
                    out += "\"world_pos\":"; out += sp; out += '[';
                    out += format_f64_json(s.world_pos.x); out += ','; out += sp;
                    out += format_f64_json(s.world_pos.y); out += ','; out += sp;
                    out += format_f64_json(s.world_pos.z); out += "],"; out += sp;
                    out += "\"velocity\":"; out += sp; out += '[';
                    out += format_f32_json(s.velocity.x); out += ','; out += sp;
                    out += format_f32_json(s.velocity.y); out += ','; out += sp;
                    out += format_f32_json(s.velocity.z); out += "],"; out += sp;
                    out += "\"state_tag\":"; out += sp; append_qstr(s.state_tag);
                    out += '}';
                    if (ei + 1u < cp.entities.size()) out += ',';
                    out += nl;
                }
                ind(3u);
            }
            out += ']'; out += nl;
            ind(2u); out += '}';
            if (ci + 1u < trace.checkpoints.size()) out += ',';
            out += nl;
        }
        ind(1u);
    }
    out += "],"; out += nl;

    // events
    ind(1u); out += "\"events\":"; out += sp; out += '[';
    if (!trace.events.empty()) {
        out += nl;
        for (size_t i = 0u; i < trace.events.size(); ++i) {
            const GameplayEvent& ev = trace.events[i];
            ind(2u); out += '{';
            out += "\"seq\":"; out += sp; out += std::to_string(ev.seq); out += ','; out += sp;
            out += "\"fixed_tick\":"; out += sp; out += std::to_string(ev.fixed_tick); out += ','; out += sp;
            out += "\"category\":"; out += sp; append_qstr(gameplay_event_category_to_string(ev.category)); out += ','; out += sp;
            out += "\"entity_id\":"; out += sp; append_qstr(format_hex_u64(ev.entity_id)); out += ','; out += sp;
            out += "\"entity_name\":"; out += sp; append_qstr(ev.entity_name); out += ','; out += sp;
            out += "\"peer_entity_name\":"; out += sp; append_qstr(ev.peer_entity_name); out += ','; out += sp;
            out += "\"world_pos\":"; out += sp; out += '[';
            out += format_f64_json(ev.world_pos.x); out += ','; out += sp;
            out += format_f64_json(ev.world_pos.y); out += ','; out += sp;
            out += format_f64_json(ev.world_pos.z); out += "],"; out += sp;
            out += "\"value_f32\":"; out += sp; out += format_f32_json(ev.value_f32); out += ','; out += sp;
            out += "\"state_tag\":"; out += sp; append_qstr(ev.state_tag); out += ','; out += sp;
            out += "\"detail\":"; out += sp; append_qstr(ev.detail);
            out += '}';
            if (i + 1u < trace.events.size()) out += ',';
            out += nl;
        }
        ind(1u);
    }
    out += ']'; out += nl;
    out += '}';
    return out;
}

Status save_gameplay_trace_atomic(const fs::path& path,
                                  const GameplayTrace& trace,
                                  bool pretty) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Trace output path is empty"));
    }
    if (auto vst = validate_gameplay_trace(trace); !vst) {
        return vst;
    }
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(path, ec);
    if (!ec && fs::is_symlink(st)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Refusing to overwrite symlink trace path: " + path.string()));
    }
    const std::string payload = serialize_gameplay_trace_json(trace, pretty);
    return core::os_write_file_atomic_durable(path, payload, "sttrace");
}

Result<GameplayTrace> parse_gameplay_trace_json(std::string_view json_text) {
    TraceStrictJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) {
        return std::unexpected(root_res.error());
    }
    const StrictJsonVal& root = *root_res;
    if (root.kind != StrictJsonVal::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ValidationError, ".sttrace root must be a JSON object"));
    }

    static constexpr std::array<std::string_view, 4> kRootKeys = {
        "schema_version", "metadata", "checkpoints", "events"
    };
    if (auto st = check_allowed_keys(root, kRootKeys, "root"); !st) {
        return std::unexpected(st.error());
    }

    GameplayTrace trace{};
    uint32_t root_schema = 0u;
    if (auto st = req_u32(root, "schema_version", root_schema, true, "root"); !st) {
        return std::unexpected(st.error());
    }
    if (root_schema != kGameplayTraceSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Unsupported .sttrace schema_version {}", root_schema)));
    }

    // Metadata
    const StrictJsonVal* meta_v = root.find("metadata");
    if (!meta_v || meta_v->kind != StrictJsonVal::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ValidationError, ".sttrace missing required object 'metadata'"));
    }
    static constexpr std::array<std::string_view, 13> kMetaKeys = {
        "schema_version", "session_name", "scene_name", "scene_hash", "rng_seed",
        "fixed_dt", "total_ticks", "final_state_hash", "total_events_recorded",
        "evicted_events", "evicted_checkpoints", "completed", "outcome_tag"
    };
    if (auto st = check_allowed_keys(*meta_v, kMetaKeys, "metadata"); !st) {
        return std::unexpected(st.error());
    }
    trace.meta.schema_version = root_schema;
    if (meta_v->find("schema_version")) {
        uint32_t ms = 0u;
        if (auto st = req_u32(*meta_v, "schema_version", ms, true, "metadata"); !st) {
            return std::unexpected(st.error());
        }
        if (ms != root_schema) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, ".sttrace metadata.schema_version mismatches root schema_version"));
        }
    }
    if (auto st = req_str(*meta_v, "session_name", trace.meta.session_name, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_str(*meta_v, "scene_name", trace.meta.scene_name, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_u64(*meta_v, "scene_hash", trace.meta.scene_hash, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_u64(*meta_v, "rng_seed", trace.meta.rng_seed, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_f64_range(*meta_v, "fixed_dt", SimulationClock::kMinFixedDt, SimulationClock::kMaxFixedDt, trace.meta.fixed_dt, true, "metadata"); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = req_u64(*meta_v, "total_ticks", trace.meta.total_ticks, true, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_u64(*meta_v, "final_state_hash", trace.meta.final_state_hash, true, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_u64(*meta_v, "total_events_recorded", trace.meta.total_events_recorded, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_u64(*meta_v, "evicted_events", trace.meta.evicted_events, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_u64(*meta_v, "evicted_checkpoints", trace.meta.evicted_checkpoints, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_bool(*meta_v, "completed", trace.meta.completed, false, "metadata"); !st) return std::unexpected(st.error());
    if (auto st = req_str(*meta_v, "outcome_tag", trace.meta.outcome_tag, false, "metadata"); !st) return std::unexpected(st.error());

    // Checkpoints
    const StrictJsonVal* cps_v = root.find("checkpoints");
    if (!cps_v || cps_v->kind != StrictJsonVal::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ValidationError, ".sttrace missing required array 'checkpoints'"));
    }
    if (cps_v->aval.size() > static_cast<size_t>(kMaxCheckpointCapacity)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format(".sttrace checkpoints size {} exceeds cap {}", cps_v->aval.size(), kMaxCheckpointCapacity)));
    }
    static constexpr std::array<std::string_view, 4> kCpKeys = {
        "tick", "sim_time", "state_hash", "entities"
    };
    static constexpr std::array<std::string_view, 5> kEntKeys = {
        "entity_id", "entity_name", "world_pos", "velocity", "state_tag"
    };
    trace.checkpoints.reserve(cps_v->aval.size());
    for (const StrictJsonVal& cp_j : cps_v->aval) {
        if (cp_j.kind != StrictJsonVal::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Checkpoint entry must be an object"));
        }
        if (auto st = check_allowed_keys(cp_j, kCpKeys, "checkpoint"); !st) return std::unexpected(st.error());
        TickCheckpoint cp{};
        if (auto st = req_u64(cp_j, "tick", cp.tick, true, "checkpoint"); !st) return std::unexpected(st.error());
        if (auto st = req_f64_range(cp_j, "sim_time", 0.0, 1.0e9, cp.sim_time, true, "checkpoint"); !st) return std::unexpected(st.error());
        if (auto st = req_u64(cp_j, "state_hash", cp.state_hash, true, "checkpoint"); !st) return std::unexpected(st.error());
        const StrictJsonVal* ents_v = cp_j.find("entities");
        if (!ents_v || ents_v->kind != StrictJsonVal::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Checkpoint missing 'entities' array"));
        }
        if (ents_v->aval.size() > static_cast<size_t>(kMaxEntitiesPerCheckpoint)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Checkpoint entities size {} exceeds cap {}", ents_v->aval.size(), kMaxEntitiesPerCheckpoint)));
        }
        cp.entities.reserve(ents_v->aval.size());
        for (const StrictJsonVal& ej : ents_v->aval) {
            if (ej.kind != StrictJsonVal::Kind::Object) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Checkpoint entity must be an object"));
            }
            if (auto st = check_allowed_keys(ej, kEntKeys, "checkpoint.entity"); !st) return std::unexpected(st.error());
            EntityCheckpointSample ent{};
            if (auto st = req_u64(ej, "entity_id", ent.entity_id, false, "checkpoint.entity"); !st) return std::unexpected(st.error());
            if (auto st = req_str(ej, "entity_name", ent.entity_name, true, "checkpoint.entity"); !st) return std::unexpected(st.error());
            if (auto st = req_world_pos(ej, "world_pos", ent.world_pos, true, "checkpoint.entity"); !st) return std::unexpected(st.error());
            if (auto st = req_float3(ej, "velocity", ent.velocity, false, "checkpoint.entity"); !st) return std::unexpected(st.error());
            if (auto st = req_str(ej, "state_tag", ent.state_tag, false, "checkpoint.entity"); !st) return std::unexpected(st.error());
            cp.entities.push_back(std::move(ent));
        }
        trace.checkpoints.push_back(std::move(cp));
    }

    // Events
    const StrictJsonVal* evs_v = root.find("events");
    if (!evs_v || evs_v->kind != StrictJsonVal::Kind::Array) {
        return std::unexpected(make_error(ErrorCode::ValidationError, ".sttrace missing required array 'events'"));
    }
    if (evs_v->aval.size() > static_cast<size_t>(kMaxEventRingCapacity)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format(".sttrace events size {} exceeds cap {}", evs_v->aval.size(), kMaxEventRingCapacity)));
    }
    static constexpr std::array<std::string_view, 10> kEvKeys = {
        "seq", "fixed_tick", "category", "entity_id", "entity_name",
        "peer_entity_name", "world_pos", "value_f32", "state_tag", "detail"
    };
    trace.events.reserve(evs_v->aval.size());
    for (const StrictJsonVal& ej : evs_v->aval) {
        if (ej.kind != StrictJsonVal::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Event entry must be an object"));
        }
        if (auto st = check_allowed_keys(ej, kEvKeys, "event"); !st) return std::unexpected(st.error());
        GameplayEvent ev{};
        if (auto st = req_u64(ej, "seq", ev.seq, true, "event"); !st) return std::unexpected(st.error());
        if (auto st = req_u64(ej, "fixed_tick", ev.fixed_tick, true, "event"); !st) return std::unexpected(st.error());
        std::string cat_str;
        if (auto st = req_str(ej, "category", cat_str, true, "event"); !st) return std::unexpected(st.error());
        auto cat_opt = parse_gameplay_event_category(cat_str);
        if (!cat_opt.has_value()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Unknown gameplay event category: '" + cat_str + "'"));
        }
        ev.category = *cat_opt;
        if (auto st = req_u64(ej, "entity_id", ev.entity_id, false, "event"); !st) return std::unexpected(st.error());
        if (auto st = req_str(ej, "entity_name", ev.entity_name, false, "event"); !st) return std::unexpected(st.error());
        if (auto st = req_str(ej, "peer_entity_name", ev.peer_entity_name, false, "event"); !st) return std::unexpected(st.error());
        if (auto st = req_world_pos(ej, "world_pos", ev.world_pos, false, "event"); !st) return std::unexpected(st.error());
        if (auto st = req_f32_range(ej, "value_f32", -kMaxSafeTraceFloat, kMaxSafeTraceFloat, ev.value_f32, false, "event"); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = req_str(ej, "state_tag", ev.state_tag, false, "event"); !st) return std::unexpected(st.error());
        if (auto st = req_str(ej, "detail", ev.detail, false, "event"); !st) return std::unexpected(st.error());
        trace.events.push_back(std::move(ev));
    }

    if (auto vst = validate_gameplay_trace(trace); !vst) {
        return std::unexpected(vst.error());
    }
    return trace;
}

Result<GameplayTrace> load_gameplay_trace_file(const fs::path& path) {
    std::string text;
    if (auto st = read_file_bounded(path, kMaxTraceJsonBytes, text); !st) {
        return std::unexpected(st.error());
    }
    return parse_gameplay_trace_json(text);
}

// ============================================================================
// Entity Trace & Timeline Queries
// ============================================================================

Result<EntityTraceResult> query_entity_trace(const GameplayTrace& trace,
                                             const EntityTraceQuery& query) {
    if (query.entity_name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EntityTraceQuery requires non-empty entity_name"));
    }
    if (query.from_tick.has_value() && query.to_tick.has_value() && *query.from_tick > *query.to_tick) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "from_tick must be <= to_tick"));
    }
    if (query.max_results == 0u || query.max_results > kMaxEventRingCapacity) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "max_results out of range"));
    }

    EntityTraceResult res{};
    res.entity_name = query.entity_name;
    bool has_prev_pos = false;
    WorldCoord3 prev_pos{};

    for (const TickCheckpoint& cp : trace.checkpoints) {
        if (query.from_tick.has_value() && cp.tick < *query.from_tick) continue;
        if (query.to_tick.has_value() && cp.tick > *query.to_tick) continue;
        for (const EntityCheckpointSample& s : cp.entities) {
            if (s.entity_name != query.entity_name) continue;
            if (!res.found) {
                res.found = true;
                res.first_seen_tick = cp.tick;
                res.last_seen_tick = cp.tick;
            } else {
                res.first_seen_tick = std::min(res.first_seen_tick, cp.tick);
                res.last_seen_tick = std::max(res.last_seen_tick, cp.tick);
            }
            if (has_prev_pos) {
                res.total_distance_m += world_coord_distance(prev_pos, s.world_pos);
            }
            prev_pos = s.world_pos;
            has_prev_pos = true;

            const float spd = std::sqrt(s.velocity.x * s.velocity.x +
                                        s.velocity.y * s.velocity.y +
                                        s.velocity.z * s.velocity.z);
            res.max_speed_mps = std::max(res.max_speed_mps, spd);
            ++res.total_matching_samples;
            if (res.samples.size() < static_cast<size_t>(query.max_results)) {
                res.samples.push_back(EntityTimelinePoint{
                    cp.tick, cp.sim_time, s.world_pos, s.velocity, s.state_tag
                });
            }
        }
    }

    for (const GameplayEvent& ev : trace.events) {
        if (query.from_tick.has_value() && ev.fixed_tick < *query.from_tick) continue;
        if (query.to_tick.has_value() && ev.fixed_tick > *query.to_tick) continue;
        if (query.category.has_value() && ev.category != *query.category) continue;
        if (ev.entity_name != query.entity_name && ev.peer_entity_name != query.entity_name) continue;
        if (!res.found) {
            res.found = true;
            res.first_seen_tick = ev.fixed_tick;
            res.last_seen_tick = ev.fixed_tick;
        } else {
            res.first_seen_tick = std::min(res.first_seen_tick, ev.fixed_tick);
            res.last_seen_tick = std::max(res.last_seen_tick, ev.fixed_tick);
        }
        ++res.total_matching_events;
        if (res.events.size() < static_cast<size_t>(query.max_results)) {
            res.events.push_back(ev);
        }
    }

    return res;
}

JsonValue entity_trace_result_to_json(const EntityTraceResult& res) {
    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("entity", res.entity_name);
    out.set("found", res.found);
    out.set("first_seen_tick", res.first_seen_tick);
    out.set("last_seen_tick", res.last_seen_tick);
    out.set("total_distance_m", res.total_distance_m);
    out.set("max_speed_mps", static_cast<double>(res.max_speed_mps));
    out.set("total_matching_samples", res.total_matching_samples);
    out.set("total_matching_events", res.total_matching_events);
    out.set("sample_count", static_cast<uint64_t>(res.samples.size()));
    out.set("event_count", static_cast<uint64_t>(res.events.size()));

    JsonValue sarr = JsonValue::make_array();
    sarr.array_val.reserve(res.samples.size());
    for (const EntityTimelinePoint& p : res.samples) {
        JsonValue sj = JsonValue::make_object();
        sj.set("tick", p.tick);
        sj.set("sim_time", p.sim_time);
        JsonValue wp = JsonValue::make_array();
        wp.push_back(p.world_pos.x);
        wp.push_back(p.world_pos.y);
        wp.push_back(p.world_pos.z);
        sj.set("world_pos", std::move(wp));
        JsonValue vel = JsonValue::make_array();
        vel.push_back(static_cast<double>(p.velocity.x));
        vel.push_back(static_cast<double>(p.velocity.y));
        vel.push_back(static_cast<double>(p.velocity.z));
        sj.set("velocity", std::move(vel));
        sj.set("state_tag", p.state_tag);
        sarr.push_back(std::move(sj));
    }
    out.set("samples", std::move(sarr));

    JsonValue earr = JsonValue::make_array();
    earr.array_val.reserve(res.events.size());
    for (const GameplayEvent& ev : res.events) {
        earr.push_back(gameplay_event_to_json(ev));
    }
    out.set("events", std::move(earr));
    return out;
}

Result<TimelineQueryResult> query_timeline(const GameplayTrace& trace,
                                           const TimelineQuery& query) {
    if (query.from_tick.has_value() && query.to_tick.has_value() && *query.from_tick > *query.to_tick) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "from_tick must be <= to_tick"));
    }
    if (query.max_results == 0u || query.max_results > kMaxEventRingCapacity) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "max_results out of range"));
    }

    TimelineQueryResult res{};
    res.metadata = trace.meta;
    bool has_tick = false;
    std::array<uint64_t, kGameplayEventCategoryCount> cat_counts{};

    for (const GameplayEvent& ev : trace.events) {
        if (query.from_tick.has_value() && ev.fixed_tick < *query.from_tick) continue;
        if (query.to_tick.has_value() && ev.fixed_tick > *query.to_tick) continue;
        if (query.category.has_value() && ev.category != *query.category) continue;
        if (!query.entity_name.empty() &&
            ev.entity_name != query.entity_name &&
            ev.peer_entity_name != query.entity_name) {
            continue;
        }
        if (!query.state_tag_contains.empty() &&
            !contains_icase(ev.state_tag, query.state_tag_contains) &&
            !contains_icase(ev.detail, query.state_tag_contains)) {
            continue;
        }

        if (!has_tick) {
            res.first_tick = ev.fixed_tick;
            res.last_tick = ev.fixed_tick;
            has_tick = true;
        } else {
            res.first_tick = std::min(res.first_tick, ev.fixed_tick);
            res.last_tick = std::max(res.last_tick, ev.fixed_tick);
        }

        const size_t cidx = static_cast<size_t>(ev.category);
        if (cidx < cat_counts.size()) {
            ++cat_counts[cidx];
        }
        ++res.total_matching_events;
        if (res.events.size() < static_cast<size_t>(query.max_results)) {
            res.events.push_back(ev);
        }
    }

    for (const TickCheckpoint& cp : trace.checkpoints) {
        if (query.from_tick.has_value() && cp.tick < *query.from_tick) continue;
        if (query.to_tick.has_value() && cp.tick > *query.to_tick) continue;
        ++res.total_matching_checkpoints;
        if (query.include_checkpoints && res.checkpoints.size() < static_cast<size_t>(query.max_results)) {
            res.checkpoints.push_back(cp);
        }
    }

    for (size_t i = 0u; i < cat_counts.size(); ++i) {
        if (cat_counts[i] > 0ULL) {
            res.category_counts.emplace_back(
                std::string(gameplay_event_category_to_string(static_cast<GameplayEventCategory>(i))),
                cat_counts[i]);
        }
    }

    return res;
}

JsonValue timeline_query_result_to_json(const TimelineQueryResult& res) {
    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("metadata", gameplay_trace_metadata_to_json(res.metadata));
    out.set("total_matching_events", res.total_matching_events);
    out.set("returned_events", static_cast<uint64_t>(res.events.size()));
    out.set("total_matching_checkpoints", res.total_matching_checkpoints);
    out.set("first_tick", res.first_tick);
    out.set("last_tick", res.last_tick);

    JsonValue counts = JsonValue::make_object();
    for (const auto& [k, v] : res.category_counts) {
        counts.set(k, v);
    }
    out.set("category_counts", std::move(counts));

    JsonValue earr = JsonValue::make_array();
    earr.array_val.reserve(res.events.size());
    for (const GameplayEvent& ev : res.events) {
        earr.push_back(gameplay_event_to_json(ev));
    }
    out.set("events", std::move(earr));

    if (!res.checkpoints.empty()) {
        JsonValue carr = JsonValue::make_array();
        carr.array_val.reserve(res.checkpoints.size());
        for (const TickCheckpoint& cp : res.checkpoints) {
            carr.push_back(tick_checkpoint_to_json(cp));
        }
        out.set("checkpoints", std::move(carr));
    }
    return out;
}

// ============================================================================
// Automatic Expected-vs-Actual Divergence Diff
// ============================================================================

TraceDivergenceDiff diff_gameplay_traces(const GameplayTrace& expected,
                                         const GameplayTrace& actual,
                                         const TraceDiffOptions& opts) {
    TraceDivergenceDiff diff{};
    diff.expected_final_hash = expected.meta.final_state_hash;
    diff.actual_final_hash = actual.meta.final_state_hash;
    diff.expected_outcome = expected.meta.outcome_tag;
    diff.actual_outcome = actual.meta.outcome_tag;

    std::map<uint64_t, const TickCheckpoint*> exp_cps;
    std::map<uint64_t, const TickCheckpoint*> act_cps;
    std::map<uint64_t, std::vector<const GameplayEvent*>> exp_evs;
    std::map<uint64_t, std::vector<const GameplayEvent*>> act_evs;
    std::set<uint64_t> all_ticks;

    for (const TickCheckpoint& cp : expected.checkpoints) {
        exp_cps[cp.tick] = &cp;
        all_ticks.insert(cp.tick);
    }
    for (const TickCheckpoint& cp : actual.checkpoints) {
        act_cps[cp.tick] = &cp;
        all_ticks.insert(cp.tick);
    }
    for (const GameplayEvent& ev : expected.events) {
        exp_evs[ev.fixed_tick].push_back(&ev);
        all_ticks.insert(ev.fixed_tick);
    }
    for (const GameplayEvent& ev : actual.events) {
        act_evs[ev.fixed_tick].push_back(&ev);
        all_ticks.insert(ev.fixed_tick);
    }

    const uint32_t max_deltas = std::max(opts.max_deltas, 1u);
    std::vector<EventDivergence> all_event_divs;
    std::vector<EntityStateDelta> all_entity_deltas;

    for (const uint64_t tick : all_ticks) {
        bool tick_event_mismatch = false;
        bool tick_hash_mismatch = false;
        bool tick_entity_mismatch = false;
        bool tick_missing_cp = false;

        // 1. Compare causal events at `tick` (order-independent multiset matching, ignoring seq shifts!)
        const auto exp_ev_it = exp_evs.find(tick);
        const auto act_ev_it = act_evs.find(tick);
        const std::vector<const GameplayEvent*> empty_ev_vec;
        const auto& ee = (exp_ev_it != exp_evs.end()) ? exp_ev_it->second : empty_ev_vec;
        const auto& ae = (act_ev_it != act_evs.end()) ? act_ev_it->second : empty_ev_vec;

        if (!ee.empty() || !ae.empty()) {
            std::vector<bool> act_used(ae.size(), false);
            for (const GameplayEvent* pe : ee) {
                bool matched = false;
                for (size_t j = 0u; j < ae.size(); ++j) {
                    if (!act_used[j] && events_canonically_match(*pe, *ae[j], opts.pos_epsilon_m)) {
                        act_used[j] = true;
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    tick_event_mismatch = true;
                    ++diff.total_missing_events;
                    all_event_divs.push_back(EventDivergence{tick, true, *pe});
                }
            }
            for (size_t j = 0u; j < ae.size(); ++j) {
                if (!act_used[j]) {
                    tick_event_mismatch = true;
                    ++diff.total_extra_events;
                    all_event_divs.push_back(EventDivergence{tick, false, *ae[j]});
                }
            }
        }

        // 2. Compare checkpoints & entity snapshots at `tick`
        const auto exp_cp_it = exp_cps.find(tick);
        const auto act_cp_it = act_cps.find(tick);
        const TickCheckpoint* ecp = (exp_cp_it != exp_cps.end()) ? exp_cp_it->second : nullptr;
        const TickCheckpoint* acp = (act_cp_it != act_cps.end()) ? act_cp_it->second : nullptr;

        if (ecp && acp) {
            if (ecp->state_hash != acp->state_hash) {
                tick_hash_mismatch = true;
            }
            std::map<std::string, const EntityCheckpointSample*> e_ents;
            std::map<std::string, const EntityCheckpointSample*> a_ents;
            std::set<std::string> ent_names;
            for (const auto& e : ecp->entities) {
                e_ents[e.entity_name] = &e;
                ent_names.insert(e.entity_name);
            }
            for (const auto& a : acp->entities) {
                a_ents[a.entity_name] = &a;
                ent_names.insert(a.entity_name);
            }
            for (const std::string& ename : ent_names) {
                const auto eit = e_ents.find(ename);
                const auto ait = a_ents.find(ename);
                if (eit != e_ents.end() && ait == a_ents.end()) {
                    tick_entity_mismatch = true;
                    EntityStateDelta d{};
                    d.tick = tick;
                    d.entity_name = ename;
                    d.missing_in_actual = true;
                    d.expected_pos = eit->second->world_pos;
                    d.expected_vel = eit->second->velocity;
                    d.expected_state_tag = eit->second->state_tag;
                    all_entity_deltas.push_back(std::move(d));
                } else if (eit == e_ents.end() && ait != a_ents.end()) {
                    tick_entity_mismatch = true;
                    EntityStateDelta d{};
                    d.tick = tick;
                    d.entity_name = ename;
                    d.extra_in_actual = true;
                    d.actual_pos = ait->second->world_pos;
                    d.actual_vel = ait->second->velocity;
                    d.actual_state_tag = ait->second->state_tag;
                    all_entity_deltas.push_back(std::move(d));
                } else if (eit != e_ents.end() && ait != a_ents.end()) {
                    const double pdelta = world_coord_distance(eit->second->world_pos, ait->second->world_pos);
                    const float vdelta = float3_distance(eit->second->velocity, ait->second->velocity);
                    const bool tag_diff = (eit->second->state_tag != ait->second->state_tag);
                    if (pdelta > opts.pos_epsilon_m || vdelta > opts.vel_epsilon_mps || tag_diff) {
                        tick_entity_mismatch = true;
                        EntityStateDelta d{};
                        d.tick = tick;
                        d.entity_name = ename;
                        d.expected_pos = eit->second->world_pos;
                        d.actual_pos = ait->second->world_pos;
                        d.pos_delta_m = pdelta;
                        d.expected_vel = eit->second->velocity;
                        d.actual_vel = ait->second->velocity;
                        d.vel_delta_mps = vdelta;
                        d.expected_state_tag = eit->second->state_tag;
                        d.actual_state_tag = ait->second->state_tag;
                        all_entity_deltas.push_back(std::move(d));
                    }
                }
            }
            if (tick_hash_mismatch || tick_entity_mismatch) {
                ++diff.total_divergent_checkpoints;
            }
        } else if (ecp || acp) {
            tick_missing_cp = true;
            ++diff.total_divergent_checkpoints;
        }

        if ((tick_event_mismatch || tick_hash_mismatch || tick_entity_mismatch || tick_missing_cp) &&
            !diff.has_divergence) {
            diff.has_divergence = true;
            diff.identical = false;
            diff.first_divergent_tick = tick;
            diff.expected_state_hash = ecp ? ecp->state_hash : 0ULL;
            diff.actual_state_hash = acp ? acp->state_hash : 0ULL;
            if (tick_event_mismatch) {
                diff.divergence_kind = "event_mismatch";
            } else if (tick_entity_mismatch) {
                diff.divergence_kind = "entity_delta";
            } else if (tick_hash_mismatch) {
                diff.divergence_kind = "state_hash_mismatch";
            } else {
                diff.divergence_kind = "tick_count_mismatch";
            }
        }
    }

    // Check metadata outcome / final hash / tick count if per-tick entries didn't already diverge
    if (!diff.has_divergence) {
        if (expected.meta.final_state_hash != actual.meta.final_state_hash) {
            diff.has_divergence = true;
            diff.identical = false;
            diff.first_divergent_tick = std::min(expected.meta.total_ticks, actual.meta.total_ticks);
            diff.divergence_kind = "state_hash_mismatch";
            diff.expected_state_hash = expected.meta.final_state_hash;
            diff.actual_state_hash = actual.meta.final_state_hash;
        } else if (expected.meta.outcome_tag != actual.meta.outcome_tag ||
                   expected.meta.completed != actual.meta.completed) {
            diff.has_divergence = true;
            diff.identical = false;
            diff.first_divergent_tick = actual.meta.total_ticks;
            diff.divergence_kind = "outcome_mismatch";
        } else if (expected.meta.total_ticks != actual.meta.total_ticks) {
            diff.has_divergence = true;
            diff.identical = false;
            diff.first_divergent_tick = std::min(expected.meta.total_ticks, actual.meta.total_ticks);
            diff.divergence_kind = "tick_count_mismatch";
        }
    }

    // Filter / prioritize deltas & event divergences at and around `first_divergent_tick`
    if (diff.has_divergence) {
        const uint64_t lo = (diff.first_divergent_tick > opts.context_window_ticks)
            ? (diff.first_divergent_tick - opts.context_window_ticks) : 0ULL;
        const uint64_t hi = diff.first_divergent_tick + opts.context_window_ticks;

        // First collect deltas within context window around first_divergent_tick
        for (const EntityStateDelta& d : all_entity_deltas) {
            if (d.tick >= lo && d.tick <= hi && diff.entity_deltas.size() < max_deltas) {
                diff.entity_deltas.push_back(d);
            }
        }
        // If no entity delta fell inside the tight window, include earliest downstream deltas
        if (diff.entity_deltas.empty()) {
            for (const EntityStateDelta& d : all_entity_deltas) {
                if (diff.entity_deltas.size() >= max_deltas) break;
                diff.entity_deltas.push_back(d);
            }
        }

        // Prioritize events in [lo, hi], then remaining missing/extra events up to max_deltas
        for (const EventDivergence& ed : all_event_divs) {
            if (ed.tick >= lo && ed.tick <= hi && diff.event_divergences.size() < max_deltas) {
                diff.event_divergences.push_back(ed);
            }
        }
        for (const EventDivergence& ed : all_event_divs) {
            if (diff.event_divergences.size() >= max_deltas) break;
            if (ed.tick < lo || ed.tick > hi) {
                diff.event_divergences.push_back(ed);
            }
        }

        diff.summary = std::format(
            "Divergence ({}) first detected at tick {} (missing_events={}, extra_events={}, divergent_checkpoints={}, outcome expected='{}' actual='{}')",
            diff.divergence_kind,
            diff.first_divergent_tick,
            diff.total_missing_events,
            diff.total_extra_events,
            diff.total_divergent_checkpoints,
            diff.expected_outcome,
            diff.actual_outcome);
    } else {
        diff.summary = std::format(
            "Traces are identical across {} ticks (final_hash={})",
            actual.meta.total_ticks,
            format_hex_u64(actual.meta.final_state_hash));
    }

    return diff;
}

JsonValue trace_divergence_diff_to_json(const TraceDivergenceDiff& diff) {
    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("identical", diff.identical);
    out.set("has_divergence", diff.has_divergence);
    out.set("first_divergent_tick", diff.first_divergent_tick);
    out.set("divergence_kind", diff.divergence_kind);
    out.set("expected_state_hash", format_hex_u64(diff.expected_state_hash));
    out.set("actual_state_hash", format_hex_u64(diff.actual_state_hash));
    out.set("expected_final_hash", format_hex_u64(diff.expected_final_hash));
    out.set("actual_final_hash", format_hex_u64(diff.actual_final_hash));
    out.set("expected_outcome", diff.expected_outcome);
    out.set("actual_outcome", diff.actual_outcome);
    out.set("total_missing_events", diff.total_missing_events);
    out.set("total_extra_events", diff.total_extra_events);
    out.set("total_divergent_checkpoints", diff.total_divergent_checkpoints);
    out.set("summary", diff.summary);

    JsonValue ed_arr = JsonValue::make_array();
    ed_arr.array_val.reserve(diff.entity_deltas.size());
    for (const EntityStateDelta& d : diff.entity_deltas) {
        JsonValue dj = JsonValue::make_object();
        dj.set("tick", d.tick);
        dj.set("entity_name", d.entity_name);
        dj.set("missing_in_actual", d.missing_in_actual);
        dj.set("extra_in_actual", d.extra_in_actual);
        JsonValue ep = JsonValue::make_array();
        ep.push_back(d.expected_pos.x); ep.push_back(d.expected_pos.y); ep.push_back(d.expected_pos.z);
        dj.set("expected_pos", std::move(ep));
        JsonValue ap = JsonValue::make_array();
        ap.push_back(d.actual_pos.x); ap.push_back(d.actual_pos.y); ap.push_back(d.actual_pos.z);
        dj.set("actual_pos", std::move(ap));
        dj.set("pos_delta_m", d.pos_delta_m);
        JsonValue ev = JsonValue::make_array();
        ev.push_back(static_cast<double>(d.expected_vel.x));
        ev.push_back(static_cast<double>(d.expected_vel.y));
        ev.push_back(static_cast<double>(d.expected_vel.z));
        dj.set("expected_vel", std::move(ev));
        JsonValue av = JsonValue::make_array();
        av.push_back(static_cast<double>(d.actual_vel.x));
        av.push_back(static_cast<double>(d.actual_vel.y));
        av.push_back(static_cast<double>(d.actual_vel.z));
        dj.set("actual_vel", std::move(av));
        dj.set("vel_delta_mps", static_cast<double>(d.vel_delta_mps));
        dj.set("expected_state_tag", d.expected_state_tag);
        dj.set("actual_state_tag", d.actual_state_tag);
        ed_arr.push_back(std::move(dj));
    }
    out.set("entity_deltas", std::move(ed_arr));

    JsonValue ev_arr = JsonValue::make_array();
    ev_arr.array_val.reserve(diff.event_divergences.size());
    for (const EventDivergence& ed : diff.event_divergences) {
        JsonValue ej = JsonValue::make_object();
        ej.set("tick", ed.tick);
        ej.set("kind", ed.missing_in_actual ? "missing_in_actual" : "extra_in_actual");
        ej.set("missing_in_actual", ed.missing_in_actual);
        ej.set("event", gameplay_event_to_json(ed.event));
        ev_arr.push_back(std::move(ej));
    }
    out.set("event_divergences", std::move(ev_arr));
    return out;
}

// ============================================================================
// Automated Backward Root-Cause Failure Analyzer (`analyze_why_failed`)
// ============================================================================

CausalAnalysisResult analyze_why_failed(const GameplayTrace& actual,
                                        const GameplayTrace* optional_expected,
                                        const WhyFailedQuery& query) {
    CausalAnalysisResult res{};
    const uint32_t max_hyp = std::clamp(query.max_hypotheses, 1u, 32u);

    // 1. Locate failure anchor event / tick
    const GameplayEvent* failure_ev = nullptr;
    for (auto it = actual.events.rbegin(); it != actual.events.rend(); ++it) {
        if (query.failure_tick.has_value() && it->fixed_tick > *query.failure_tick) {
            continue;
        }
        const bool is_assert = (it->category == GameplayEventCategory::AssertionFailure);
        const bool matches_ent = query.target_entity.empty() ||
                                 it->entity_name == query.target_entity ||
                                 it->peer_entity_name == query.target_entity;
        const bool matches_tag = query.failure_tag.empty() ||
                                 contains_icase(it->state_tag, query.failure_tag) ||
                                 contains_icase(it->detail, query.failure_tag);
        if (is_assert && matches_ent && matches_tag) {
            failure_ev = &(*it);
            break;
        }
    }
    // Fallback: match any explicit failure_tag even if not AssertionFailure
    if (!failure_ev && !query.failure_tag.empty()) {
        for (auto it = actual.events.rbegin(); it != actual.events.rend(); ++it) {
            if (query.failure_tick.has_value() && it->fixed_tick > *query.failure_tick) continue;
            if (contains_icase(it->state_tag, query.failure_tag) ||
                contains_icase(it->detail, query.failure_tag)) {
                failure_ev = &(*it);
                break;
            }
        }
    }

    const bool outcome_failed =
        (!actual.meta.outcome_tag.empty() && looks_like_anomaly_tag(actual.meta.outcome_tag, {})) ||
        (!actual.meta.completed && optional_expected != nullptr && optional_expected->meta.completed);

    std::optional<TraceDivergenceDiff> baseline_diff;
    if (optional_expected != nullptr) {
        TraceDiffOptions dopts{};
        dopts.context_window_ticks = 64ULL;
        dopts.max_deltas = 512u;
        baseline_diff = diff_gameplay_traces(*optional_expected, actual, dopts);
        res.used_baseline_diff = true;
        if (baseline_diff->has_divergence) {
            res.first_divergent_tick = baseline_diff->first_divergent_tick;
        }
    }

    const bool has_baseline_div = (baseline_diff.has_value() && baseline_diff->has_divergence);
    if (!failure_ev && !outcome_failed && !has_baseline_div && !query.failure_tick.has_value()) {
        res.failure_detected = false;
        res.failure_summary = "No assertion failure, defeat outcome, or baseline divergence detected";
        return res;
    }

    res.failure_detected = true;
    if (query.failure_tick.has_value()) {
        res.failure_tick = *query.failure_tick;
    } else if (failure_ev) {
        res.failure_tick = failure_ev->fixed_tick;
    } else {
        res.failure_tick = actual.meta.total_ticks;
        if (res.failure_tick == 0ULL && !actual.events.empty()) {
            res.failure_tick = actual.events.back().fixed_tick;
        }
        if (has_baseline_div) {
            res.failure_tick = std::max(res.failure_tick, baseline_diff->first_divergent_tick);
        }
    }

    if (failure_ev) {
        res.failure_summary = std::format(
            "AssertionFailure '{}' on '{}' at tick {}: {}",
            failure_ev->state_tag,
            failure_ev->entity_name,
            failure_ev->fixed_tick,
            failure_ev->detail);
    } else if (outcome_failed) {
        res.failure_summary = std::format(
            "Session failed with outcome '{}' at tick {}",
            actual.meta.outcome_tag.empty() ? "incomplete" : actual.meta.outcome_tag,
            res.failure_tick);
    } else if (has_baseline_div) {
        res.failure_summary = baseline_diff->summary;
    } else {
        res.failure_summary = std::format("Failure analysis anchored at tick {}", res.failure_tick);
    }

    struct Candidate {
        RootCauseHypothesis h;
        uint32_t cat_prio = 10u;
    };
    std::vector<Candidate> candidates;
    std::set<uint64_t> chain_seqs;

    if (failure_ev) {
        chain_seqs.insert(failure_ev->seq);
    }

    // 2. Baseline-guided backward causal attribution (highest accuracy!)
    if (has_baseline_div) {
        const uint64_t t_div = baseline_diff->first_divergent_tick;

        // Collect all actual events around/after divergence leading into failure for evidence
        for (const GameplayEvent& ev : actual.events) {
            if (ev.fixed_tick >= t_div && ev.fixed_tick <= res.failure_tick) {
                if (ev.category == GameplayEventCategory::Input ||
                    ev.category == GameplayEventCategory::Trigger ||
                    ev.category == GameplayEventCategory::CombatHit ||
                    ev.category == GameplayEventCategory::MotionWarp ||
                    ev.category == GameplayEventCategory::Destruction ||
                    ev.category == GameplayEventCategory::SaveLoad ||
                    ev.category == GameplayEventCategory::AssertionFailure) {
                    chain_seqs.insert(ev.seq);
                }
            }
        }

        // Group/score every event divergence at or before failure_tick
        for (const EventDivergence& ed : baseline_diff->event_divergences) {
            if (ed.tick > res.failure_tick) continue;
            // Do not promote the terminal AssertionFailure itself over its upstream cause!
            if (!ed.missing_in_actual && ed.event.category == GameplayEventCategory::AssertionFailure) {
                continue;
            }

            const bool at_first_div = (ed.tick == t_div);
            const uint64_t lag = (ed.tick > t_div) ? (ed.tick - t_div) : 0ULL;
            float conf = 0.60f;
            std::string kind;

            if (ed.event.category == GameplayEventCategory::Input) {
                conf = at_first_div ? (ed.missing_in_actual ? 0.97f : 0.95f)
                                    : std::max(0.55f, 0.80f - 0.004f * static_cast<float>(lag));
                kind = ed.missing_in_actual ? "missed_input" : "unexpected_input";
            } else if (ed.event.category == GameplayEventCategory::Trigger) {
                conf = at_first_div ? 0.92f : std::max(0.52f, 0.76f - 0.003f * static_cast<float>(lag));
                kind = ed.missing_in_actual ? "missed_trigger" : "unexpected_trigger";
            } else if (ed.event.category == GameplayEventCategory::CombatHit) {
                conf = at_first_div ? 0.91f : std::max(0.50f, 0.74f - 0.003f * static_cast<float>(lag));
                kind = ed.missing_in_actual ? "missed_combat_hit" : "unexpected_combat_hit";
            } else if (ed.event.category == GameplayEventCategory::MotionWarp ||
                       ed.event.category == GameplayEventCategory::Destruction ||
                       ed.event.category == GameplayEventCategory::SaveLoad ||
                       ed.event.category == GameplayEventCategory::NetworkSnapshot) {
                conf = at_first_div ? 0.89f : std::max(0.48f, 0.70f - 0.003f * static_cast<float>(lag));
                kind = ed.missing_in_actual ? "missed_event" : "unexpected_event";
            } else {
                conf = at_first_div ? 0.83f : std::max(0.40f, 0.62f - 0.003f * static_cast<float>(lag));
                kind = ed.missing_in_actual ? "missed_event" : "unexpected_event";
            }

            if (!query.target_entity.empty() &&
                (ed.event.entity_name == query.target_entity || ed.event.peer_entity_name == query.target_entity)) {
                conf = std::min(0.99f, conf + 0.015f);
            }

            RootCauseHypothesis h{};
            h.tick = ed.tick;
            h.category = ed.event.category;
            h.entity_name = ed.event.entity_name;
            h.confidence = conf;
            h.kind = kind;
            const std::string_view verb = ed.missing_in_actual ? "Missing" : "Unexpected extra";
            const std::string_view role = at_first_div ? "first divergent tick" : "cascading downstream divergence";
            h.summary = std::format(
                "{} {} event '{}' on '{}' at tick {} ({}), leading to {}",
                verb,
                gameplay_event_category_to_string(ed.event.category),
                ed.event.state_tag.empty() ? ed.event.detail : ed.event.state_tag,
                ed.event.entity_name.empty() ? std::string("world") : ed.event.entity_name,
                ed.tick,
                role,
                failure_ev ? failure_ev->state_tag : (actual.meta.outcome_tag.empty() ? std::string("divergence") : actual.meta.outcome_tag));

            if (ed.missing_in_actual) {
                h.expected_event_seqs.push_back(ed.event.seq);
            } else {
                h.evidence_event_seqs.push_back(ed.event.seq);
                chain_seqs.insert(ed.event.seq);
            }
            if (failure_ev &&
                std::find(h.evidence_event_seqs.begin(), h.evidence_event_seqs.end(), failure_ev->seq) ==
                    h.evidence_event_seqs.end()) {
                h.evidence_event_seqs.push_back(failure_ev->seq);
            }

            candidates.push_back(Candidate{std::move(h), category_root_priority(ed.event.category)});
        }

        // Also include state-hash / entity-pose divergence at `t_div`
        if (!baseline_diff->entity_deltas.empty()) {
            const EntityStateDelta& first_d = baseline_diff->entity_deltas.front();
            if (first_d.tick <= res.failure_tick) {
                const bool at_first_div = (first_d.tick == t_div);
                RootCauseHypothesis h{};
                h.tick = first_d.tick;
                h.category = GameplayEventCategory::PhysicsContact;
                h.entity_name = first_d.entity_name;
                h.confidence = at_first_div ? 0.81f : 0.58f;
                h.kind = "entity_state_divergence";
                h.summary = std::format(
                    "Entity '{}' diverged at tick {} (pos_delta={:.4f}m, vel_delta={:.4f}m/s, tag expected='{}' actual='{}')",
                    first_d.entity_name,
                    first_d.tick,
                    first_d.pos_delta_m,
                    static_cast<double>(first_d.vel_delta_mps),
                    first_d.expected_state_tag,
                    first_d.actual_state_tag);
                if (failure_ev) {
                    h.evidence_event_seqs.push_back(failure_ev->seq);
                }
                candidates.push_back(Candidate{std::move(h), 8u});
            }
        }
        if (candidates.empty()) {
            RootCauseHypothesis h{};
            h.tick = t_div;
            h.category = GameplayEventCategory::Custom;
            h.entity_name = query.target_entity.empty() ? std::string("world") : query.target_entity;
            h.confidence = 0.80f;
            h.kind = (baseline_diff->divergence_kind == "tick_count_mismatch")
                ? std::string("early_termination_divergence")
                : std::string("state_hash_divergence");
            h.summary = baseline_diff->summary;
            if (failure_ev) {
                h.evidence_event_seqs.push_back(failure_ev->seq);
            }
            candidates.push_back(Candidate{std::move(h), 10u});
        }
    }

    // 3. Standalone backward causal walk on `actual.events` (always adds local evidence when no baseline)
    if (!has_baseline_div) {
        const std::string focus_entity = !query.target_entity.empty()
            ? query.target_entity
            : (failure_ev ? failure_ev->entity_name : std::string{});

        // Walk backward from failure_tick collecting causally relevant preceding events
        for (auto it = actual.events.rbegin(); it != actual.events.rend(); ++it) {
            const GameplayEvent& ev = *it;
            if (ev.fixed_tick > res.failure_tick) continue;
            if (failure_ev && ev.seq == failure_ev->seq) continue;

            const uint64_t dist = res.failure_tick - ev.fixed_tick;
            const bool entity_related = focus_entity.empty() ||
                                        ev.entity_name == focus_entity ||
                                        ev.peer_entity_name == focus_entity;
            const bool anomaly = looks_like_anomaly_tag(ev.state_tag, ev.detail);

            float score = 0.0f;
            std::string kind = "preceding_event";
            if (ev.category == GameplayEventCategory::AssertionFailure) {
                score = 0.90f;
                kind = "prior_assertion_failure";
            } else if (anomaly) {
                score = 0.86f;
                kind = "preceding_anomaly";
            } else if (ev.category == GameplayEventCategory::Input) {
                score = entity_related ? 0.78f : 0.68f;
                kind = "preceding_input";
            } else if (ev.category == GameplayEventCategory::Trigger ||
                       ev.category == GameplayEventCategory::CombatHit ||
                       ev.category == GameplayEventCategory::MotionWarp ||
                       ev.category == GameplayEventCategory::Destruction ||
                       ev.category == GameplayEventCategory::SaveLoad) {
                score = entity_related ? 0.74f : 0.58f;
                kind = "preceding_causal_event";
            } else if (entity_related && dist <= 30ULL) {
                score = 0.55f;
                kind = "preceding_state_change";
            }

            if (score <= 0.0f) continue;
            // Gentle recency boost without overshadowing explicit anomalies
            const float recency_penalty = std::min(0.20f, static_cast<float>(dist) * 0.0015f);
            score = std::clamp(score - recency_penalty, 0.25f, 0.95f);

            chain_seqs.insert(ev.seq);
            RootCauseHypothesis h{};
            h.tick = ev.fixed_tick;
            h.category = ev.category;
            h.entity_name = ev.entity_name;
            h.confidence = score;
            h.kind = kind;
            h.summary = std::format(
                "Preceding {} event '{}' on '{}' at tick {} ({} ticks before failure): {}",
                gameplay_event_category_to_string(ev.category),
                ev.state_tag,
                ev.entity_name.empty() ? std::string("world") : ev.entity_name,
                ev.fixed_tick,
                dist,
                ev.detail.empty() ? ev.state_tag : ev.detail);
            h.evidence_event_seqs.push_back(ev.seq);
            if (failure_ev) {
                h.evidence_event_seqs.push_back(failure_ev->seq);
            }
            candidates.push_back(Candidate{std::move(h), category_root_priority(ev.category)});
        }
    }

    // Always include terminal AssertionFailure as lowest-ranked symptom if present
    if (failure_ev) {
        RootCauseHypothesis term{};
        term.tick = failure_ev->fixed_tick;
        term.category = GameplayEventCategory::AssertionFailure;
        term.entity_name = failure_ev->entity_name;
        term.confidence = candidates.empty() ? 0.75f : 0.35f;
        term.kind = "assertion_failure";
        term.summary = std::format(
            "Terminal AssertionFailure '{}' on '{}' at tick {}: {}",
            failure_ev->state_tag,
            failure_ev->entity_name.empty() ? std::string("world") : failure_ev->entity_name,
            failure_ev->fixed_tick,
            failure_ev->detail);
        term.evidence_event_seqs.push_back(failure_ev->seq);
        candidates.push_back(Candidate{std::move(term), category_root_priority(GameplayEventCategory::AssertionFailure)});
    }

    // Deterministic sort: highest confidence first, then earliest tick, then category root priority
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (std::abs(a.h.confidence - b.h.confidence) > 1e-5f) {
            return a.h.confidence > b.h.confidence;
        }
        if (a.h.tick != b.h.tick) return a.h.tick < b.h.tick;
        if (a.cat_prio != b.cat_prio) return a.cat_prio < b.cat_prio;
        if (a.h.entity_name != b.h.entity_name) return a.h.entity_name < b.h.entity_name;
        return a.h.summary < b.h.summary;
    });

    // Deduplicate identical (tick, category, entity_name, kind) and rank 1..N
    std::set<std::tuple<uint64_t, uint8_t, std::string, std::string>> seen_keys;
    uint32_t next_rank = 1u;
    for (Candidate& c : candidates) {
        if (res.hypotheses.size() >= static_cast<size_t>(max_hyp)) break;
        const auto key = std::make_tuple(
            c.h.tick, static_cast<uint8_t>(c.h.category), c.h.entity_name, c.h.kind);
        if (!seen_keys.insert(key).second) continue;
        c.h.rank = next_rank++;
        res.hypotheses.push_back(std::move(c.h));
    }

    res.causal_chain_event_seqs.assign(chain_seqs.begin(), chain_seqs.end());
    return res;
}

JsonValue causal_analysis_to_json(const CausalAnalysisResult& analysis) {
    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("failure_detected", analysis.failure_detected);
    out.set("failure_tick", analysis.failure_tick);
    out.set("failure_summary", analysis.failure_summary);
    out.set("used_baseline_diff", analysis.used_baseline_diff);
    if (analysis.first_divergent_tick.has_value()) {
        out.set("first_divergent_tick", *analysis.first_divergent_tick);
    } else {
        out.set("first_divergent_tick", JsonValue::make_null());
    }
    JsonValue chain = JsonValue::make_array();
    for (uint64_t s : analysis.causal_chain_event_seqs) {
        chain.push_back(s);
    }
    out.set("causal_chain_event_seqs", std::move(chain));

    JsonValue hyps = JsonValue::make_array();
    hyps.array_val.reserve(analysis.hypotheses.size());
    for (const RootCauseHypothesis& h : analysis.hypotheses) {
        JsonValue hj = JsonValue::make_object();
        hj.set("rank", h.rank);
        hj.set("tick", h.tick);
        hj.set("category", std::string(gameplay_event_category_to_string(h.category)));
        hj.set("entity_name", h.entity_name);
        hj.set("confidence", static_cast<double>(h.confidence));
        hj.set("kind", h.kind);
        hj.set("summary", h.summary);
        JsonValue es = JsonValue::make_array();
        for (uint64_t s : h.evidence_event_seqs) es.push_back(s);
        hj.set("evidence_event_seqs", std::move(es));
        JsonValue exp_s = JsonValue::make_array();
        for (uint64_t s : h.expected_event_seqs) exp_s.push_back(s);
        hj.set("expected_event_seqs", std::move(exp_s));
        hyps.push_back(std::move(hj));
    }
    out.set("hypotheses", std::move(hyps));
    return out;
}

// ============================================================================
// Minimal Deterministic Repro Bundle Exporter
// ============================================================================

Status validate_repro_output_dir(const fs::path& out_dir) {
    if (out_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Repro bundle out_dir is empty"));
    }
    const std::string raw = out_dir.string();
    if (has_control_chars(raw)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Repro bundle out_dir contains control chars"));
    }

#if !defined(_WIN32)
    // On POSIX, reject Windows-style backslashes and colons (prevents a\..\b and C:evil bypasses).
    if (raw.find('\\') != std::string::npos || raw.find(':') != std::string::npos) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Disallowed '\\' or ':' in repro bundle out_dir: " + raw));
    }
#else
    // On Windows, reject UNC prefixes, drive-relative paths (e.g. C:foo), and embedded colons (ADS).
    if (raw.starts_with("\\\\") || raw.starts_with("//")) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "UNC path forbidden in repro bundle out_dir: " + raw));
    }
    const size_t first_colon = raw.find(':');
    if (first_colon != std::string::npos) {
        const bool valid_drive = (first_colon == 1u) &&
            std::isalpha(static_cast<unsigned char>(raw[0])) &&
            raw.size() >= 3u && (raw[2] == '\\' || raw[2] == '/');
        if (!valid_drive || raw.find(':', first_colon + 1u) != std::string::npos) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Invalid drive/colon syntax in repro bundle out_dir: " + raw));
        }
    }
#endif

    // Reject '..' across BOTH '/' and '\' delimiters on all platforms.
    {
        size_t pos = 0u;
        while (pos < raw.size()) {
            const size_t sep = raw.find_first_of("/\\", pos);
            const std::string_view seg = (sep == std::string::npos)
                ? std::string_view(raw).substr(pos)
                : std::string_view(raw).substr(pos, sep - pos);
            if (seg == "..") {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Path traversal ('..') forbidden in repro bundle out_dir: " + raw));
            }
            if (sep == std::string::npos) break;
            pos = sep + 1u;
        }
    }

    // Walk EVERY prefix component from root (or CWD for relative paths) down to normalized `out_dir`,
    // rejecting ANY symlink component (including deep ancestors, trailing slashes, and `/.`),
    // while allowing Apple OS root symlinks (/var, /tmp, /etc).
    std::error_code ec;
    const fs::path norm = out_dir.lexically_normal();
    fs::path clean = norm;
    while (clean.filename().empty() && clean.has_parent_path() && clean != clean.root_path()) {
        clean = clean.parent_path();
    }
    if (clean.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Repro bundle out_dir normalizes to empty"));
    }

    fs::path prefix;
    for (const fs::path& part : clean) {
        if (part.empty() || part == ".") continue;
        prefix /= part;
        const fs::file_status st = fs::symlink_status(prefix, ec);
        if (!ec && fs::exists(st)) {
            if (fs::is_symlink(st) && !is_apple_os_root_symlink(prefix)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Symlink component forbidden in repro bundle out_dir: " + prefix.string()));
            }
        }
    }

    const fs::file_status self_st = fs::symlink_status(clean, ec);
    if (!ec && fs::exists(self_st)) {
        if (fs::is_symlink(self_st)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Symlink forbidden for repro bundle out_dir: " + raw));
        }
        if (!fs::is_directory(self_st)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Repro bundle out_dir exists and is not a directory: " + raw));
        }
    }
    return {};
}

Status validate_repro_relative_filename(std::string_view rel_name) {
    if (rel_name.empty() || rel_name.size() > kMaxBundleNameBytes) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Repro relative filename is empty or exceeds max length"));
    }
    if (has_control_chars(rel_name)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Repro relative filename contains control characters"));
    }
    if (rel_name.front() == '/' || rel_name.front() == '\\' ||
        rel_name.back() == '/' || rel_name.back() == '\\') {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Repro relative filename must not start or end with a path separator"));
    }
    if (rel_name.find('\\') != std::string_view::npos ||
        rel_name.find(':') != std::string_view::npos) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Repro relative filename must not contain '\\' or ':'"));
    }
    // Validate each slash-separated segment strictly
    size_t start = 0u;
    while (start < rel_name.size()) {
        const size_t slash = rel_name.find('/', start);
        const std::string_view seg = (slash == std::string_view::npos)
            ? rel_name.substr(start)
            : rel_name.substr(start, slash - start);
        if (seg.empty() || seg == "." || seg == "..") {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid path segment in repro relative filename: '" + std::string(rel_name) + "'"));
        }
        for (unsigned char c : seg) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
            if (!ok) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Disallowed character in repro relative filename: '" + std::string(rel_name) + "'"));
            }
        }
        if (slash == std::string_view::npos) break;
        start = slash + 1u;
    }
    return {};
}

Result<ReproBundleResult> export_repro_bundle(const ReproBundleRequest& req) {
    if (req.actual_trace == nullptr) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "export_repro_bundle requires actual_trace"));
    }
    if (auto vst = validate_gameplay_trace(*req.actual_trace); !vst) {
        return std::unexpected(vst.error());
    }
    if (req.expected_trace != nullptr) {
        if (auto vst = validate_gameplay_trace(*req.expected_trace); !vst) {
            return std::unexpected(vst.error());
        }
    }
    if (auto dst = validate_repro_output_dir(req.out_dir); !dst) {
        return std::unexpected(dst.error());
    }
    const std::string bundle_name = req.bundle_name.empty() ? std::string("repro_bundle") : req.bundle_name;
    if (auto nst = validate_repro_relative_filename(bundle_name); !nst || bundle_name.find('/') != std::string::npos) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Invalid repro bundle_name: '" + bundle_name + "'"));
    }
    if (req.extra_files.size() > kMaxBundleExtraFiles) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Too many extra_files in repro bundle request"));
    }
    std::unordered_set<std::string> seen_extra_lower;
    for (const auto& [rel, content] : req.extra_files) {
        if (auto fst = validate_repro_relative_filename(rel); !fst) {
            return std::unexpected(fst.error());
        }
        const std::string lower_rel = to_lower_ascii(rel);
        if (is_reserved_repro_filename(lower_rel)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Extra file collides with reserved repro bundle filename: " + rel));
        }
        if (!seen_extra_lower.insert(lower_rel).second) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Duplicate extra file in repro bundle request: " + rel));
        }
        if (content.size() > kMaxBundleFileBytes) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Extra file exceeds bundle file size limit: " + rel));
        }
    }

    // Pre-read optional scene / replay source files before writing anything
    std::optional<std::string> scene_bytes;
    if (req.scene_stscene_text.has_value()) {
        if (req.scene_stscene_text->size() > kMaxBundleFileBytes) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Inline scene text exceeds bundle size limit"));
        }
        scene_bytes = *req.scene_stscene_text;
    } else if (!req.scene_file_path.empty()) {
        std::string buf;
        if (auto st = read_file_bounded(req.scene_file_path, kMaxBundleFileBytes, buf); !st) {
            return std::unexpected(st.error());
        }
        scene_bytes = std::move(buf);
    }

    std::optional<std::vector<uint8_t>> replay_bytes;
    if (req.replay_data.has_value()) {
        auto sres = serialize_replay_bytes(*req.replay_data);
        if (!sres) return std::unexpected(sres.error());
        replay_bytes = std::move(*sres);
    } else if (!req.replay_file_path.empty()) {
        std::string buf;
        if (auto st = read_file_bounded(req.replay_file_path, kMaxBundleFileBytes, buf); !st) {
            return std::unexpected(st.error());
        }
        replay_bytes = std::vector<uint8_t>(buf.begin(), buf.end());
    }

    // Create out_dir and verify canonical root (zero symlink escape!)
    std::error_code ec;
    fs::create_directories(req.out_dir, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed creating repro bundle directory: " + ec.message()));
    }
    const fs::file_status root_st = fs::symlink_status(req.out_dir, ec);
    if (ec || fs::is_symlink(root_st) || !fs::is_directory(root_st)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Repro bundle directory is invalid or a symlink"));
    }
    const fs::path canon_root = fs::canonical(req.out_dir, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed canonicalizing repro bundle directory: " + ec.message()));
    }

    ReproBundleResult result{};
    result.actual_final_state_hash = req.actual_trace->meta.final_state_hash;

    auto write_bundle_bytes = [&](std::string_view rel_name,
                                  std::span<const uint8_t> bytes) -> Status {
        if (auto fst = validate_repro_relative_filename(rel_name); !fst) {
            return fst;
        }
        // Walk every relative segment BEFORE creating any directories or files (zero symlink mkdir escape!).
        const fs::path rel_p(rel_name);
        std::vector<fs::path> segs;
        for (const fs::path& seg : rel_p) {
            if (!seg.empty()) segs.push_back(seg);
        }
        if (segs.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty repro relative path"));
        }
        fs::path cur = canon_root;
        for (size_t si = 0u; si + 1u < segs.size(); ++si) {
            cur /= segs[si];
            const fs::file_status seg_st = fs::symlink_status(cur, ec);
            if (!ec && fs::exists(seg_st)) {
                if (fs::is_symlink(seg_st)) {
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument,
                        "Symlink directory forbidden inside repro bundle: " + cur.string()));
                }
                if (!fs::is_directory(seg_st)) {
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument,
                        "Non-directory path component inside repro bundle: " + cur.string()));
                }
            } else {
                fs::create_directory(cur, ec);
                if (ec) {
                    return std::unexpected(make_error(ErrorCode::IoError, "Failed creating bundle subdirectory"));
                }
            }
        }
        const fs::path target = cur / segs.back();
        const fs::path parent_canon = fs::canonical(cur, ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed canonicalizing bundle file parent"));
        }
        const std::string root_str = canon_root.generic_string();
        const std::string parent_str = parent_canon.generic_string();
        if (parent_str != root_str && !parent_str.starts_with(root_str + "/")) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Symlink escape detected in repro bundle output path"));
        }
        const fs::file_status tgt_st = fs::symlink_status(target, ec);
        if (!ec && fs::is_symlink(tgt_st)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Refusing to overwrite symlink inside repro bundle: " + std::string(rel_name)));
        }
        const std::string_view payload_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (auto wst = core::os_write_file_atomic_durable(target, payload_view, "repro"); !wst) {
            return wst;
        }
        result.relative_files.emplace_back(rel_name);
        result.total_bytes_written += static_cast<uint64_t>(bytes.size());
        return {};
    };

    auto write_bundle_text = [&](std::string_view rel_name, std::string_view text) -> Status {
        return write_bundle_bytes(
            rel_name,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
    };

    // 1. actual_trace.sttrace
    if (auto st = write_bundle_text("actual_trace.sttrace",
                                    serialize_gameplay_trace_json(*req.actual_trace, true)); !st) {
        return std::unexpected(st.error());
    }

    // 2. expected_trace.sttrace (optional)
    if (req.expected_trace != nullptr) {
        if (auto st = write_bundle_text("expected_trace.sttrace",
                                        serialize_gameplay_trace_json(*req.expected_trace, true)); !st) {
            return std::unexpected(st.error());
        }
    }

    // 3. scene.stscene (optional)
    bool has_scene_file = false;
    if (scene_bytes.has_value()) {
        if (auto st = write_bundle_text("scene.stscene", *scene_bytes); !st) {
            return std::unexpected(st.error());
        }
        has_scene_file = true;
    }

    // 4. input_replay.strep (optional)
    bool has_replay_file = false;
    if (replay_bytes.has_value()) {
        if (auto st = write_bundle_bytes("input_replay.strep", *replay_bytes); !st) {
            return std::unexpected(st.error());
        }
        has_replay_file = true;
    }

    // 5. divergence_diff.json (always when expected_trace or explicit diff is provided)
    std::optional<TraceDivergenceDiff> owned_diff;
    const TraceDivergenceDiff* active_diff = req.diff;
    if (active_diff == nullptr && req.expected_trace != nullptr) {
        owned_diff = diff_gameplay_traces(*req.expected_trace, *req.actual_trace);
        active_diff = &(*owned_diff);
    }
    bool has_diff_file = false;
    if (active_diff != nullptr) {
        if (active_diff->has_divergence) {
            result.first_divergent_tick = active_diff->first_divergent_tick;
        }
        const std::string diff_json = scene::dump_json(trace_divergence_diff_to_json(*active_diff), 2);
        if (auto st = write_bundle_text("divergence_diff.json", diff_json); !st) {
            return std::unexpected(st.error());
        }
        has_diff_file = true;
    }

    // 6. causal_analysis.json (always written)
    std::optional<CausalAnalysisResult> owned_analysis;
    const CausalAnalysisResult* active_analysis = req.analysis;
    if (active_analysis == nullptr) {
        owned_analysis = analyze_why_failed(*req.actual_trace, req.expected_trace, req.analysis_query);
        active_analysis = &(*owned_analysis);
    }
    if (!result.first_divergent_tick.has_value() && active_analysis->first_divergent_tick.has_value()) {
        result.first_divergent_tick = active_analysis->first_divergent_tick;
    }
    if (!active_analysis->hypotheses.empty()) {
        result.top_root_cause_summary = active_analysis->hypotheses.front().summary;
    }
    {
        const std::string analysis_json = scene::dump_json(causal_analysis_to_json(*active_analysis), 2);
        if (auto st = write_bundle_text("causal_analysis.json", analysis_json); !st) {
            return std::unexpected(st.error());
        }
    }

    // 7. Extra relative files
    for (const auto& [rel, content] : req.extra_files) {
        if (auto st = write_bundle_text(rel, content); !st) {
            return std::unexpected(st.error());
        }
    }

    // 8. repro_manifest.json (STRICTLY relative filenames ONLY — ZERO host absolute paths!)
    JsonValue manifest = JsonValue::make_object();
    manifest.set("schema_version", kGameplayTraceSchemaVersion);
    manifest.set("bundle_name", bundle_name);
    manifest.set("session_name", req.actual_trace->meta.session_name);
    manifest.set("scene_name", req.actual_trace->meta.scene_name);
    manifest.set("scene_hash", format_hex_u64(req.actual_trace->meta.scene_hash));
    manifest.set("rng_seed", format_hex_u64(req.actual_trace->meta.rng_seed));
    manifest.set("fixed_dt", req.actual_trace->meta.fixed_dt);
    manifest.set("total_ticks", req.actual_trace->meta.total_ticks);
    manifest.set("actual_final_state_hash", format_hex_u64(req.actual_trace->meta.final_state_hash));
    if (req.expected_trace != nullptr) {
        manifest.set("expected_final_state_hash", format_hex_u64(req.expected_trace->meta.final_state_hash));
    }
    if (result.first_divergent_tick.has_value()) {
        manifest.set("first_divergent_tick", *result.first_divergent_tick);
    } else {
        manifest.set("first_divergent_tick", JsonValue::make_null());
    }
    manifest.set("outcome_tag", req.actual_trace->meta.outcome_tag);
    manifest.set("top_root_cause", result.top_root_cause_summary);

    JsonValue files_obj = JsonValue::make_object();
    files_obj.set("actual_trace", "actual_trace.sttrace");
    if (req.expected_trace != nullptr) files_obj.set("expected_trace", "expected_trace.sttrace");
    if (has_scene_file) files_obj.set("scene", "scene.stscene");
    if (has_replay_file) files_obj.set("input_replay", "input_replay.strep");
    if (has_diff_file) files_obj.set("divergence_diff", "divergence_diff.json");
    files_obj.set("causal_analysis", "causal_analysis.json");
    manifest.set("files", std::move(files_obj));

    JsonValue all_files_arr = JsonValue::make_array();
    for (const std::string& rf : result.relative_files) {
        all_files_arr.push_back(rf);
    }
    all_files_arr.push_back("repro_manifest.json");
    manifest.set("relative_files", std::move(all_files_arr));

    // Relative-only deterministic repro CLI command
    std::string repro_cmd = "stratum debug-trace --trace actual_trace.sttrace";
    if (req.expected_trace != nullptr) {
        repro_cmd += " --baseline expected_trace.sttrace --diff";
    }
    repro_cmd += " --why-failed --json";
    manifest.set("repro_command", repro_cmd);

    const std::string manifest_text = scene::dump_json(manifest, 2);
    if (auto st = write_bundle_text("repro_manifest.json", manifest_text); !st) {
        return std::unexpected(st.error());
    }
    result.manifest_path = canon_root / "repro_manifest.json";
    return result;
}

} // namespace stratum::runtime
