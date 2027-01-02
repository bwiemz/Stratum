#include "stratum/core/perf_budget.hpp"

#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

namespace stratum::core {

namespace {

// ============================================================================
// String & Case Helpers
// ============================================================================

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        unsigned char c = static_cast<unsigned char>(ch);
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<unsigned char>(c + ('a' - 'A'));
        }
        out.push_back(static_cast<char>(c));
    }
    return out;
}

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return true;
}

bool contains_icase_ascii(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (needle.size() > haystack.size()) return false;
    const size_t limit = haystack.size() - needle.size();
    for (size_t i = 0; i <= limit; ++i) {
        bool ok = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            unsigned char ca = static_cast<unsigned char>(haystack[i + j]);
            unsigned char cb = static_cast<unsigned char>(needle[j]);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
            if (ca != cb) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

// ============================================================================
// Self-Contained Strict RFC 8259 JSON DOM & Parser (0 stratum_scene deps)
// ============================================================================

struct MiniJson {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_val = false;
    double number_val = 0.0;
    std::string string_val;
    std::vector<MiniJson> array_val;
    std::vector<std::string> object_keys;
    std::vector<MiniJson> object_vals;

    MiniJson() = default;
    ~MiniJson();
    MiniJson(const MiniJson&);
    MiniJson(MiniJson&&) noexcept;
    MiniJson& operator=(const MiniJson&);
    MiniJson& operator=(MiniJson&&) noexcept;

    [[nodiscard]] bool is_null() const noexcept { return kind == Kind::Null; }
    [[nodiscard]] bool is_bool() const noexcept { return kind == Kind::Bool; }
    [[nodiscard]] bool is_number() const noexcept { return kind == Kind::Number; }
    [[nodiscard]] bool is_string() const noexcept { return kind == Kind::String; }
    [[nodiscard]] bool is_array() const noexcept { return kind == Kind::Array; }
    [[nodiscard]] bool is_object() const noexcept { return kind == Kind::Object; }

    [[nodiscard]] const MiniJson* find(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (size_t i = 0u; i < object_keys.size(); ++i) {
            if (object_keys[i] == key) return &object_vals[i];
        }
        return nullptr;
    }
};

MiniJson::~MiniJson() = default;
MiniJson::MiniJson(const MiniJson&) = default;
MiniJson::MiniJson(MiniJson&&) noexcept = default;
MiniJson& MiniJson::operator=(const MiniJson&) = default;
MiniJson& MiniJson::operator=(MiniJson&&) noexcept = default;

class StrictJsonParser {
public:
    explicit StrictJsonParser(std::string_view input) noexcept : src_(input) {}

    [[nodiscard]] Result<MiniJson> parse() {
        skip_ws();
        auto val = parse_value(0u);
        if (!val) return std::unexpected(val.error());
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Unexpected trailing characters in JSON at byte " + std::to_string(pos_)));
        }
        return val;
    }

private:
    static constexpr uint32_t kMaxDepth = 64u;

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

    [[nodiscard]] Result<MiniJson> parse_value(uint32_t depth) {
        if (depth > kMaxDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "JSON nesting exceeds maximum depth"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of JSON input"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1u);
        if (c == '[') return parse_array(depth + 1u);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            MiniJson out;
            out.kind = MiniJson::Kind::String;
            out.string_val = std::move(*s);
            return out;
        }
        if (c == 't') return parse_literal("true", true, false);
        if (c == 'f') return parse_literal("false", false, false);
        if (c == 'n') return parse_literal("null", false, true);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Unexpected character in JSON at byte " + std::to_string(pos_)));
    }

    [[nodiscard]] Result<MiniJson> parse_literal(std::string_view lit, bool bval, bool is_null_lit) {
        if (src_.substr(pos_, lit.size()) != lit) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Invalid JSON literal at byte " + std::to_string(pos_)));
        }
        pos_ += lit.size();
        MiniJson out;
        if (is_null_lit) {
            out.kind = MiniJson::Kind::Null;
        } else {
            out.kind = MiniJson::Kind::Bool;
            out.bool_val = bval;
        }
        return out;
    }

    [[nodiscard]] Result<uint32_t> parse_hex4() {
        if (pos_ + 4u > src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated \\uXXXX escape in JSON string"));
        }
        uint32_t val = 0u;
        for (size_t i = 0; i < 4u; ++i) {
            const char c = src_[pos_++];
            val <<= 4u;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint32_t>(10 + (c - 'a'));
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint32_t>(10 + (c - 'A'));
            } else {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid hex digit in \\uXXXX escape"));
            }
        }
        return val;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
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

    [[nodiscard]] Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' to start JSON string"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') {
                return out;
            }
            if (c < 0x20u) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError, "Unescaped control character in JSON string"));
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated escape in JSON string"));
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
                        auto cp_res = parse_hex4();
                        if (!cp_res) return std::unexpected(cp_res.error());
                        uint32_t cp = *cp_res;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u') {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Lone high surrogate in JSON string"));
                            }
                            pos_ += 2u;
                            auto low_res = parse_hex4();
                            if (!low_res) return std::unexpected(low_res.error());
                            const uint32_t low = *low_res;
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid low surrogate in JSON string"));
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Lone low surrogate in JSON string"));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid escape sequence in JSON string"));
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON string"));
    }

    [[nodiscard]] Result<MiniJson> parse_number() {
        const size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Leading zero in JSON number"));
            }
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
        }

        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Missing fractional digits in JSON number"));
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }

        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Missing exponent digits in JSON number"));
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }

        double parsed = 0.0;
        const auto [ptr, ec] = from_chars_fp(src_.data() + start, src_.data() + pos_, parsed);
        if (ec != std::errc{} || ptr != src_.data() + pos_ || !std::isfinite(parsed)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-range or non-finite JSON number"));
        }
        MiniJson out;
        out.kind = MiniJson::Kind::Number;
        out.number_val = parsed;
        return out;
    }

    [[nodiscard]] Result<MiniJson> parse_array(uint32_t depth) {
        ++pos_; // skip '['
        MiniJson out;
        out.kind = MiniJson::Kind::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return out;
        }
        while (pos_ < src_.size()) {
            auto elem = parse_value(depth);
            if (!elem) return std::unexpected(elem.error());
            out.array_val.push_back(std::move(*elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON array"));
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return out;
            }
            if (src_[pos_] != ',') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    "Expected ',' or ']' in JSON array at byte " + std::to_string(pos_)));
            }
            ++pos_;
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON array"));
    }

    [[nodiscard]] Result<MiniJson> parse_object(uint32_t depth) {
        ++pos_; // skip '{'
        MiniJson out;
        out.kind = MiniJson::Kind::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return out;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    "Expected ':' after object key at byte " + std::to_string(pos_)));
            }
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return std::unexpected(val.error());
            // Reject duplicate keys in the same JSON object
            for (const std::string& existing_k : out.object_keys) {
                if (existing_k == *key) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        "Duplicate key '" + *key + "' in JSON object"));
                }
            }
            out.object_keys.push_back(std::move(*key));
            out.object_vals.push_back(std::move(*val));
            skip_ws();
            if (pos_ >= src_.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON object"));
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return out;
            }
            if (src_[pos_] != ',') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    "Expected ',' or '}' in JSON object at byte " + std::to_string(pos_)));
            }
            ++pos_;
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON object"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

// ============================================================================
// JSON Serialization Helpers
// ============================================================================

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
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
}

void append_json_f64(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out += "0.0";
        return;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", v);
    out += buf;
}

void append_indent(std::string& out, int spaces) {
    out.append(static_cast<size_t>(std::max(spaces, 0)), ' ');
}

// ============================================================================
// Schema Extraction Helpers
// ============================================================================

Status read_optional_nonneg_double(const MiniJson& obj,
                                   std::string_view key,
                                   double& out) {
    const MiniJson* v = obj.find(key);
    if (!v || v->is_null()) return {};
    if (!v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Budget field '" + std::string(key) + "' must be a non-negative finite number"));
    }
    out = v->number_val;
    return {};
}

Status read_optional_u32_field(const MiniJson& obj,
                               std::string_view key,
                               uint32_t& out) {
    const MiniJson* v = obj.find(key);
    if (!v || v->is_null()) return {};
    if (v->is_number()) {
        if (!std::isfinite(v->number_val) || v->number_val < 0.0 ||
            v->number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
            std::floor(v->number_val) != v->number_val) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Budget field '" + std::string(key) + "' must be a uint32 integer"));
        }
        out = static_cast<uint32_t>(v->number_val);
        return {};
    }
    if (v->is_string()) {
        if (!parse_u32_hex_or_dec(v->string_val, out)) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Budget field '" + std::string(key) + "' has invalid hex/decimal uint32 string: '" +
                    v->string_val + "'"));
        }
        return {};
    }
    return std::unexpected(make_error(
        ErrorCode::ParseError,
        "Budget field '" + std::string(key) + "' must be an integer or hex string"));
}

Status read_optional_string_list(const MiniJson& obj,
                                 std::string_view key,
                                 std::vector<std::string>& out,
                                 bool lowercase) {
    const MiniJson* v = obj.find(key);
    if (!v || v->is_null()) return {};
    if (v->is_string()) {
        if (v->string_val.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Budget field '" + std::string(key) + "' cannot contain empty string"));
        }
        out.push_back(lowercase ? to_lower_ascii(v->string_val) : v->string_val);
        return {};
    }
    if (!v->is_array()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Budget field '" + std::string(key) + "' must be a string or array of strings"));
    }
    for (const MiniJson& elem : v->array_val) {
        if (!elem.is_string() || elem.string_val.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Budget field '" + std::string(key) + "' elements must be non-empty strings"));
        }
        out.push_back(lowercase ? to_lower_ascii(elem.string_val) : elem.string_val);
    }
    return {};
}

Status validate_allowed_keys(const MiniJson& obj,
                             std::initializer_list<std::string_view> allowed,
                             std::string_view context) {
    for (const std::string& key : obj.object_keys) {
        bool ok = false;
        for (std::string_view ak : allowed) {
            if (key == ak) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Unknown key '" + key + "' in " + std::string(context)));
        }
    }
    return {};
}

Status validate_percentile_triplet(double p50,
                                   double p95,
                                   double p99,
                                   std::string_view scene,
                                   std::string_view family) {
    if (p50 > 0.0 && p95 > 0.0 && p95 < p50) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Scene '" + std::string(scene) + "' has max_p95_" + std::string(family) +
                "_ms < max_p50_" + std::string(family) + "_ms"));
    }
    if (p95 > 0.0 && p99 > 0.0 && p99 < p95) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Scene '" + std::string(scene) + "' has max_p99_" + std::string(family) +
                "_ms < max_p95_" + std::string(family) + "_ms"));
    }
    if (p50 > 0.0 && p99 > 0.0 && p99 < p50) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Scene '" + std::string(scene) + "' has max_p99_" + std::string(family) +
                "_ms < max_p50_" + std::string(family) + "_ms"));
    }
    return {};
}

Result<PerfBudgetMatcher> parse_matcher(const MiniJson& obj) {
    if (!obj.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Budget matcher must be a JSON object"));
    }
    if (auto st = validate_allowed_keys(obj,
                                        {"vendor_id",
                                         "device_id",
                                         "device_name_substrings",
                                         "device_name_contains",
                                         "backends",
                                         "backend",
                                         "cpu_archs",
                                         "build_types",
                                         "is_generic_fallback"},
                                        "budget matcher");
        !st) {
        return std::unexpected(st.error());
    }
    PerfBudgetMatcher m{};
    if (auto st = read_optional_u32_field(obj, "vendor_id", m.vendor_id); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_optional_u32_field(obj, "device_id", m.device_id); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_optional_string_list(obj, "device_name_substrings", m.device_name_substrings, false); !st) {
        return std::unexpected(st.error());
    }
    if (const MiniJson* single_sub = obj.find("device_name_contains"); single_sub && !single_sub->is_null()) {
        if (!single_sub->is_string() || single_sub->string_val.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Matcher 'device_name_contains' must be a non-empty string"));
        }
        m.device_name_substrings.push_back(single_sub->string_val);
    }
    if (auto st = read_optional_string_list(obj, "backends", m.backends, true); !st) {
        return std::unexpected(st.error());
    }
    if (const MiniJson* single_be = obj.find("backend"); single_be && !single_be->is_null()) {
        if (!single_be->is_string() || single_be->string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Matcher 'backend' must be a non-empty string"));
        }
        m.backends.push_back(normalize_backend_name(single_be->string_val));
    }
    for (std::string& be : m.backends) {
        be = normalize_backend_name(be);
    }
    if (auto st = read_optional_string_list(obj, "cpu_archs", m.cpu_archs, true); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = read_optional_string_list(obj, "build_types", m.build_types, true); !st) {
        return std::unexpected(st.error());
    }
    if (const MiniJson* gf = obj.find("is_generic_fallback"); gf && !gf->is_null()) {
        if (!gf->is_bool()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Matcher 'is_generic_fallback' must be boolean"));
        }
        m.is_generic_fallback = gf->bool_val;
    }
    const bool has_criteria =
        m.vendor_id != 0u || m.device_id != 0u || !m.device_name_substrings.empty() ||
        !m.backends.empty() || !m.cpu_archs.empty() || !m.build_types.empty() ||
        m.is_generic_fallback;
    if (!has_criteria) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Budget matcher must specify at least one hardware criterion or is_generic_fallback=true"));
    }
    return m;
}

Result<ScenePerfBudget> parse_scene_budget(const MiniJson& obj, std::string_view key_scene_name) {
    if (!obj.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Scene budget entry must be a JSON object"));
    }
    if (auto st = validate_allowed_keys(obj,
                                        {"scene",
                                         "backend",
                                         "min_measured_frames",
                                         "max_avg_frame_ms",
                                         "max_p50_frame_ms",
                                         "max_p95_frame_ms",
                                         "max_p99_frame_ms",
                                         "max_cpu_frame_ms",
                                         "max_p50_cpu_ms",
                                         "max_p95_cpu_ms",
                                         "max_p99_cpu_ms",
                                         "max_gpu_frame_ms",
                                         "max_p50_gpu_ms",
                                         "max_p95_gpu_ms",
                                         "max_p99_gpu_ms",
                                         "max_peak_ram_mib",
                                         "max_peak_vram_mib",
                                         "max_draw_calls",
                                         "require_zero_live_bytes"},
                                        "scene budget");
        !st) {
        return std::unexpected(st.error());
    }
    ScenePerfBudget s{};
    if (!key_scene_name.empty()) {
        s.scene = std::string(key_scene_name);
    }
    if (const MiniJson* sn = obj.find("scene"); sn && !sn->is_null()) {
        if (!sn->is_string() || sn->string_val.empty()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Scene budget 'scene' must be a non-empty string"));
        }
        s.scene = sn->string_val;
    }
    if (s.scene.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Scene budget entry missing 'scene' name"));
    }
    if (const MiniJson* be = obj.find("backend"); be && !be->is_null()) {
        if (!be->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Scene budget 'backend' must be a string"));
        }
        if (!be->string_val.empty()) {
            s.backend = normalize_backend_name(be->string_val);
        }
    }

    if (auto st = read_optional_nonneg_double(obj, "max_avg_frame_ms", s.max_avg_frame_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p50_frame_ms", s.max_p50_frame_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p95_frame_ms", s.max_p95_frame_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p99_frame_ms", s.max_p99_frame_ms); !st) return std::unexpected(st.error());

    if (auto st = read_optional_nonneg_double(obj, "max_cpu_frame_ms", s.max_cpu_frame_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p50_cpu_ms", s.max_p50_cpu_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p95_cpu_ms", s.max_p95_cpu_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p99_cpu_ms", s.max_p99_cpu_ms); !st) return std::unexpected(st.error());

    if (auto st = read_optional_nonneg_double(obj, "max_gpu_frame_ms", s.max_gpu_frame_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p50_gpu_ms", s.max_p50_gpu_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p95_gpu_ms", s.max_p95_gpu_ms); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_p99_gpu_ms", s.max_p99_gpu_ms); !st) return std::unexpected(st.error());

    if (auto st = read_optional_nonneg_double(obj, "max_peak_ram_mib", s.max_peak_ram_mib); !st) return std::unexpected(st.error());
    if (auto st = read_optional_nonneg_double(obj, "max_peak_vram_mib", s.max_peak_vram_mib); !st) return std::unexpected(st.error());
    if (auto st = read_optional_u32_field(obj, "max_draw_calls", s.max_draw_calls); !st) return std::unexpected(st.error());
    if (auto st = read_optional_u32_field(obj, "min_measured_frames", s.min_measured_frames); !st) return std::unexpected(st.error());
    if (s.min_measured_frames < kMinPerfBudgetMeasuredFrames) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Scene '" + s.scene + "' min_measured_frames=" + std::to_string(s.min_measured_frames) +
                " is below the engine minimum of " + std::to_string(kMinPerfBudgetMeasuredFrames)));
    }

    if (const MiniJson* rz = obj.find("require_zero_live_bytes"); rz && !rz->is_null()) {
        if (!rz->is_bool()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Scene budget 'require_zero_live_bytes' must be boolean"));
        }
        s.require_zero_live_bytes = rz->bool_val;
    }

    // Validate monotonic percentile ordering across frame, CPU, and GPU limits
    if (auto st = validate_percentile_triplet(
            s.max_p50_frame_ms, s.max_p95_frame_ms, s.max_p99_frame_ms, s.scene, "frame");
        !st) {
        return std::unexpected(st.error());
    }
    if (auto st = validate_percentile_triplet(
            s.max_p50_cpu_ms, s.max_p95_cpu_ms, s.max_p99_cpu_ms, s.scene, "cpu");
        !st) {
        return std::unexpected(st.error());
    }
    if (auto st = validate_percentile_triplet(
            s.max_p50_gpu_ms, s.max_p95_gpu_ms, s.max_p99_gpu_ms, s.scene, "gpu");
        !st) {
        return std::unexpected(st.error());
    }

    const bool has_any_check =
        s.require_zero_live_bytes ||
        s.max_avg_frame_ms > 0.0 || s.max_p50_frame_ms > 0.0 ||
        s.max_p95_frame_ms > 0.0 || s.max_p99_frame_ms > 0.0 ||
        s.max_cpu_frame_ms > 0.0 || s.max_p50_cpu_ms > 0.0 ||
        s.max_p95_cpu_ms > 0.0 || s.max_p99_cpu_ms > 0.0 ||
        s.max_gpu_frame_ms > 0.0 || s.max_p50_gpu_ms > 0.0 ||
        s.max_p95_gpu_ms > 0.0 || s.max_p99_gpu_ms > 0.0 ||
        s.max_peak_ram_mib > 0.0 || s.max_peak_vram_mib > 0.0 ||
        s.max_draw_calls > 0u;
    if (!has_any_check) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Scene '" + s.scene + "' budget enables zero checks (at least one limit or require_zero_live_bytes must be enabled)"));
    }

    return s;
}

struct MatcherScore {
    bool matched = false;
    PerfBudgetMatchTier tier = PerfBudgetMatchTier::None;
    int32_t score = 0;
};

MatcherScore evaluate_matcher(const HardwareFingerprint& hw, const PerfBudgetMatcher& m) {
    const std::string hw_backend = normalize_backend_name(hw.backend);
    const std::string hw_arch = to_lower_ascii(hw.cpu_arch.empty() ? current_cpu_arch() : hw.cpu_arch);
    const std::string hw_build = to_lower_ascii(hw.build_type.empty() ? current_build_type() : hw.build_type);

    if (m.vendor_id != 0u && hw.vendor_id != m.vendor_id) {
        return {};
    }
    if (m.device_id != 0u && hw.device_id != m.device_id) {
        return {};
    }
    size_t best_sub_len = 0u;
    if (!m.device_name_substrings.empty()) {
        bool any_sub = false;
        for (const std::string& sub : m.device_name_substrings) {
            if (!sub.empty() && contains_icase_ascii(hw.device_name, sub)) {
                any_sub = true;
                best_sub_len = std::max(best_sub_len, sub.size());
            }
        }
        if (!any_sub) {
            return {};
        }
    }
    if (!m.backends.empty()) {
        bool any_be = false;
        for (const std::string& be : m.backends) {
            if (iequals_ascii(be, hw_backend)) {
                any_be = true;
                break;
            }
        }
        if (!any_be) {
            return {};
        }
    }
    if (!m.cpu_archs.empty()) {
        bool any_arch = false;
        for (const std::string& a : m.cpu_archs) {
            if (iequals_ascii(a, hw_arch)) {
                any_arch = true;
                break;
            }
        }
        if (!any_arch) {
            return {};
        }
    }
    if (!m.build_types.empty()) {
        bool any_bt = false;
        for (const std::string& bt : m.build_types) {
            if (iequals_ascii(bt, hw_build)) {
                any_bt = true;
                break;
            }
        }
        if (!any_bt) {
            return {};
        }
    }

    MatcherScore out{};
    out.matched = true;
    if (m.vendor_id != 0u && m.device_id != 0u) {
        out.tier = PerfBudgetMatchTier::ExactVendorAndDevice;
        out.score = 10000;
    } else if (m.vendor_id != 0u && !m.device_name_substrings.empty()) {
        out.tier = PerfBudgetMatchTier::VendorAndDeviceName;
        out.score = 8000;
    } else if (!m.device_name_substrings.empty()) {
        out.tier = PerfBudgetMatchTier::DeviceNameOnly;
        out.score = 6000;
    } else if (m.vendor_id != 0u) {
        out.tier = PerfBudgetMatchTier::VendorWildcard;
        out.score = 4000;
    } else if (!m.backends.empty() && !m.is_generic_fallback) {
        out.tier = PerfBudgetMatchTier::BackendFallback;
        out.score = 2000;
    } else {
        out.tier = PerfBudgetMatchTier::GenericFallback;
        out.score = 100;
    }

    if (!m.backends.empty()) out.score += 200;
    if (!m.cpu_archs.empty()) out.score += 50;
    if (!m.build_types.empty()) out.score += 25;
    out.score += static_cast<int32_t>(std::min<size_t>(best_sub_len, 100u));
    return out;
}

const ScenePerfBudget* find_scene_budget(const PerfBudgetProfile& profile,
                                         std::string_view scene_name,
                                         std::string_view norm_backend) noexcept {
    // Preference order:
    //  1) Exact scene + exact backend
    //  2) Exact scene + any backend
    //  3) Wildcard "*" + exact backend
    //  4) Wildcard "*" + any backend
    const ScenePerfBudget* exact_any_be = nullptr;
    const ScenePerfBudget* wild_exact_be = nullptr;
    const ScenePerfBudget* wild_any_be = nullptr;

    for (const ScenePerfBudget& sb : profile.scenes) {
        const bool scene_exact = iequals_ascii(sb.scene, scene_name);
        const bool scene_wild = (sb.scene == "*");
        if (!scene_exact && !scene_wild) continue;

        const bool be_empty = sb.backend.empty();
        const bool be_exact = !be_empty && iequals_ascii(sb.backend, norm_backend);
        if (!be_empty && !be_exact) continue;

        if (scene_exact && be_exact) return &sb;
        if (scene_exact && be_empty && !exact_any_be) exact_any_be = &sb;
        if (scene_wild && be_exact && !wild_exact_be) wild_exact_be = &sb;
        if (scene_wild && be_empty && !wild_any_be) wild_any_be = &sb;
    }

    if (exact_any_be) return exact_any_be;
    if (wild_exact_be) return wild_exact_be;
    return wild_any_be;
}

bool is_debug_build_type(std::string_view build_type) noexcept {
    return iequals_ascii(build_type, "debug");
}

} // namespace

// ============================================================================
// Public Helpers
// ============================================================================

std::string_view to_string(PerfBudgetMatchTier tier) noexcept {
    switch (tier) {
        case PerfBudgetMatchTier::None: return "none";
        case PerfBudgetMatchTier::GenericFallback: return "generic_fallback";
        case PerfBudgetMatchTier::BackendFallback: return "backend_fallback";
        case PerfBudgetMatchTier::VendorWildcard: return "vendor_wildcard";
        case PerfBudgetMatchTier::DeviceNameOnly: return "device_name_only";
        case PerfBudgetMatchTier::VendorAndDeviceName: return "vendor_and_device_name";
        case PerfBudgetMatchTier::ExactVendorAndDevice: return "exact_vendor_and_device";
    }
    return "none";
}

std::string_view to_string(PerfBudgetCheckKind kind) noexcept {
    switch (kind) {
        case PerfBudgetCheckKind::UpperLimit:      return "upper_limit";
        case PerfBudgetCheckKind::MinimumRequired: return "minimum_required";
        case PerfBudgetCheckKind::Unmeasured:      return "unmeasured";
    }
    return "upper_limit";
}

std::string current_cpu_arch() {
#if defined(__EMSCRIPTEN__) || defined(__wasm__) || defined(STRATUM_TARGET_WASM)
    return "wasm32";
#elif defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#elif defined(__arm__) || defined(_M_ARM)
    return "arm";
#else
    return "unknown";
#endif
}

std::string current_build_type() {
#if defined(STRATUM_BUILD_CONFIG)
    std::string cfg(STRATUM_BUILD_CONFIG);
    if (!cfg.empty() && !iequals_ascii(cfg, "unknown")) {
        return cfg;
    }
#endif
#if defined(NDEBUG)
    return "Release";
#else
    return "Debug";
#endif
}

std::string normalize_backend_name(std::string_view backend) {
    std::string low = to_lower_ascii(backend);
    if (low == "vk" || low == "vulkan") return "vulkan";
    if (low == "gl" || low == "opengl" || low == "opengl46") return "opengl";
    if (low == "sw" || low == "software" || low == "cpu_software") return "software";
    if (low == "cpu" || low == "headless_cpu") return "cpu";
    if (low == "mtl" || low == "metal") return "metal";
    if (low == "dx12" || low == "d3d12" || low == "direct3d12") return "d3d12";
    if (low == "wgpu" || low == "webgpu") return "webgpu";
    return low;
}

std::string format_hex_u32(uint32_t value) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%04X", static_cast<unsigned int>(value));
    return std::string(buf);
}

bool parse_u32_hex_or_dec(std::string_view text, uint32_t& out) noexcept {
    if (text.empty()) return false;
    int base = 10;
    if (text.size() >= 2u && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text.remove_prefix(2u);
        base = 16;
        if (text.empty()) return false;
    }
    uint32_t val = 0u;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), val, base);
    if (ec != std::errc{} || ptr != text.data() + text.size()) {
        return false;
    }
    out = val;
    return true;
}

HardwareFingerprint make_host_hardware_fingerprint(std::string_view backend,
                                                   uint32_t vendor_id,
                                                   uint32_t device_id,
                                                   std::string_view device_name) {
    HardwareFingerprint fp{};
    fp.vendor_id = vendor_id;
    fp.device_id = device_id;
    fp.device_name = std::string(device_name);
    fp.backend = normalize_backend_name(backend);
    fp.cpu_arch = current_cpu_arch();
    fp.build_type = current_build_type();
    return fp;
}

// ============================================================================
// Profile Parsing & Loading
// ============================================================================

Result<PerfBudgetProfile> parse_perf_budget_profile_json(std::string_view json_text,
                                                         std::string_view source_label) {
    if (json_text.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Performance budget JSON is empty"));
    }
    StrictJsonParser parser(json_text);
    auto jres = parser.parse();
    if (!jres) {
        return std::unexpected(jres.error());
    }
    if (!jres->is_object()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance budget JSON root must be an object"));
    }
    if (auto st = validate_allowed_keys(*jres,
                                        {"schema_version",
                                         "profile_id",
                                         "display_name",
                                         "description",
                                         "debug_time_scale",
                                         "max_host_time_scale",
                                         "match",
                                         "matchers",
                                         "scenes"},
                                        "performance budget profile");
        !st) {
        return std::unexpected(st.error());
    }

    PerfBudgetProfile prof{};
    prof.source_path = std::string(source_label);

    if (const MiniJson* sv = jres->find("schema_version"); sv && !sv->is_null()) {
        uint32_t ver = 0u;
        if (auto st = read_optional_u32_field(*jres, "schema_version", ver); !st) {
            return std::unexpected(st.error());
        }
        if (ver != 1u) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Unsupported performance budget schema_version: " + std::to_string(ver)));
        }
        prof.schema_version = ver;
    }

    const MiniJson* pid = jres->find("profile_id");
    if (!pid || !pid->is_string() || pid->string_val.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance budget missing non-empty 'profile_id'"));
    }
    prof.profile_id = pid->string_val;

    if (const MiniJson* dn = jres->find("display_name"); dn && !dn->is_null()) {
        if (!dn->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Budget 'display_name' must be a string"));
        }
        prof.display_name = dn->string_val;
    } else {
        prof.display_name = prof.profile_id;
    }

    if (const MiniJson* desc = jres->find("description"); desc && !desc->is_null()) {
        if (!desc->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Budget 'description' must be a string"));
        }
        prof.description = desc->string_val;
    }

    if (const MiniJson* dts = jres->find("debug_time_scale"); dts && !dts->is_null()) {
        if (!dts->is_number() || !std::isfinite(dts->number_val) || dts->number_val <= 0.0) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Budget 'debug_time_scale' must be a positive finite number"));
        }
        prof.debug_time_scale = dts->number_val;
    }

    if (const MiniJson* hts = jres->find("max_host_time_scale"); hts && !hts->is_null()) {
        if (!hts->is_number() || !std::isfinite(hts->number_val) || hts->number_val < 1.0) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Budget 'max_host_time_scale' must be a finite number of at least 1"));
        }
        prof.max_host_time_scale = hts->number_val;
    }

    const MiniJson* match_obj = jres->find("match");
    const MiniJson* matchers_arr = jres->find("matchers");
    if (match_obj && matchers_arr) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Budget profile cannot specify both 'match' and 'matchers'"));
    }
    if (match_obj) {
        auto m = parse_matcher(*match_obj);
        if (!m) return std::unexpected(m.error());
        prof.matchers.push_back(std::move(*m));
    } else if (matchers_arr) {
        if (!matchers_arr->is_array() || matchers_arr->array_val.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Budget 'matchers' must be a non-empty array"));
        }
        for (const MiniJson& me : matchers_arr->array_val) {
            auto m = parse_matcher(me);
            if (!m) return std::unexpected(m.error());
            prof.matchers.push_back(std::move(*m));
        }
    } else {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance budget missing 'match' or 'matchers' section"));
    }

    const MiniJson* scenes = jres->find("scenes");
    if (!scenes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance budget missing 'scenes' section"));
    }

    std::set<std::pair<std::string, std::string>> seen_keys;
    auto push_scene = [&](ScenePerfBudget&& sb) -> Status {
        const auto key = std::make_pair(to_lower_ascii(sb.scene), to_lower_ascii(sb.backend));
        if (!seen_keys.insert(key).second) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Duplicate scene budget entry for '" + sb.scene + "' (backend='" + sb.backend + "')"));
        }
        prof.scenes.push_back(std::move(sb));
        return {};
    };

    if (scenes->is_array()) {
        for (const MiniJson& elem : scenes->array_val) {
            auto sb = parse_scene_budget(elem, "");
            if (!sb) return std::unexpected(sb.error());
            if (auto st = push_scene(std::move(*sb)); !st) return std::unexpected(st.error());
        }
    } else if (scenes->is_object()) {
        for (size_t i = 0u; i < scenes->object_keys.size(); ++i) {
            auto sb = parse_scene_budget(scenes->object_vals[i], scenes->object_keys[i]);
            if (!sb) return std::unexpected(sb.error());
            if (auto st = push_scene(std::move(*sb)); !st) return std::unexpected(st.error());
        }
    } else {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance budget 'scenes' must be an array or object"));
    }

    if (prof.scenes.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance budget contains zero scene budgets"));
    }

    return prof;
}

Result<PerfBudgetProfile> load_perf_budget_profile(const std::filesystem::path& path) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Performance budget path is empty"));
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Performance budget profile not found: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed reading performance budget profile: " + path.string()));
    }
    return parse_perf_budget_profile_json(ss.str(), path.generic_string());
}

Result<std::vector<PerfBudgetProfile>> load_perf_budget_profiles_dir(const std::filesystem::path& dir) {
    if (dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Performance budget directory path is empty"));
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Performance budget directory not found: " + dir.string()));
    }

    std::vector<std::filesystem::path> json_files;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed scanning budget directory '" + dir.string() + "': " + ec.message()));
        }
        if (entry.is_regular_file(ec) && iequals_ascii(entry.path().extension().string(), ".json")) {
            json_files.push_back(entry.path());
        }
    }
    std::sort(json_files.begin(), json_files.end());

    if (json_files.empty()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "No *.json performance budget profiles found in: " + dir.string()));
    }

    std::vector<PerfBudgetProfile> profiles;
    profiles.reserve(json_files.size());
    std::set<std::string> seen_ids;
    for (const auto& file : json_files) {
        auto prof = load_perf_budget_profile(file);
        if (!prof) {
            return std::unexpected(make_error(
                prof.error().code,
                "Failed loading budget profile '" + file.string() + "': " + prof.error().message));
        }
        if (!seen_ids.insert(prof->profile_id).second) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                "Duplicate profile_id '" + prof->profile_id + "' in budget directory: " + file.string()));
        }
        profiles.push_back(std::move(*prof));
    }

    return profiles;
}

std::filesystem::path resolve_default_budget_dir(const std::filesystem::path& hint_dir) {
    auto is_valid_budget_dir = [](const std::filesystem::path& p) -> bool {
        if (p.empty()) return false;
        std::error_code ec;
        if (!std::filesystem::is_directory(p, ec)) return false;
        for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
            if (!ec && entry.is_regular_file(ec) &&
                iequals_ascii(entry.path().extension().string(), ".json")) {
                return true;
            }
        }
        return false;
    };

    if (!hint_dir.empty() && is_valid_budget_dir(hint_dir)) {
        return hint_dir;
    }

    if (const char* env_dir = std::getenv("STRATUM_BUDGET_DIR"); env_dir && env_dir[0] != '\0') {
        const std::filesystem::path p(env_dir);
        if (is_valid_budget_dir(p)) {
            return p;
        }
    }

    std::vector<std::filesystem::path> candidates;
    std::error_code ec;
    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    if (!ec && !cwd.empty()) {
        candidates.push_back(cwd / "benchmarks" / "budgets");
        candidates.push_back(cwd.parent_path() / "benchmarks" / "budgets");
        candidates.push_back(cwd.parent_path().parent_path() / "benchmarks" / "budgets");
    }

    const std::filesystem::path exe = os_executable_path();
    if (!exe.empty()) {
        const std::filesystem::path exe_dir = exe.parent_path();
        candidates.push_back(exe_dir / "budgets");
        candidates.push_back(exe_dir / "benchmarks" / "budgets");
        candidates.push_back(exe_dir.parent_path() / "share" / "stratum" / "budgets");
        candidates.push_back(exe_dir.parent_path() / "benchmarks" / "budgets");
        candidates.push_back(exe_dir.parent_path().parent_path() / "benchmarks" / "budgets");
        candidates.push_back(exe_dir.parent_path().parent_path().parent_path() / "benchmarks" / "budgets");
    }

    for (const auto& cand : candidates) {
        if (is_valid_budget_dir(cand)) {
            return cand;
        }
    }
    return {};
}

// ============================================================================
// Profile Matching & Evaluation
// ============================================================================

PerfBudgetMatchResult match_perf_budget_profile(const HardwareFingerprint& hw,
                                                std::span<const PerfBudgetProfile> profiles) {
    PerfBudgetMatchResult best{};
    for (size_t i = 0; i < profiles.size(); ++i) {
        const PerfBudgetProfile& prof = profiles[i];
        MatcherScore best_for_prof{};
        for (const PerfBudgetMatcher& m : prof.matchers) {
            const MatcherScore ms = evaluate_matcher(hw, m);
            if (!ms.matched) continue;
            if (!best_for_prof.matched || ms.score > best_for_prof.score ||
                (ms.score == best_for_prof.score &&
                 static_cast<uint8_t>(ms.tier) > static_cast<uint8_t>(best_for_prof.tier))) {
                best_for_prof = ms;
            }
        }
        if (!best_for_prof.matched) continue;

        const bool beats_best =
            !best.matched ||
            static_cast<uint8_t>(best_for_prof.tier) > static_cast<uint8_t>(best.tier) ||
            (best_for_prof.tier == best.tier && best_for_prof.score > best.score) ||
            (best_for_prof.tier == best.tier && best_for_prof.score == best.score &&
             prof.profile_id < best.profile_id);
        if (beats_best) {
            best.matched = true;
            best.profile_index = i;
            best.profile_id = prof.profile_id;
            best.display_name = prof.display_name;
            best.source_path = prof.source_path;
            best.tier = best_for_prof.tier;
            best.score = best_for_prof.score;
        }
    }
    return best;
}

namespace {

// Unusable values leave the budgets as they are, so a typo can only make the check stricter.
double host_time_scale(const PerfBudgetProfile& profile) {
    const char* env = std::getenv("STRATUM_PERF_HOST_TIME_SCALE");
    if (env == nullptr || env[0] == '\0') return 1.0;
    double value = 0.0;
    const char* end = env + std::string_view(env).size();
    const auto res = from_chars_fp(env, end, value);
    if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(value) || value <= 1.0) return 1.0;
    return std::min(value, profile.max_host_time_scale);
}

} // namespace

PerfBudgetReport evaluate_perf_budget(const HardwareFingerprint& hw,
                                      const PerfBudgetProfile& profile,
                                      std::span<const PerfBudgetSample> samples) {
    PerfBudgetReport report{};
    report.hardware = hw;
    if (report.hardware.backend.empty()) {
        report.hardware.backend = "software";
    } else {
        report.hardware.backend = normalize_backend_name(report.hardware.backend);
    }
    if (report.hardware.cpu_arch.empty()) {
        report.hardware.cpu_arch = current_cpu_arch();
    }
    if (report.hardware.build_type.empty()) {
        report.hardware.build_type = current_build_type();
    }

    // Record match metadata against the single supplied profile
    const std::array<PerfBudgetProfile, 1> single_arr{profile};
    const PerfBudgetMatchResult mr = match_perf_budget_profile(report.hardware, single_arr);
    report.match.matched = true;
    report.match.profile_index = 0u;
    report.match.profile_id = profile.profile_id;
    report.match.display_name = profile.display_name;
    report.match.source_path = profile.source_path;
    report.match.tier = mr.matched ? mr.tier : PerfBudgetMatchTier::None;
    report.match.score = mr.matched ? mr.score : 0;

    const double debug_scale =
        (is_debug_build_type(report.hardware.build_type) && profile.debug_time_scale > 1.0)
            ? profile.debug_time_scale
            : 1.0;
    // A slow host CPU is no excuse for a slow GPU, so GPU limits only get the Debug factor.
    const double cpu_scale = debug_scale * host_time_scale(profile);
    report.applied_time_scale = cpu_scale;

    if (samples.empty()) {
        report.passed = false;
        report.error_reason = "No performance samples provided for budget evaluation";
        PerfBudgetMetricCheck v{};
        v.scene = "(suite)";
        v.metric = "no_samples";
        v.actual = 0.0;
        v.limit = 1.0;
        v.headroom_pct = -100.0;
        v.passed = false;
        report.violations.push_back(v);
        report.checks_failed = 1u;
        return report;
    }

    report.passed = true;
    bool have_any_headroom = false;
    double overall_min_headroom = 0.0;

    for (const PerfBudgetSample& sample : samples) {
        PerfBudgetSceneResult sres{};
        sres.scene = sample.scene;
        sres.passed = true;

        const ScenePerfBudget* budget =
            find_scene_budget(profile, sample.scene, report.hardware.backend);
        if (!budget) {
            sres.passed = false;
            report.passed = false;
            PerfBudgetMetricCheck v{};
            v.scene = sample.scene;
            v.metric = "missing_scene_budget";
            v.actual = 0.0;
            v.limit = 0.0;
            v.headroom_pct = -100.0;
            v.passed = false;
            sres.checks.push_back(v);
            sres.violations.push_back(v);
            report.violations.push_back(v);
            ++report.checks_failed;
            report.scenes.push_back(std::move(sres));
            continue;
        }

        ++report.scenes_checked;
        sres.matched_budget_scene = budget->scene;
        sres.measured_frames = sample.measured_frames;
        sres.measured_gpu_frames = sample.measured_gpu_frames;
        sres.min_measured_frames = std::max(budget->min_measured_frames, kMinPerfBudgetMeasuredFrames);

        bool scene_has_headroom = false;
        double scene_min_headroom = 0.0;

        auto record_check = [&](std::string_view metric, double actual, double limit, bool is_leak_check,
                                PerfBudgetCheckKind kind = PerfBudgetCheckKind::UpperLimit) {
            PerfBudgetMetricCheck c{};
            c.scene = sample.scene;
            c.metric = std::string(metric);
            c.kind = kind;
            c.actual = actual;
            c.limit = limit;

            if (!std::isfinite(actual) || actual < 0.0 || kind == PerfBudgetCheckKind::Unmeasured) {
                c.passed = false;
                c.headroom_pct = -100.0;
            } else if (kind == PerfBudgetCheckKind::MinimumRequired) {
                c.passed = (actual >= limit);
                c.headroom_pct = (limit > 0.0) ? (((actual - limit) / limit) * 100.0) : 0.0;
            } else if (is_leak_check) {
                c.passed = (actual == 0.0);
                c.headroom_pct = c.passed ? 100.0 : -100.0;
            } else {
                c.passed = (actual <= limit);
                c.headroom_pct = (limit > 0.0) ? (((limit - actual) / limit) * 100.0) : 0.0;
            }

            // Spare samples are not performance headroom, so a satisfied minimum leaves it untouched.
            const bool counts_as_headroom = (kind != PerfBudgetCheckKind::MinimumRequired) || !c.passed;
            if (counts_as_headroom && (!scene_has_headroom || c.headroom_pct < scene_min_headroom)) {
                scene_min_headroom = c.headroom_pct;
                scene_has_headroom = true;
            }
            if (counts_as_headroom && (!have_any_headroom || c.headroom_pct < overall_min_headroom)) {
                overall_min_headroom = c.headroom_pct;
                have_any_headroom = true;
            }

            if (c.passed) {
                ++report.checks_passed;
            } else {
                ++report.checks_failed;
                sres.passed = false;
                report.passed = false;
                sres.violations.push_back(c);
                report.violations.push_back(c);
            }
            sres.checks.push_back(std::move(c));
        };

        auto check_limit = [&](std::string_view metric, double actual, double raw_limit, double scale) {
            if (raw_limit <= 0.0) return;
            record_check(metric, actual, raw_limit * scale, false);
        };

        // For metrics that cannot truly be zero: a zero means the caller never measured it.
        auto check_measured_limit = [&](std::string_view metric, double actual, double raw_limit, double scale) {
            if (raw_limit > 0.0 && actual == 0.0) {
                record_check(metric, actual, raw_limit * scale, false, PerfBudgetCheckKind::Unmeasured);
                return;
            }
            check_limit(metric, actual, raw_limit, scale);
        };

        // Sample counts gate everything derived from them. Timings without enough samples behind
        // them are left out of the report instead of being listed as passing.
        auto check_sample_count = [&](std::string_view metric, uint32_t measured, std::string_view what) -> bool {
            record_check(metric, static_cast<double>(measured), static_cast<double>(sres.min_measured_frames),
                         false, PerfBudgetCheckKind::MinimumRequired);
            if (measured >= sres.min_measured_frames) return true;
            if (!report.error_reason.empty()) report.error_reason += "; ";
            report.error_reason += "Scene '" + sample.scene + "' measured " + std::to_string(measured) + " " +
                                   std::string(what) + "; at least " +
                                   std::to_string(sres.min_measured_frames) + " are required for a performance verdict";
            return false;
        };

        const bool frames_sufficient = check_sample_count("measured_frames", sample.measured_frames, "frame(s)");
        if (frames_sufficient) {
            check_measured_limit("avg_frame_ms", sample.avg_frame_ms, budget->max_avg_frame_ms, cpu_scale);
            check_measured_limit("p50_frame_ms", sample.p50_frame_ms, budget->max_p50_frame_ms, cpu_scale);
            check_measured_limit("p95_frame_ms", sample.p95_frame_ms, budget->max_p95_frame_ms, cpu_scale);
            check_measured_limit("p99_frame_ms", sample.p99_frame_ms, budget->max_p99_frame_ms, cpu_scale);

            check_measured_limit("avg_cpu_ms", sample.avg_cpu_ms, budget->max_cpu_frame_ms, cpu_scale);
            check_measured_limit("p50_cpu_ms", sample.p50_cpu_ms, budget->max_p50_cpu_ms, cpu_scale);
            check_measured_limit("p95_cpu_ms", sample.p95_cpu_ms, budget->max_p95_cpu_ms, cpu_scale);
            check_measured_limit("p99_cpu_ms", sample.p99_cpu_ms, budget->max_p99_cpu_ms, cpu_scale);
        }

        const bool has_gpu_limit = budget->max_gpu_frame_ms > 0.0 || budget->max_p50_gpu_ms > 0.0 ||
                                   budget->max_p95_gpu_ms > 0.0 || budget->max_p99_gpu_ms > 0.0;
        if (has_gpu_limit &&
            check_sample_count("measured_gpu_frames", sample.measured_gpu_frames, "GPU-timed frame(s)")) {
            check_measured_limit("avg_gpu_ms", sample.avg_gpu_ms, budget->max_gpu_frame_ms, debug_scale);
            check_measured_limit("p50_gpu_ms", sample.p50_gpu_ms, budget->max_p50_gpu_ms, debug_scale);
            check_measured_limit("p95_gpu_ms", sample.p95_gpu_ms, budget->max_p95_gpu_ms, debug_scale);
            check_measured_limit("p99_gpu_ms", sample.p99_gpu_ms, budget->max_p99_gpu_ms, debug_scale);
        }

        check_measured_limit("peak_ram_mib", sample.peak_ram_mib, budget->max_peak_ram_mib, 1.0);
        check_limit("peak_vram_mib", sample.peak_vram_mib, budget->max_peak_vram_mib, 1.0);
        if (budget->max_draw_calls > 0u) {
            record_check("draw_calls",
                         static_cast<double>(sample.draw_calls),
                         static_cast<double>(budget->max_draw_calls),
                         false);
        }
        if (budget->require_zero_live_bytes && sample.teardown_measured) {
            record_check("live_bytes_after_teardown",
                         static_cast<double>(sample.live_bytes_after_teardown),
                         0.0,
                         true);
        }

        sres.min_headroom_pct = scene_has_headroom ? scene_min_headroom : 0.0;
        report.scenes.push_back(std::move(sres));
    }

    report.min_headroom_pct = have_any_headroom ? overall_min_headroom : 0.0;
    return report;
}

PerfBudgetReport evaluate_perf_budgets(const HardwareFingerprint& hw,
                                       std::span<const PerfBudgetProfile> profiles,
                                       std::span<const PerfBudgetSample> samples) {
    HardwareFingerprint norm_hw = hw;
    norm_hw.backend = normalize_backend_name(norm_hw.backend.empty() ? "software" : norm_hw.backend);
    if (norm_hw.cpu_arch.empty()) norm_hw.cpu_arch = current_cpu_arch();
    if (norm_hw.build_type.empty()) norm_hw.build_type = current_build_type();

    const PerfBudgetMatchResult match = match_perf_budget_profile(norm_hw, profiles);
    if (!match.matched) {
        PerfBudgetReport report{};
        report.passed = false;
        report.hardware = norm_hw;
        report.match = match;
        report.error_reason = "No performance budget profile matched hardware (" +
                              norm_hw.backend + " / " + format_hex_u32(norm_hw.vendor_id) + ":" +
                              format_hex_u32(norm_hw.device_id) + " '" + norm_hw.device_name + "')";
        PerfBudgetMetricCheck v{};
        v.scene = "(suite)";
        v.metric = "no_matching_profile";
        v.headroom_pct = -100.0;
        v.passed = false;
        report.violations.push_back(v);
        report.checks_failed = 1u;
        return report;
    }

    PerfBudgetReport report = evaluate_perf_budget(norm_hw, profiles[match.profile_index], samples);
    report.match = match;
    return report;
}

// ============================================================================
// Deterministic Reporting (JSON & Summary)
// ============================================================================

std::string format_perf_budget_report_json(const PerfBudgetReport& report) {
    std::string out;
    out.reserve(4096u);

    auto append_check_obj = [&](const PerfBudgetMetricCheck& c, int indent) {
        append_indent(out, indent);
        out += "{\n";
        append_indent(out, indent + 2);
        out += "\"scene\": ";
        append_json_string(out, c.scene);
        out += ",\n";
        append_indent(out, indent + 2);
        out += "\"metric\": ";
        append_json_string(out, c.metric);
        out += ",\n";
        append_indent(out, indent + 2);
        out += "\"kind\": ";
        append_json_string(out, to_string(c.kind));
        out += ",\n";
        append_indent(out, indent + 2);
        out += "\"actual\": ";
        append_json_f64(out, c.actual);
        out += ",\n";
        append_indent(out, indent + 2);
        out += "\"limit\": ";
        append_json_f64(out, c.limit);
        out += ",\n";
        append_indent(out, indent + 2);
        out += "\"headroom_pct\": ";
        append_json_f64(out, c.headroom_pct);
        out += ",\n";
        append_indent(out, indent + 2);
        out += "\"passed\": ";
        out += (c.passed ? "true\n" : "false\n");
        append_indent(out, indent);
        out += "}";
    };

    out += "{\n";
    out += "  \"schema_version\": 1,\n";
    out += "  \"passed\": ";
    out += (report.passed ? "true,\n" : "false,\n");
    out += "  \"applied_time_scale\": ";
    append_json_f64(out, report.applied_time_scale);
    out += ",\n";
    out += "  \"scenes_checked\": " + std::to_string(report.scenes_checked) + ",\n";
    out += "  \"checks_passed\": " + std::to_string(report.checks_passed) + ",\n";
    out += "  \"checks_failed\": " + std::to_string(report.checks_failed) + ",\n";
    out += "  \"min_headroom_pct\": ";
    append_json_f64(out, report.min_headroom_pct);
    out += ",\n";
    out += "  \"error_reason\": ";
    append_json_string(out, report.error_reason);
    out += ",\n";

    out += "  \"hardware\": {\n";
    out += "    \"vendor_id\": " + std::to_string(report.hardware.vendor_id) + ",\n";
    out += "    \"vendor_id_hex\": ";
    append_json_string(out, format_hex_u32(report.hardware.vendor_id));
    out += ",\n";
    out += "    \"device_id\": " + std::to_string(report.hardware.device_id) + ",\n";
    out += "    \"device_id_hex\": ";
    append_json_string(out, format_hex_u32(report.hardware.device_id));
    out += ",\n";
    out += "    \"device_name\": ";
    append_json_string(out, report.hardware.device_name);
    out += ",\n";
    out += "    \"backend\": ";
    append_json_string(out, report.hardware.backend);
    out += ",\n";
    out += "    \"cpu_arch\": ";
    append_json_string(out, report.hardware.cpu_arch);
    out += ",\n";
    out += "    \"build_type\": ";
    append_json_string(out, report.hardware.build_type);
    out += "\n  },\n";

    out += "  \"matched_profile\": {\n";
    out += "    \"matched\": ";
    out += (report.match.matched ? "true,\n" : "false,\n");
    out += "    \"profile_id\": ";
    append_json_string(out, report.match.profile_id);
    out += ",\n";
    out += "    \"display_name\": ";
    append_json_string(out, report.match.display_name);
    out += ",\n";
    out += "    \"source_path\": ";
    append_json_string(out, report.match.source_path);
    out += ",\n";
    out += "    \"match_tier\": ";
    append_json_string(out, to_string(report.match.tier));
    out += ",\n";
    out += "    \"score\": " + std::to_string(report.match.score) + "\n";
    out += "  },\n";

    out += "  \"scenes\": [";
    if (!report.scenes.empty()) {
        out += "\n";
        for (size_t i = 0; i < report.scenes.size(); ++i) {
            const PerfBudgetSceneResult& sr = report.scenes[i];
            out += "    {\n";
            out += "      \"scene\": ";
            append_json_string(out, sr.scene);
            out += ",\n";
            out += "      \"matched_budget_scene\": ";
            append_json_string(out, sr.matched_budget_scene);
            out += ",\n";
            out += "      \"measured_frames\": " + std::to_string(sr.measured_frames) + ",\n";
            out += "      \"measured_gpu_frames\": " + std::to_string(sr.measured_gpu_frames) + ",\n";
            out += "      \"min_measured_frames\": " + std::to_string(sr.min_measured_frames) + ",\n";
            out += "      \"passed\": ";
            out += (sr.passed ? "true,\n" : "false,\n");
            out += "      \"min_headroom_pct\": ";
            append_json_f64(out, sr.min_headroom_pct);
            out += ",\n";
            out += "      \"checks\": [";
            if (!sr.checks.empty()) {
                out += "\n";
                for (size_t j = 0; j < sr.checks.size(); ++j) {
                    append_check_obj(sr.checks[j], 8);
                    out += (j + 1u < sr.checks.size()) ? ",\n" : "\n";
                }
                out += "      ";
            }
            out += "]\n";
            out += "    }";
            out += (i + 1u < report.scenes.size()) ? ",\n" : "\n";
        }
        out += "  ";
    }
    out += "],\n";

    out += "  \"violations\": [";
    if (!report.violations.empty()) {
        out += "\n";
        for (size_t i = 0; i < report.violations.size(); ++i) {
            append_check_obj(report.violations[i], 4);
            out += (i + 1u < report.violations.size()) ? ",\n" : "\n";
        }
        out += "  ";
    }
    out += "]\n";
    out += "}\n";
    return out;
}

std::string format_perf_budget_report_summary(const PerfBudgetReport& report) {
    std::ostringstream out;
    out << "\n=== Hardware Performance Regression Budget Gate: "
        << (report.passed ? "PASS" : "FAIL") << " ===\n";
    out << "Hardware : " << (report.hardware.device_name.empty() ? "Unknown" : report.hardware.device_name)
        << " (" << format_hex_u32(report.hardware.vendor_id)
        << ":" << format_hex_u32(report.hardware.device_id)
        << ", backend=" << report.hardware.backend
        << ", arch=" << report.hardware.cpu_arch
        << ", build=" << report.hardware.build_type << ")\n";
    out << "Profile  : " << (report.match.profile_id.empty() ? "(none)" : report.match.profile_id)
        << " [tier=" << to_string(report.match.tier)
        << ", score=" << report.match.score
        << ", time_scale=" << report.applied_time_scale << "x]\n";

    char line_buf[256];
    std::snprintf(line_buf, sizeof(line_buf),
                  "Summary  : %u scene(s), %u passed, %u failed, min_headroom=%.1f%%\n",
                  report.scenes_checked,
                  report.checks_passed,
                  report.checks_failed,
                  report.min_headroom_pct);
    out << line_buf;

    if (!report.error_reason.empty()) {
        out << "Error    : " << report.error_reason << "\n";
    }

    for (const PerfBudgetSceneResult& sr : report.scenes) {
        std::snprintf(line_buf, sizeof(line_buf),
                      "  [%s] scene=%-16s (budget=%s, checks=%zu, min_headroom=%.1f%%)\n",
                      sr.passed ? "PASS" : "FAIL",
                      sr.scene.c_str(),
                      sr.matched_budget_scene.empty() ? "none" : sr.matched_budget_scene.c_str(),
                      sr.checks.size(),
                      sr.min_headroom_pct);
        out << line_buf;
    }

    for (const PerfBudgetMetricCheck& v : report.violations) {
        if (v.kind == PerfBudgetCheckKind::MinimumRequired) {
            std::snprintf(line_buf, sizeof(line_buf), "  [VIOLATION] %s.%s actual=%.0f < required=%.0f\n",
                          v.scene.c_str(), v.metric.c_str(), v.actual, v.limit);
            out << line_buf;
            continue;
        }
        if (v.kind == PerfBudgetCheckKind::Unmeasured) {
            std::snprintf(line_buf, sizeof(line_buf), "  [VIOLATION] %s.%s was not measured (limit=%.4f)\n",
                          v.scene.c_str(), v.metric.c_str(), v.limit);
            out << line_buf;
            continue;
        }
        std::snprintf(line_buf, sizeof(line_buf),
                      "  [VIOLATION] %s.%s actual=%.4f > limit=%.4f (headroom=%.1f%%)\n",
                      v.scene.c_str(),
                      v.metric.c_str(),
                      v.actual,
                      v.limit,
                      v.headroom_pct);
        out << line_buf;
    }

    return out.str();
}

Status write_perf_budget_report_json(const std::filesystem::path& path,
                                     const PerfBudgetReport& report) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Budget report output path is empty"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating parent directory for budget report '" + path.string() + "': " + ec.message()));
        }
    }
    return os_write_file_atomic_durable(path, format_perf_budget_report_json(report), "perf_budget");
}

} // namespace stratum::core
