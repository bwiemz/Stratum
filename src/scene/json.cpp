#include "stratum/scene/json.hpp"
#include "stratum/core/charconv.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

namespace stratum::scene {

namespace {

class JsonParser {
public:
    static constexpr uint32_t kMaxJsonDepth = 512;

    explicit JsonParser(std::string_view src) noexcept : src_(src) {}

    Result<JsonValue> parse() {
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
    char peek() const noexcept {
        return pos_ < src_.size() ? src_[pos_] : '\0';
    }

    char advance() noexcept {
        const char c = src_[pos_++];
        if (c == '\n') {
            ++line_;
            col_ = 1;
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

    std::unexpected<Error> fail(std::string_view msg) const {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("JSON error at line {}, col {}: {}", line_, col_, msg)));
    }

    Result<JsonValue> parse_value() {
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
            return JsonValue(std::move(*s));
        }
        if (c == 't') {
            if (src_.substr(pos_).starts_with("true")) {
                for (int i = 0; i < 4; ++i) advance();
                return JsonValue(true);
            }
            return fail("Invalid literal starting with 't'");
        }
        if (c == 'f') {
            if (src_.substr(pos_).starts_with("false")) {
                for (int i = 0; i < 5; ++i) advance();
                return JsonValue(false);
            }
            return fail("Invalid literal starting with 'f'");
        }
        if (c == 'n') {
            if (src_.substr(pos_).starts_with("null")) {
                for (int i = 0; i < 4; ++i) advance();
                return JsonValue(nullptr);
            }
            return fail("Invalid literal starting with 'n'");
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return fail("Unexpected character");
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    Result<uint32_t> parse_hex4() {
        if (pos_ + 4 > src_.size()) {
            return fail("Incomplete \\uXXXX escape");
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = advance();
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("Invalid hex digit in \\uXXXX escape");
        }
        return val;
    }

    Result<std::string> parse_string() {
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
                if (pos_ >= src_.size()) {
                    return fail("Unterminated escape sequence");
                }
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
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                advance();
                                advance();
                                auto cp2 = parse_hex4();
                                if (!cp2) return std::unexpected(cp2.error());
                                if (*cp2 < 0xDC00u || *cp2 > 0xDFFFu) {
                                    return fail("Invalid UTF-16 low surrogate");
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (*cp2 - 0xDC00u));
                            } else {
                                return fail("Unpaired UTF-16 high surrogate");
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
        return fail("Unterminated string literal");
    }

    Result<JsonValue> parse_number() {
        const size_t start = pos_;
        if (peek() == '-') {
            advance();
        }
        if (pos_ >= src_.size()) {
            return fail("Incomplete number");
        }
        if (peek() == '0') {
            advance();
            if (pos_ < src_.size() && peek() >= '0' && peek() <= '9') {
                return fail("Leading zeros are not allowed in JSON numbers");
            }
        } else if (peek() >= '1' && peek() <= '9') {
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') {
                advance();
            }
        } else {
            return fail("Expected digit in number");
        }

        if (pos_ < src_.size() && peek() == '.') {
            advance();
            if (pos_ >= src_.size() || peek() < '0' || peek() > '9') {
                return fail("Expected digit after decimal point");
            }
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') {
                advance();
            }
        }

        if (pos_ < src_.size() && (peek() == 'e' || peek() == 'E')) {
            advance();
            if (pos_ < src_.size() && (peek() == '+' || peek() == '-')) {
                advance();
            }
            if (pos_ >= src_.size() || peek() < '0' || peek() > '9') {
                return fail("Expected exponent digit");
            }
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') {
                advance();
            }
        }

        double val = 0.0;
        const char* first = src_.data() + start;
        const char* last = src_.data() + pos_;
        auto [ptr, ec] = stratum::core::from_chars_fp(first, last, val);
        if (ec != std::errc{} || ptr != last || !std::isfinite(val)) {
            return fail("Failed to parse numeric literal");
        }
        return JsonValue(val);
    }

    Result<JsonValue> parse_array() {
        if (depth_ >= kMaxJsonDepth) {
            return fail("JSON nesting exceeds maximum depth");
        }
        ++depth_;
        struct DepthGuard {
            uint32_t& d;
            ~DepthGuard() { --d; }
        } guard{depth_};

        advance(); // '['
        JsonValue arr = JsonValue::make_array();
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
            if (pos_ >= src_.size()) {
                return fail("Unterminated array");
            }
            if (peek() == ']') {
                advance();
                return arr;
            }
            if (peek() != ',') {
                return fail("Expected ',' or ']' in array");
            }
            advance();
        }
    }

    Result<JsonValue> parse_object() {
        if (depth_ >= kMaxJsonDepth) {
            return fail("JSON nesting exceeds maximum depth");
        }
        ++depth_;
        struct DepthGuard {
            uint32_t& d;
            ~DepthGuard() { --d; }
        } guard{depth_};

        advance(); // '{'
        JsonValue obj = JsonValue::make_object();
        skip_ws();
        if (peek() == '}') {
            advance();
            return obj;
        }
        while (true) {
            skip_ws();
            if (peek() != '"') {
                return fail("Expected string key in object");
            }
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (peek() != ':') {
                return fail("Expected ':' after object key");
            }
            advance();
            auto val = parse_value();
            if (!val) return val;
            obj.set(*key, std::move(*val));
            skip_ws();
            if (pos_ >= src_.size()) {
                return fail("Unterminated object");
            }
            if (peek() == '}') {
                advance();
                return obj;
            }
            if (peek() != ',') {
                return fail("Expected ',' or '}' in object");
            }
            advance();
        }
    }

    std::string_view src_;
    size_t pos_ = 0;
    size_t line_ = 1;
    size_t col_ = 1;
    uint32_t depth_ = 0;
};

void escape_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += std::format("\\u{:04x}", static_cast<unsigned>(c));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void dump_number(std::string& out, double d) {
    if (!std::isfinite(d)) {
        out += "null";
        return;
    }
    if (d == 0.0) {
        out.push_back('0');
        return;
    }
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), d);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<size_t>(ptr - buf));
    } else {
        out += "0";
    }
}

void dump_impl(std::string& out, const JsonValue& v, int indent, int depth) {
    const bool pretty = indent > 0;
    auto write_indent = [&](int d) {
        if (pretty) {
            out.append(static_cast<size_t>(d * indent), ' ');
        }
    };

    switch (v.type) {
        case JsonValue::Type::Null:
            out += "null";
            break;
        case JsonValue::Type::Bool:
            out += (v.bool_val ? "true" : "false");
            break;
        case JsonValue::Type::Number:
            dump_number(out, v.number_val);
            break;
        case JsonValue::Type::String:
            escape_json_string(out, v.string_val);
            break;
        case JsonValue::Type::Array: {
            if (v.array_val.empty()) {
                out += "[]";
                break;
            }
            out.push_back('[');
            for (size_t i = 0; i < v.array_val.size(); ++i) {
                if (i > 0) {
                    out.push_back(',');
                }
                if (pretty) {
                    out.push_back('\n');
                    write_indent(depth + 1);
                }
                dump_impl(out, v.array_val[i], indent, depth + 1);
            }
            if (pretty) {
                out.push_back('\n');
                write_indent(depth);
            }
            out.push_back(']');
            break;
        }
        case JsonValue::Type::Object: {
            if (v.object_val.empty()) {
                out += "{}";
                break;
            }
            out.push_back('{');
            for (size_t i = 0; i < v.object_val.size(); ++i) {
                if (i > 0) {
                    out.push_back(',');
                }
                if (pretty) {
                    out.push_back('\n');
                    write_indent(depth + 1);
                }
                escape_json_string(out, v.object_val[i].first);
                out += (pretty ? ": " : ":");
                dump_impl(out, v.object_val[i].second, indent, depth + 1);
            }
            if (pretty) {
                out.push_back('\n');
                write_indent(depth);
            }
            out.push_back('}');
            break;
        }
    }
}

} // namespace

Result<JsonValue> parse_json(std::string_view text) {
    JsonParser parser(text);
    return parser.parse();
}

std::string dump_json(const JsonValue& value, int indent) {
    std::string out;
    dump_impl(out, value, indent, 0);
    return out;
}

} // namespace stratum::scene
