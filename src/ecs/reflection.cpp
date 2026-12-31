#include "stratum/ecs/reflection.hpp"
#include "stratum/core/charconv.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_set>

namespace stratum::ecs {

namespace {

[[nodiscard]] bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

[[nodiscard]] std::string_view trim_ws(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
        sv.remove_suffix(1);
    }
    return sv;
}

[[nodiscard]] std::string escape_json_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    out.push_back('"');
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
                    char buf[7]{};
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string format_double_json(double v) {
    if (!std::isfinite(v)) {
        return "0";
    }
    if (v == 0.0) {
        return "0";
    }
    char buf[64]{};
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        return std::string(buf, ptr);
    }
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

[[nodiscard]] std::string format_float_json(float v) {
    if (!std::isfinite(v)) {
        return "0";
    }
    if (v == 0.0f) {
        return "0";
    }
    char buf[48]{};
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        return std::string(buf, ptr);
    }
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
    return std::string(buf);
}

[[nodiscard]] std::string serialize_property_value_json(const PropertyMeta& meta,
                                                        const PropertyValue& val) {
    switch (meta.type) {
        case PropertyType::Bool:
            return val.as_bool() ? "true" : "false";
        case PropertyType::Int32:
            return std::to_string(val.as_int32());
        case PropertyType::UInt32:
            return std::to_string(val.as_uint32());
        case PropertyType::Int64:
            return std::to_string(val.as_int64());
        case PropertyType::UInt64:
            return std::to_string(val.as_uint64());
        case PropertyType::Float:
            return format_float_json(val.as_float());
        case PropertyType::Double:
            return format_double_json(val.as_double());
        case PropertyType::Float2: {
            const Float2 v = val.as_float2();
            return "[" + format_float_json(v.x) + "," + format_float_json(v.y) + "]";
        }
        case PropertyType::Float3: {
            const Float3 v = val.as_float3();
            return "[" + format_float_json(v.x) + "," + format_float_json(v.y) + "," +
                   format_float_json(v.z) + "]";
        }
        case PropertyType::Float4: {
            const Float4 v = val.as_float4();
            return "[" + format_float_json(v.x) + "," + format_float_json(v.y) + "," +
                   format_float_json(v.z) + "," + format_float_json(v.w) + "]";
        }
        case PropertyType::Quat: {
            const Quat q = val.as_quat();
            return "[" + format_float_json(q.x) + "," + format_float_json(q.y) + "," +
                   format_float_json(q.z) + "," + format_float_json(q.w) + "]";
        }
        case PropertyType::String:
        case PropertyType::AssetUri:
            return escape_json_str(val.as_string());
        case PropertyType::Enum: {
            const std::string_view ename = meta.enum_name_for(val.as_int64());
            if (!ename.empty()) {
                return escape_json_str(ename);
            }
            return std::to_string(val.as_int64());
        }
        case PropertyType::Flags:
            return std::to_string(val.as_uint64());
    }
    return "null";
}

// Minimal self-contained JSON value DOM for pure-CPU ecs::reflection (zero stratum_scene dep).
// Uses parallel key/value vectors instead of vector<pair<string, MiniJson>> so MiniJson never
// instantiates std::pair on an incomplete type (portable across GCC, Clang, and MSVC STL).
struct MiniJson {
    enum class Kind : uint8_t { Null, Bool, Int, UInt, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    uint64_t u = 0u;
    double d = 0.0;
    std::string s;
    std::vector<MiniJson> arr;
    std::vector<std::string> obj_keys;
    std::vector<MiniJson> obj_vals;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) noexcept : src_(src) {}

    [[nodiscard]] Result<MiniJson> parse_document() {
        skip_ws();
        auto val = parse_value();
        if (!val) return std::unexpected(val.error());
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing tokens in reflection JSON"));
        }
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    [[nodiscard]] bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4u > src_.size()) return false;
        uint32_t v = 0u;
        for (size_t k = 0; k < 4u; ++k) {
            const char c = src_[pos_ + k];
            uint32_t digit = 0u;
            if (c >= '0' && c <= '9') digit = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') digit = 10u + static_cast<uint32_t>(c - 'a');
            else if (c >= 'A' && c <= 'F') digit = 10u + static_cast<uint32_t>(c - 'A');
            else return false;
            v = (v << 4u) | digit;
        }
        pos_ += 4u;
        out = v;
        return true;
    }

    [[nodiscard]] Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in JSON string"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated escape in JSON string"));
                }
                const char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid \\uXXXX escape in JSON"));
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
                        return std::unexpected(make_error(ErrorCode::ParseError, "Unknown JSON escape sequence"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON string"));
    }

    [[nodiscard]] Result<MiniJson> parse_number() {
        const size_t start = pos_;
        bool neg = false;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
        }
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON fraction"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON exponent"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }

        const std::string_view tok = src_.substr(start, pos_ - start);
        MiniJson mj{};
        if (!is_float) {
            if (!neg) {
                uint64_t uv = 0u;
                const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
                if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
                    mj.kind = MiniJson::Kind::UInt;
                    mj.u = uv;
                    mj.i = static_cast<int64_t>(uv);
                    mj.d = static_cast<double>(uv);
                    return mj;
                }
            } else {
                int64_t iv = 0;
                const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
                if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
                    mj.kind = MiniJson::Kind::Int;
                    mj.i = iv;
                    mj.d = static_cast<double>(iv);
                    return mj;
                }
            }
        }
        double dv = 0.0;
        const auto [ptr, ec] = stratum::core::from_chars_fp(tok.data(), tok.data() + tok.size(), dv);
        if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(dv)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Failed parsing JSON number: " + std::string(tok)));
        }
        mj.kind = MiniJson::Kind::Double;
        mj.d = dv;
        return mj;
    }

    [[nodiscard]] Result<MiniJson> parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of JSON input"));
        }
        const char c = src_[pos_];
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            MiniJson mj{};
            mj.kind = MiniJson::Kind::String;
            mj.s = std::move(*s);
            return mj;
        }
        if (c == '{') {
            ++pos_;
            MiniJson mj{};
            mj.kind = MiniJson::Kind::Object;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return mj;
            }
            while (pos_ < src_.size()) {
                skip_ws();
                auto key = parse_string();
                if (!key) return std::unexpected(key.error());
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in JSON object"));
                }
                ++pos_;
                auto val = parse_value();
                if (!val) return std::unexpected(val.error());
                mj.obj_keys.push_back(std::move(*key));
                mj.obj_vals.push_back(std::move(*val));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == '}') {
                    ++pos_;
                    return mj;
                }
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in JSON object"));
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON object"));
        }
        if (c == '[') {
            ++pos_;
            MiniJson mj{};
            mj.kind = MiniJson::Kind::Array;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return mj;
            }
            while (pos_ < src_.size()) {
                auto val = parse_value();
                if (!val) return std::unexpected(val.error());
                mj.arr.push_back(std::move(*val));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == ']') {
                    ++pos_;
                    return mj;
                }
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in JSON array"));
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON array"));
        }
        if (c == 't' && src_.substr(pos_, 4u) == "true") {
            pos_ += 4u;
            MiniJson mj{};
            mj.kind = MiniJson::Kind::Bool;
            mj.b = true;
            return mj;
        }
        if (c == 'f' && src_.substr(pos_, 5u) == "false") {
            pos_ += 5u;
            MiniJson mj{};
            mj.kind = MiniJson::Kind::Bool;
            mj.b = false;
            return mj;
        }
        if (c == 'n' && src_.substr(pos_, 4u) == "null") {
            pos_ += 4u;
            MiniJson mj{};
            mj.kind = MiniJson::Kind::Null;
            return mj;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected token in JSON"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

[[nodiscard]] bool mini_json_is_number(const MiniJson& j) noexcept {
    return j.kind == MiniJson::Kind::Int || j.kind == MiniJson::Kind::UInt || j.kind == MiniJson::Kind::Double;
}

[[nodiscard]] Result<PropertyValue> mini_json_to_property_value(const PropertyMeta& meta,
                                                                const MiniJson& j) {
    switch (meta.type) {
        case PropertyType::Bool:
            if (j.kind != MiniJson::Kind::Bool) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects boolean"));
            }
            return PropertyValue::make_bool(j.b);
        case PropertyType::Int32:
            if (!mini_json_is_number(j)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects Int32"));
            }
            if (j.kind == MiniJson::Kind::Int) {
                if (j.i < std::numeric_limits<int32_t>::min() || j.i > std::numeric_limits<int32_t>::max()) {
                    return PropertyValue::make_int64(j.i);
                }
                return PropertyValue::make_int32(static_cast<int32_t>(j.i));
            }
            if (j.kind == MiniJson::Kind::UInt) {
                if (j.u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                    return PropertyValue::make_uint64(j.u);
                }
                return PropertyValue::make_int32(static_cast<int32_t>(j.u));
            }
            return PropertyValue::make_double(j.d);
        case PropertyType::UInt32:
            if (!mini_json_is_number(j)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects UInt32"));
            }
            if (j.kind == MiniJson::Kind::UInt) {
                if (j.u > std::numeric_limits<uint32_t>::max()) {
                    return PropertyValue::make_uint64(j.u);
                }
                return PropertyValue::make_uint32(static_cast<uint32_t>(j.u));
            }
            if (j.kind == MiniJson::Kind::Int) {
                return PropertyValue::make_int64(j.i);
            }
            return PropertyValue::make_double(j.d);
        case PropertyType::Int64:
            if (!mini_json_is_number(j)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects Int64"));
            }
            if (j.kind == MiniJson::Kind::Int) return PropertyValue::make_int64(j.i);
            if (j.kind == MiniJson::Kind::UInt) {
                if (j.u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    return PropertyValue::make_int64(static_cast<int64_t>(j.u));
                }
                return PropertyValue::make_uint64(j.u);
            }
            return PropertyValue::make_double(j.d);
        case PropertyType::UInt64:
            if (!mini_json_is_number(j)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects UInt64"));
            }
            if (j.kind == MiniJson::Kind::UInt) return PropertyValue::make_uint64(j.u);
            if (j.kind == MiniJson::Kind::Int) return PropertyValue::make_int64(j.i);
            return PropertyValue::make_double(j.d);
        case PropertyType::Float:
            if (!mini_json_is_number(j)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects Float"));
            }
            return PropertyValue::make_double(j.d);
        case PropertyType::Double:
            if (!mini_json_is_number(j)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects Double"));
            }
            return PropertyValue::make_double(j.d);
        case PropertyType::Float2: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (j.kind != MiniJson::Kind::Array || j.arr.size() != 2u ||
                !mini_json_is_number(j.arr[0]) || !mini_json_is_number(j.arr[1]) ||
                !std::isfinite(j.arr[0].d) || !std::isfinite(j.arr[1].d) ||
                std::fabs(j.arr[0].d) > fmax || std::fabs(j.arr[1].d) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects finite [x,y]"));
            }
            return PropertyValue::make_float2(Float2{static_cast<float>(j.arr[0].d),
                                                     static_cast<float>(j.arr[1].d)});
        }
        case PropertyType::Float3: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (j.kind != MiniJson::Kind::Array || j.arr.size() != 3u ||
                !mini_json_is_number(j.arr[0]) || !mini_json_is_number(j.arr[1]) ||
                !mini_json_is_number(j.arr[2]) ||
                !std::isfinite(j.arr[0].d) || !std::isfinite(j.arr[1].d) || !std::isfinite(j.arr[2].d) ||
                std::fabs(j.arr[0].d) > fmax || std::fabs(j.arr[1].d) > fmax || std::fabs(j.arr[2].d) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects finite [x,y,z]"));
            }
            return PropertyValue::make_float3(Float3{static_cast<float>(j.arr[0].d),
                                                     static_cast<float>(j.arr[1].d),
                                                     static_cast<float>(j.arr[2].d)});
        }
        case PropertyType::Float4: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (j.kind != MiniJson::Kind::Array || j.arr.size() != 4u ||
                !mini_json_is_number(j.arr[0]) || !mini_json_is_number(j.arr[1]) ||
                !mini_json_is_number(j.arr[2]) || !mini_json_is_number(j.arr[3]) ||
                !std::isfinite(j.arr[0].d) || !std::isfinite(j.arr[1].d) ||
                !std::isfinite(j.arr[2].d) || !std::isfinite(j.arr[3].d) ||
                std::fabs(j.arr[0].d) > fmax || std::fabs(j.arr[1].d) > fmax ||
                std::fabs(j.arr[2].d) > fmax || std::fabs(j.arr[3].d) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects finite [x,y,z,w]"));
            }
            return PropertyValue::make_float4(Float4{static_cast<float>(j.arr[0].d),
                                                     static_cast<float>(j.arr[1].d),
                                                     static_cast<float>(j.arr[2].d),
                                                     static_cast<float>(j.arr[3].d)});
        }
        case PropertyType::Quat: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (j.kind != MiniJson::Kind::Array || j.arr.size() != 4u ||
                !mini_json_is_number(j.arr[0]) || !mini_json_is_number(j.arr[1]) ||
                !mini_json_is_number(j.arr[2]) || !mini_json_is_number(j.arr[3]) ||
                !std::isfinite(j.arr[0].d) || !std::isfinite(j.arr[1].d) ||
                !std::isfinite(j.arr[2].d) || !std::isfinite(j.arr[3].d) ||
                std::fabs(j.arr[0].d) > fmax || std::fabs(j.arr[1].d) > fmax ||
                std::fabs(j.arr[2].d) > fmax || std::fabs(j.arr[3].d) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects finite quaternion [x,y,z,w]"));
            }
            return PropertyValue::make_quat(Quat{static_cast<float>(j.arr[0].d),
                                                 static_cast<float>(j.arr[1].d),
                                                 static_cast<float>(j.arr[2].d),
                                                 static_cast<float>(j.arr[3].d)});
        }
        case PropertyType::String:
            if (j.kind != MiniJson::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects string"));
            }
            return PropertyValue::make_string(j.s);
        case PropertyType::AssetUri:
            if (j.kind != MiniJson::Kind::String) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + meta.name + "' expects AssetUri string"));
            }
            return PropertyValue::make_asset_uri(j.s);
        case PropertyType::Enum:
            if (j.kind == MiniJson::Kind::String) {
                return PropertyValue::make_string(j.s);
            }
            if (j.kind == MiniJson::Kind::Int) {
                return PropertyValue::make_enum(j.i);
            }
            if (j.kind == MiniJson::Kind::UInt) {
                if (j.u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Property '" + meta.name + "' Enum ordinal exceeds Int64 range"));
                }
                return PropertyValue::make_enum(static_cast<int64_t>(j.u));
            }
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Property '" + meta.name + "' expects Enum string or integer"));
        case PropertyType::Flags:
            if (j.kind == MiniJson::Kind::String) {
                return PropertyValue::make_string(j.s);
            }
            if (j.kind == MiniJson::Kind::UInt) {
                return PropertyValue::make_flags(j.u);
            }
            if (j.kind == MiniJson::Kind::Int) {
                if (j.i < 0) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Property '" + meta.name + "' flags cannot be negative"));
                }
                return PropertyValue::make_flags(static_cast<uint64_t>(j.i));
            }
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Property '" + meta.name + "' expects Flags mask or string"));
    }
    return std::unexpected(make_error(ErrorCode::ValidationError, "Unsupported property type"));
}

[[nodiscard]] Result<double> extract_numeric_double(const PropertyValue& input, std::string_view prop_name) {
    switch (input.type) {
        case PropertyType::Int32:
        case PropertyType::Int64:
        case PropertyType::Enum:
            return static_cast<double>(input.int_val);
        case PropertyType::UInt32:
        case PropertyType::UInt64:
        case PropertyType::Flags:
            return static_cast<double>(input.uint_val);
        case PropertyType::Float:
        case PropertyType::Double:
            if (!std::isfinite(input.double_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Property '" + std::string(prop_name) + "' must be finite"));
            }
            return input.double_val;
        default:
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Property '" + std::string(prop_name) + "' expects numeric value"));
    }
}

[[nodiscard]] Status apply_double_range(const PropertyMeta& meta,
                                        double& v,
                                        RangePolicy policy) {
    if (!std::isfinite(v)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + meta.name + "' value must be finite"));
    }
    if (!meta.has_range) {
        return {};
    }
    if (!std::isfinite(meta.min_val) || !std::isfinite(meta.max_val) || meta.min_val > meta.max_val) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + meta.name + "' has invalid range metadata"));
    }
    if (v < meta.min_val || v > meta.max_val) {
        if (policy == RangePolicy::Reject) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Property '{}' value {} out of range [{}, {}]",
                            meta.name, v, meta.min_val, meta.max_val)));
        }
        v = std::clamp(v, meta.min_val, meta.max_val);
    }
    return {};
}

constexpr double kInt64MinDouble = -0x1p63;     // -2^63 (exact IEEE-754)
constexpr double kInt64MaxExclDouble = 0x1p63;  // +2^63 (strictly > INT64_MAX)
constexpr double kUInt64MaxExclDouble = 0x1p64; // +2^64 (strictly > UINT64_MAX)

[[nodiscard]] int64_t clamp_double_to_int64(double v) noexcept {
    if (v <= kInt64MinDouble) {
        return std::numeric_limits<int64_t>::min();
    }
    if (v >= kInt64MaxExclDouble) {
        return std::numeric_limits<int64_t>::max();
    }
    return static_cast<int64_t>(std::round(v));
}

[[nodiscard]] uint64_t clamp_double_to_uint64(double v) noexcept {
    if (v <= 0.0) {
        return 0ULL;
    }
    if (v >= kUInt64MaxExclDouble) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::round(v));
}

[[nodiscard]] Result<int64_t> apply_int64_range(const PropertyMeta& meta,
                                                int64_t iv,
                                                RangePolicy policy) {
    if (!meta.has_range) {
        return iv;
    }
    if (!std::isfinite(meta.min_val) || !std::isfinite(meta.max_val) || meta.min_val > meta.max_val) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + meta.name + "' has invalid range metadata"));
    }
    // Exact integer lower-bound comparison (avoids double-rounding precision loss above 2^53)
    if (meta.min_val >= kInt64MaxExclDouble) {
        if (policy == RangePolicy::Reject) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Property '{}' value {} out of range [{}, {}]",
                            meta.name, iv, meta.min_val, meta.max_val)));
        }
        return std::numeric_limits<int64_t>::max();
    }
    if (meta.min_val > kInt64MinDouble) {
        const double ceil_min = std::ceil(meta.min_val);
        const int64_t lo = (ceil_min >= kInt64MaxExclDouble)
            ? std::numeric_limits<int64_t>::max()
            : static_cast<int64_t>(ceil_min);
        if (iv < lo) {
            if (policy == RangePolicy::Reject) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Property '{}' value {} out of range [{}, {}]",
                                meta.name, iv, meta.min_val, meta.max_val)));
            }
            return clamp_double_to_int64(meta.min_val);
        }
    }
    // Exact integer upper-bound comparison
    if (meta.max_val < kInt64MinDouble) {
        if (policy == RangePolicy::Reject) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Property '{}' value {} out of range [{}, {}]",
                            meta.name, iv, meta.min_val, meta.max_val)));
        }
        return std::numeric_limits<int64_t>::min();
    }
    if (meta.max_val < kInt64MaxExclDouble) {
        const int64_t hi = static_cast<int64_t>(std::floor(meta.max_val));
        if (iv > hi) {
            if (policy == RangePolicy::Reject) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Property '{}' value {} out of range [{}, {}]",
                                meta.name, iv, meta.min_val, meta.max_val)));
            }
            return clamp_double_to_int64(meta.max_val);
        }
    }
    return iv;
}

[[nodiscard]] Result<uint64_t> apply_uint64_range(const PropertyMeta& meta,
                                                  uint64_t uv,
                                                  RangePolicy policy) {
    if (!meta.has_range) {
        return uv;
    }
    if (!std::isfinite(meta.min_val) || !std::isfinite(meta.max_val) || meta.min_val > meta.max_val) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + meta.name + "' has invalid range metadata"));
    }
    if (meta.min_val >= kUInt64MaxExclDouble) {
        if (policy == RangePolicy::Reject) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Property '{}' value {} out of range [{}, {}]",
                            meta.name, uv, meta.min_val, meta.max_val)));
        }
        return std::numeric_limits<uint64_t>::max();
    }
    if (meta.min_val > 0.0) {
        const double ceil_min = std::ceil(meta.min_val);
        const uint64_t lo = (ceil_min >= kUInt64MaxExclDouble)
            ? std::numeric_limits<uint64_t>::max()
            : static_cast<uint64_t>(ceil_min);
        if (uv < lo) {
            if (policy == RangePolicy::Reject) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Property '{}' value {} out of range [{}, {}]",
                                meta.name, uv, meta.min_val, meta.max_val)));
            }
            return clamp_double_to_uint64(meta.min_val);
        }
    }
    if (meta.max_val < 0.0) {
        if (policy == RangePolicy::Reject) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Property '{}' value {} out of range [{}, {}]",
                            meta.name, uv, meta.min_val, meta.max_val)));
        }
        return 0ULL;
    }
    if (meta.max_val < kUInt64MaxExclDouble) {
        const uint64_t hi = static_cast<uint64_t>(std::floor(meta.max_val));
        if (uv > hi) {
            if (policy == RangePolicy::Reject) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Property '{}' value {} out of range [{}, {}]",
                                meta.name, uv, meta.min_val, meta.max_val)));
            }
            return clamp_double_to_uint64(meta.max_val);
        }
    }
    return uv;
}

[[nodiscard]] Status apply_float_range(const PropertyMeta& meta,
                                       float& v,
                                       RangePolicy policy) {
    if (!std::isfinite(v)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + meta.name + "' component must be finite"));
    }
    if (!meta.has_range) {
        return {};
    }
    if (!std::isfinite(meta.min_val) || !std::isfinite(meta.max_val) || meta.min_val > meta.max_val) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + meta.name + "' has invalid range metadata"));
    }
    const double dv = static_cast<double>(v);
    if (dv < meta.min_val || dv > meta.max_val) {
        if (policy == RangePolicy::Reject) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Property '{}' component {} out of range [{}, {}]",
                            meta.name, dv, meta.min_val, meta.max_val)));
        }
        const double fmax = static_cast<double>(std::numeric_limits<float>::max());
        const double clamped = std::clamp(std::clamp(dv, meta.min_val, meta.max_val), -fmax, fmax);
        v = static_cast<float>(clamped);
    }
    return {};
}

std::once_flag g_builtin_reflection_once;

void register_builtins_into(TypeRegistry& reg) {
    auto add = [&](ComponentTypeDesc d) {
        (void)reg.register_type(std::move(d), true);
    };

    // 0. NameComponent (custom getter/setter for fixed char[64] array!)
    {
        ComponentBuilder<NameComponent> b("NameComponent", "Name", "Core", 1u, "name");
        b.custom_property(
            "name",
            PropertyType::String,
            0u,
            sizeof(NameComponent::name),
            [](const void* comp) -> Result<PropertyValue> {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null NameComponent"));
                const auto* nc = static_cast<const NameComponent*>(comp);
                return PropertyValue::make_string(std::string(nc->view()));
            },
            [](void* comp, const PropertyValue& val) -> Status {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null NameComponent"));
                auto* nc = static_cast<NameComponent*>(comp);
                nc->set_name(val.as_string());
                return {};
            },
            PropertyAttr{
                .display_name = "Name",
                .category = "Core",
                .tooltip = "Entity debug display name (max 63 chars)"
            });
        add(b.build());
    }

    // 1. TransformComponent (custom setters ensure dirty = true on every reflected mutation)
    {
        ComponentBuilder<TransformComponent> b("TransformComponent", "Transform", "Core", 1u, "transform");
        b.custom_property(
            "position",
            PropertyType::Float3,
            offsetof(TransformComponent, position),
            sizeof(TransformComponent::position),
            [](const void* comp) -> Result<PropertyValue> {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null TransformComponent"));
                return PropertyValue::make_float3(static_cast<const TransformComponent*>(comp)->position);
            },
            [](void* comp, const PropertyValue& val) -> Status {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null TransformComponent"));
                auto* tf = static_cast<TransformComponent*>(comp);
                tf->position = val.as_float3();
                tf->dirty = true;
                return {};
            },
            PropertyAttr{
                .display_name = "Position", .category = "Transform",
                .tooltip = "Local translation in meters", .replicated = true, .step = 0.05
            });
        b.custom_property(
            "rotation",
            PropertyType::Quat,
            offsetof(TransformComponent, rotation),
            sizeof(TransformComponent::rotation),
            [](const void* comp) -> Result<PropertyValue> {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null TransformComponent"));
                return PropertyValue::make_quat(static_cast<const TransformComponent*>(comp)->rotation);
            },
            [](void* comp, const PropertyValue& val) -> Status {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null TransformComponent"));
                auto* tf = static_cast<TransformComponent*>(comp);
                tf->rotation = val.as_quat();
                tf->dirty = true;
                return {};
            },
            PropertyAttr{
                .display_name = "Rotation", .category = "Transform",
                .tooltip = "Local orientation quaternion (x, y, z, w)", .replicated = true, .step = 0.01
            });
        b.custom_property(
            "scale",
            PropertyType::Float3,
            offsetof(TransformComponent, scale),
            sizeof(TransformComponent::scale),
            [](const void* comp) -> Result<PropertyValue> {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null TransformComponent"));
                return PropertyValue::make_float3(static_cast<const TransformComponent*>(comp)->scale);
            },
            [](void* comp, const PropertyValue& val) -> Status {
                if (!comp) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null TransformComponent"));
                auto* tf = static_cast<TransformComponent*>(comp);
                tf->scale = val.as_float3();
                tf->dirty = true;
                return {};
            },
            PropertyAttr{
                .display_name = "Scale", .category = "Transform",
                .tooltip = "Local non-uniform scale factor", .replicated = true,
                .has_range = true, .min_val = 0.001, .max_val = 10000.0, .step = 0.02
            });
        b.property("dirty", &TransformComponent::dirty, PropertyAttr{
            .display_name = "Dirty", .category = "Runtime",
            .tooltip = "Internal transform propagation dirty flag",
            .read_only = true, .serializable = false, .inspectable = true
        });
        add(b.build());
    }

    // 2. MeshRendererComponent
    {
        ComponentBuilder<MeshRendererComponent> b("MeshRendererComponent", "Mesh Renderer", "Rendering", 1u, "mesh_renderer");
        b.property("mesh_asset_id", &MeshRendererComponent::mesh_asset_id, PropertyAttr{
            .display_name = "Mesh Asset ID", .category = "Mesh",
            .tooltip = "Registered mesh asset handle ID"
        });
        b.property("bounds_min", &MeshRendererComponent::bounds_min, PropertyAttr{
            .display_name = "Bounds Min", .category = "Bounds",
            .tooltip = "Local-space AABB minimum corner",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("bounds_max", &MeshRendererComponent::bounds_max, PropertyAttr{
            .display_name = "Bounds Max", .category = "Bounds",
            .tooltip = "Local-space AABB maximum corner",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("visible", &MeshRendererComponent::visible, PropertyAttr{
            .display_name = "Visible", .category = "Rendering",
            .tooltip = "Whether the mesh participates in scene rendering"
        });
        b.property("lod_bias", &MeshRendererComponent::lod_bias, PropertyAttr{
            .display_name = "LOD Bias", .category = "Rendering",
            .tooltip = "Integer mesh LOD bias offset",
            .has_range = true, .min_val = 0.0, .max_val = 8.0, .step = 1.0
        });
        b.property("cast_shadows", &MeshRendererComponent::cast_shadows, PropertyAttr{
            .display_name = "Cast Shadows", .category = "Rendering",
            .tooltip = "Whether this mesh casts shadow map geometry"
        });
        add(b.build());
    }

    // 3. MaterialComponent
    {
        ComponentBuilder<MaterialComponent> b("MaterialComponent", "Material", "Rendering", 1u, "material");
        b.property("base_color", &MaterialComponent::base_color, PropertyAttr{
            .display_name = "Base Color", .category = "Surface",
            .tooltip = "Linear RGBA base albedo factor",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("metallic", &MaterialComponent::metallic, PropertyAttr{
            .display_name = "Metallic", .category = "Surface",
            .tooltip = "Metallic conductor factor (0 = dielectric, 1 = metal)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("roughness", &MaterialComponent::roughness, PropertyAttr{
            .display_name = "Roughness", .category = "Surface",
            .tooltip = "Microfacet surface roughness",
            .has_range = true, .min_val = 0.01, .max_val = 1.0, .step = 0.01
        });
        b.property("emissive", &MaterialComponent::emissive, PropertyAttr{
            .display_name = "Emissive", .category = "Surface",
            .tooltip = "HDR emissive radiance multiplier",
            .has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 0.1
        });
        b.property("emissive_color", &MaterialComponent::emissive_color, PropertyAttr{
            .display_name = "Emissive Color", .category = "Surface",
            .tooltip = "RGB emissive chromaticity factor ([0,0,0] = legacy albedo tint)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("flags", &MaterialComponent::flags, PropertyType::Flags, PropertyAttr{
            .display_name = "Material Flags", .category = "Advanced",
            .tooltip = "Bitmask of shader feature flags"
        });
        b.property("albedo_tex_id", &MaterialComponent::albedo_tex_id, PropertyAttr{
            .display_name = "Albedo Tex ID", .category = "Textures",
            .tooltip = "Albedo texture asset ID"
        });
        b.property("normal_tex_id", &MaterialComponent::normal_tex_id, PropertyAttr{
            .display_name = "Normal Tex ID", .category = "Textures",
            .tooltip = "Tangent-space normal texture asset ID"
        });
        b.property("orm_tex_id", &MaterialComponent::orm_tex_id, PropertyAttr{
            .display_name = "ORM Tex ID", .category = "Textures",
            .tooltip = "Occlusion/Roughness/Metallic texture asset ID"
        });
        b.property("emissive_tex_id", &MaterialComponent::emissive_tex_id, PropertyAttr{
            .display_name = "Emissive Tex ID", .category = "Textures",
            .tooltip = "Emissive texture asset ID"
        });
        b.property("clearcoat", &MaterialComponent::clearcoat, PropertyAttr{
            .display_name = "Clearcoat", .category = "Extensions",
            .tooltip = "Clearcoat top layer intensity",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("clearcoat_roughness", &MaterialComponent::clearcoat_roughness, PropertyAttr{
            .display_name = "Clearcoat Roughness", .category = "Extensions",
            .tooltip = "Clearcoat microfacet roughness",
            .has_range = true, .min_val = 0.01, .max_val = 1.0, .step = 0.01
        });
        b.property("sheen", &MaterialComponent::sheen, PropertyAttr{
            .display_name = "Sheen", .category = "Extensions",
            .tooltip = "Cloth/velvet sheen intensity",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("sheen_color", &MaterialComponent::sheen_color, PropertyAttr{
            .display_name = "Sheen Color", .category = "Extensions",
            .tooltip = "Cloth/velvet sheen tint RGB",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("subsurface", &MaterialComponent::subsurface, PropertyAttr{
            .display_name = "Subsurface", .category = "Extensions",
            .tooltip = "Subsurface scattering weight",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("subsurface_color", &MaterialComponent::subsurface_color, PropertyAttr{
            .display_name = "Subsurface Color", .category = "Extensions",
            .tooltip = "Subsurface transmission tint RGB",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("alpha_mode", &MaterialComponent::alpha_mode, PropertyType::Enum, PropertyAttr{
            .display_name = "Alpha Mode", .category = "Transparency",
            .tooltip = "Transparency blending mode",
            .enum_entries = {{"Opaque", 0, "Opaque"}, {"Mask", 1, "Alpha Mask"}, {"Blend", 2, "Alpha Blend"}}
        });
        b.property("alpha_cutoff", &MaterialComponent::alpha_cutoff, PropertyAttr{
            .display_name = "Alpha Cutoff", .category = "Transparency",
            .tooltip = "Alpha discard threshold in Mask mode",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("custom_material_id", &MaterialComponent::custom_material_id, PropertyAttr{
            .display_name = "Custom Material ID", .category = "Advanced",
            .tooltip = "Compiled visual material graph pipeline ID"
        });
        b.property("virtual_tex_id", &MaterialComponent::virtual_tex_id, PropertyAttr{
            .display_name = "Virtual Tex ID", .category = "Textures",
            .tooltip = "Virtual texture asset ID"
        });
        add(b.build());
    }

    // 4. CameraComponent
    {
        ComponentBuilder<CameraComponent> b("CameraComponent", "Camera", "Rendering", 1u, "camera");
        b.property("fov_y_deg", &CameraComponent::fov_y_deg, PropertyAttr{
            .display_name = "FOV Y (deg)", .category = "Projection",
            .tooltip = "Vertical field of view in degrees",
            .has_range = true, .min_val = 5.0, .max_val = 170.0, .step = 1.0
        });
        b.property("near_z", &CameraComponent::near_z, PropertyAttr{
            .display_name = "Near Plane", .category = "Projection",
            .tooltip = "Near clipping plane distance in meters",
            .has_range = true, .min_val = 0.001, .max_val = 100.0, .step = 0.01
        });
        b.property("far_z", &CameraComponent::far_z, PropertyAttr{
            .display_name = "Far Plane", .category = "Projection",
            .tooltip = "Far clipping plane distance in meters",
            .has_range = true, .min_val = 1.0, .max_val = 100000.0, .step = 10.0
        });
        b.property("primary", &CameraComponent::primary, PropertyAttr{
            .display_name = "Primary", .category = "Camera",
            .tooltip = "Marks this camera as the active viewport camera"
        });
        add(b.build());
    }

    // 5. DirectionalLightComponent
    {
        ComponentBuilder<DirectionalLightComponent> b("DirectionalLightComponent", "Directional Light", "Lighting", 1u, "directional_light");
        b.property("direction", &DirectionalLightComponent::direction, PropertyAttr{
            .display_name = "Direction", .category = "Lighting",
            .tooltip = "World-space light travel direction vector", .step = 0.05
        });
        b.property("color", &DirectionalLightComponent::color, PropertyAttr{
            .display_name = "Color", .category = "Lighting",
            .tooltip = "Linear RGB light emission color",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.02
        });
        b.property("intensity", &DirectionalLightComponent::intensity, PropertyAttr{
            .display_name = "Intensity", .category = "Lighting",
            .tooltip = "Illuminance scale factor",
            .has_range = true, .min_val = 0.0, .max_val = 1000.0, .step = 0.1
        });
        b.property("cast_shadows", &DirectionalLightComponent::cast_shadows, PropertyAttr{
            .display_name = "Cast Shadows", .category = "Shadows",
            .tooltip = "Enable cascaded shadow maps for this directional light"
        });
        add(b.build());
    }

    // 6. PointLightComponent
    {
        ComponentBuilder<PointLightComponent> b("PointLightComponent", "Point Light", "Lighting", 1u, "point_light");
        b.property("color", &PointLightComponent::color, PropertyAttr{
            .display_name = "Color", .category = "Lighting",
            .tooltip = "Linear RGB point light color",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.02
        });
        b.property("intensity", &PointLightComponent::intensity, PropertyAttr{
            .display_name = "Intensity", .category = "Lighting",
            .tooltip = "Luminous intensity in candelas",
            .has_range = true, .min_val = 0.0, .max_val = 10000.0, .step = 0.25
        });
        b.property("range", &PointLightComponent::range, PropertyAttr{
            .display_name = "Range", .category = "Lighting",
            .tooltip = "Maximum attenuation radius in meters",
            .has_range = true, .min_val = 0.01, .max_val = 1000.0, .step = 0.5
        });
        b.property("cast_shadows", &PointLightComponent::cast_shadows, PropertyAttr{
            .display_name = "Cast Shadows", .category = "Shadows",
            .tooltip = "Enable omnidirectional shadow casting"
        });
        add(b.build());
    }

    // 7. SpotLightComponent
    {
        ComponentBuilder<SpotLightComponent> b("SpotLightComponent", "Spot Light", "Lighting", 1u, "spot_light");
        b.property("direction", &SpotLightComponent::direction, PropertyAttr{
            .display_name = "Direction", .category = "Lighting",
            .tooltip = "World-space spot cone direction", .step = 0.05
        });
        b.property("color", &SpotLightComponent::color, PropertyAttr{
            .display_name = "Color", .category = "Lighting",
            .tooltip = "Linear RGB spot light color",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.02
        });
        b.property("intensity", &SpotLightComponent::intensity, PropertyAttr{
            .display_name = "Intensity", .category = "Lighting",
            .tooltip = "Luminous intensity",
            .has_range = true, .min_val = 0.0, .max_val = 10000.0, .step = 0.25
        });
        b.property("range", &SpotLightComponent::range, PropertyAttr{
            .display_name = "Range", .category = "Lighting",
            .tooltip = "Maximum cone attenuation distance in meters",
            .has_range = true, .min_val = 0.01, .max_val = 1000.0, .step = 0.5
        });
        b.property("inner_cone_deg", &SpotLightComponent::inner_cone_deg, PropertyAttr{
            .display_name = "Inner Cone (deg)", .category = "Cone",
            .tooltip = "Full-intensity inner half-angle in degrees",
            .has_range = true, .min_val = 0.1, .max_val = 89.0, .step = 1.0
        });
        b.property("outer_cone_deg", &SpotLightComponent::outer_cone_deg, PropertyAttr{
            .display_name = "Outer Cone (deg)", .category = "Cone",
            .tooltip = "Falloff cutoff outer half-angle in degrees",
            .has_range = true, .min_val = 0.5, .max_val = 89.5, .step = 1.0
        });
        b.property("cast_shadows", &SpotLightComponent::cast_shadows, PropertyAttr{
            .display_name = "Cast Shadows", .category = "Shadows",
            .tooltip = "Enable spot shadow map casting"
        });
        add(b.build());
    }

    // 8. RigidBodyDescComponent
    {
        ComponentBuilder<RigidBodyDescComponent> b("RigidBodyDescComponent", "Rigid Body", "Physics", 1u, "rigid_body");
        b.property("type", &RigidBodyDescComponent::type, PropertyType::Enum, PropertyAttr{
            .display_name = "Body Type", .category = "Physics",
            .tooltip = "Static, Dynamic, or Kinematic simulation mode",
            .enum_entries = {{"Static", 0, "Static"}, {"Dynamic", 1, "Dynamic"}, {"Kinematic", 2, "Kinematic"}}
        });
        b.property("mass", &RigidBodyDescComponent::mass, PropertyAttr{
            .display_name = "Mass", .category = "Physics",
            .tooltip = "Body mass in kilograms",
            .has_range = true, .min_val = 0.0, .max_val = 100000.0, .step = 0.1
        });
        b.property("restitution", &RigidBodyDescComponent::restitution, PropertyAttr{
            .display_name = "Restitution", .category = "Physics",
            .tooltip = "Bounciness coefficient (0 = inelastic, 1 = elastic)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.02
        });
        b.property("friction", &RigidBodyDescComponent::friction, PropertyAttr{
            .display_name = "Friction", .category = "Physics",
            .tooltip = "Coulomb contact friction coefficient",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05
        });
        b.property("linear_damping", &RigidBodyDescComponent::linear_damping, PropertyAttr{
            .display_name = "Linear Damping", .category = "Physics",
            .tooltip = "Linear velocity drag factor",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.01
        });
        b.property("angular_damping", &RigidBodyDescComponent::angular_damping, PropertyAttr{
            .display_name = "Angular Damping", .category = "Physics",
            .tooltip = "Angular velocity drag factor",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.01
        });
        b.property("linear_velocity", &RigidBodyDescComponent::linear_velocity, PropertyAttr{
            .display_name = "Linear Velocity", .category = "Motion",
            .tooltip = "World-space linear velocity (m/s)", .replicated = true
        });
        b.property("angular_velocity", &RigidBodyDescComponent::angular_velocity, PropertyAttr{
            .display_name = "Angular Velocity", .category = "Motion",
            .tooltip = "World-space angular velocity (rad/s)", .replicated = true
        });
        b.property("body_handle", &RigidBodyDescComponent::body_handle, PropertyAttr{
            .display_name = "Body Handle", .category = "Runtime",
            .tooltip = "Runtime PhysicsWorld body slot handle",
            .read_only = true, .serializable = false, .inspectable = true
        });
        add(b.build());
    }

    // 9. ColliderDescComponent
    {
        ComponentBuilder<ColliderDescComponent> b("ColliderDescComponent", "Collider", "Physics", 1u, "collider");
        b.property("shape", &ColliderDescComponent::shape, PropertyType::Enum, PropertyAttr{
            .display_name = "Shape", .category = "Collider",
            .tooltip = "Collision primitive geometry type",
            .enum_entries = {
                {"Sphere", 0, "Sphere"},
                {"Box", 1, "Box"},
                {"Capsule", 2, "Capsule"},
                {"Plane", 3, "Plane"},
                {"Heightfield", 4, "Heightfield"}
            }
        });
        b.property("half_extents", &ColliderDescComponent::half_extents, PropertyAttr{
            .display_name = "Half Extents", .category = "Collider",
            .tooltip = "Half-size along X/Y/Z for Box shapes",
            .has_range = true, .min_val = 0.001, .max_val = 10000.0, .step = 0.05
        });
        b.property("radius", &ColliderDescComponent::radius, PropertyAttr{
            .display_name = "Radius", .category = "Collider",
            .tooltip = "Radius for Sphere/Capsule shapes",
            .has_range = true, .min_val = 0.001, .max_val = 10000.0, .step = 0.05
        });
        b.property("half_height", &ColliderDescComponent::half_height, PropertyAttr{
            .display_name = "Half Height", .category = "Collider",
            .tooltip = "Cylinder half-height for Capsule shapes",
            .has_range = true, .min_val = 0.001, .max_val = 10000.0, .step = 0.05
        });
        b.property("plane_normal", &ColliderDescComponent::plane_normal, PropertyAttr{
            .display_name = "Plane Normal", .category = "Collider",
            .tooltip = "Unit normal for Plane colliders"
        });
        b.property("plane_offset", &ColliderDescComponent::plane_offset, PropertyAttr{
            .display_name = "Plane Offset", .category = "Collider",
            .tooltip = "Signed distance offset for Plane colliders"
        });
        b.property("collision_layer", &ColliderDescComponent::collision_layer, PropertyType::Flags, PropertyAttr{
            .display_name = "Collision Layer", .category = "Filtering",
            .tooltip = "Bitmask identifying this collider's layer(s)"
        });
        b.property("collision_mask", &ColliderDescComponent::collision_mask, PropertyType::Flags, PropertyAttr{
            .display_name = "Collision Mask", .category = "Filtering",
            .tooltip = "Bitmask of layers this collider interacts with"
        });
        b.property("is_trigger", &ColliderDescComponent::is_trigger, PropertyAttr{
            .display_name = "Is Trigger", .category = "Collider",
            .tooltip = "Generate overlap trigger events without solid collision response"
        });
        b.property("enable_ccd", &ColliderDescComponent::enable_ccd, PropertyAttr{
            .display_name = "Enable CCD", .category = "Collider",
            .tooltip = "Enable continuous collision detection for fast-moving bodies"
        });
        add(b.build());
    }

    // 10. CharacterControllerComponent
    {
        ComponentBuilder<CharacterControllerComponent> b("CharacterControllerComponent", "Character Controller", "Physics", 1u, "character_controller");
        b.property("radius", &CharacterControllerComponent::radius, PropertyAttr{
            .display_name = "Radius", .category = "Capsule",
            .tooltip = "Character capsule radius in meters",
            .has_range = true, .min_val = 0.05, .max_val = 10.0, .step = 0.02
        });
        b.property("half_height", &CharacterControllerComponent::half_height, PropertyAttr{
            .display_name = "Half Height", .category = "Capsule",
            .tooltip = "Character capsule cylindrical half-height",
            .has_range = true, .min_val = 0.05, .max_val = 10.0, .step = 0.02
        });
        b.property("max_slope_deg", &CharacterControllerComponent::max_slope_deg, PropertyAttr{
            .display_name = "Max Slope (deg)", .category = "Movement",
            .tooltip = "Maximum walkable slope angle in degrees",
            .has_range = true, .min_val = 0.0, .max_val = 89.0, .step = 1.0
        });
        b.property("step_height", &CharacterControllerComponent::step_height, PropertyAttr{
            .display_name = "Step Height", .category = "Movement",
            .tooltip = "Maximum automatic stair step-up height in meters",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.02
        });
        b.property("skin_width", &CharacterControllerComponent::skin_width, PropertyAttr{
            .display_name = "Skin Width", .category = "Movement",
            .tooltip = "Collision margin to avoid numerical tunneling",
            .has_range = true, .min_val = 0.001, .max_val = 0.5, .step = 0.005
        });
        b.property("collision_layer", &CharacterControllerComponent::collision_layer, PropertyType::Flags, PropertyAttr{
            .display_name = "Collision Layer", .category = "Filtering",
            .tooltip = "Character collision layer bitmask"
        });
        b.property("collision_mask", &CharacterControllerComponent::collision_mask, PropertyType::Flags, PropertyAttr{
            .display_name = "Collision Mask", .category = "Filtering",
            .tooltip = "Character collision interaction mask"
        });
        b.property("velocity", &CharacterControllerComponent::velocity, PropertyAttr{
            .display_name = "Velocity", .category = "Movement",
            .tooltip = "Current character controller velocity (m/s)"
        });
        b.property("ground_normal", &CharacterControllerComponent::ground_normal, PropertyAttr{
            .display_name = "Ground Normal", .category = "Runtime",
            .tooltip = "Surface normal beneath character",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("grounded", &CharacterControllerComponent::grounded, PropertyAttr{
            .display_name = "Grounded", .category = "Runtime",
            .tooltip = "True when supported by walkable ground",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("hit_ceiling", &CharacterControllerComponent::hit_ceiling, PropertyAttr{
            .display_name = "Hit Ceiling", .category = "Runtime",
            .tooltip = "True when upward motion contacted a ceiling",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("hit_wall", &CharacterControllerComponent::hit_wall, PropertyAttr{
            .display_name = "Hit Wall", .category = "Runtime",
            .tooltip = "True when lateral motion contacted a steep wall",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("stepped_up", &CharacterControllerComponent::stepped_up, PropertyAttr{
            .display_name = "Stepped Up", .category = "Runtime",
            .tooltip = "True if controller climbed a stair step on the last tick",
            .read_only = true, .serializable = false, .inspectable = true
        });
        add(b.build());
    }

    // 11. AudioSourceComponent
    {
        ComponentBuilder<AudioSourceComponent> b("AudioSourceComponent", "Audio Source", "Audio", 1u, "audio_source");
        b.property("clip_id", &AudioSourceComponent::clip_id, PropertyAttr{
            .display_name = "Clip ID", .category = "Audio",
            .tooltip = "Registered audio clip asset ID"
        });
        b.property("volume", &AudioSourceComponent::volume, PropertyAttr{
            .display_name = "Volume", .category = "Audio",
            .tooltip = "Linear gain multiplier",
            .has_range = true, .min_val = 0.0, .max_val = 4.0, .step = 0.05
        });
        b.property("pitch", &AudioSourceComponent::pitch, PropertyAttr{
            .display_name = "Pitch", .category = "Audio",
            .tooltip = "Playback pitch / rate multiplier",
            .has_range = true, .min_val = 0.1, .max_val = 4.0, .step = 0.05
        });
        b.property("min_distance", &AudioSourceComponent::min_distance, PropertyAttr{
            .display_name = "Min Distance", .category = "Spatial",
            .tooltip = "Reference distance for full spatial volume",
            .has_range = true, .min_val = 0.01, .max_val = 1000.0, .step = 0.25
        });
        b.property("max_distance", &AudioSourceComponent::max_distance, PropertyAttr{
            .display_name = "Max Distance", .category = "Spatial",
            .tooltip = "Maximum attenuation cutoff distance",
            .has_range = true, .min_val = 0.1, .max_val = 10000.0, .step = 1.0
        });
        b.property("looping", &AudioSourceComponent::looping, PropertyAttr{
            .display_name = "Looping", .category = "Audio",
            .tooltip = "Loop audio playback continuously"
        });
        b.property("spatial", &AudioSourceComponent::spatial, PropertyAttr{
            .display_name = "Spatial 3D", .category = "Spatial",
            .tooltip = "Enable 3D distance attenuation and stereo panning"
        });
        b.property("playing", &AudioSourceComponent::playing, PropertyAttr{
            .display_name = "Playing", .category = "Audio",
            .tooltip = "Playback active flag"
        });
        b.property("streamed", &AudioSourceComponent::streamed, PropertyAttr{
            .display_name = "Streamed", .category = "Audio",
            .tooltip = "Stream decoded PCM chunks from disk instead of preloading"
        });
        b.property("voice_handle", &AudioSourceComponent::voice_handle, PropertyAttr{
            .display_name = "Voice Handle", .category = "Runtime",
            .tooltip = "Active audio mixer voice slot",
            .read_only = true, .serializable = false, .inspectable = true
        });
        add(b.build());
    }

    // 12. ScriptComponent
    {
        ComponentBuilder<ScriptComponent> b("ScriptComponent", "Script", "Scripting", 1u, "script");
        b.property("script_id", &ScriptComponent::script_id, PropertyAttr{
            .display_name = "Script ID", .category = "Scripting",
            .tooltip = "Registered script or compiled Blueprint asset ID"
        });
        b.property("instance_handle", &ScriptComponent::instance_handle, PropertyAttr{
            .display_name = "Instance Handle", .category = "Runtime",
            .tooltip = "Runtime ScriptSystem VM instance handle",
            .read_only = true, .serializable = false, .inspectable = true
        });
        b.property("enabled", &ScriptComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Scripting",
            .tooltip = "Whether lifecycle hooks execute for this script instance"
        });
        add(b.build());
    }

    // 13. NavAgentComponent
    {
        ComponentBuilder<NavAgentComponent> b("NavAgentComponent", "Nav Agent", "Navigation", 1u, "nav_agent");
        b.property("radius", &NavAgentComponent::radius, PropertyAttr{
            .display_name = "Radius", .category = "Navigation",
            .tooltip = "Crowd avoidance cylinder radius in meters",
            .has_range = true, .min_val = 0.05, .max_val = 10.0, .step = 0.05
        });
        b.property("height", &NavAgentComponent::height, PropertyAttr{
            .display_name = "Height", .category = "Navigation",
            .tooltip = "Navigation agent vertical clearance in meters",
            .has_range = true, .min_val = 0.1, .max_val = 20.0, .step = 0.1
        });
        b.property("max_speed", &NavAgentComponent::max_speed, PropertyAttr{
            .display_name = "Max Speed", .category = "Navigation",
            .tooltip = "Maximum locomotion speed (m/s)",
            .has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 0.25
        });
        b.property("max_acceleration", &NavAgentComponent::max_acceleration, PropertyAttr{
            .display_name = "Max Acceleration", .category = "Navigation",
            .tooltip = "Maximum steering acceleration (m/s^2)",
            .has_range = true, .min_val = 0.0, .max_val = 200.0, .step = 0.5
        });
        b.property("target", &NavAgentComponent::target, PropertyAttr{
            .display_name = "Target", .category = "Navigation",
            .tooltip = "Desired navigation destination in world coordinates"
        });
        b.property("has_target", &NavAgentComponent::has_target, PropertyAttr{
            .display_name = "Has Target", .category = "Navigation",
            .tooltip = "Whether the agent is actively steering toward target"
        });
        b.property("enabled", &NavAgentComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Navigation",
            .tooltip = "Enable CrowdManager navigation updates"
        });
        b.property("agent_handle", &NavAgentComponent::agent_handle, PropertyAttr{
            .display_name = "Agent Handle", .category = "Runtime",
            .tooltip = "Runtime CrowdManager agent slot",
            .read_only = true, .serializable = false, .inspectable = true
        });
        add(b.build());
    }

    // 14. AiAgentComponent
    {
        ComponentBuilder<AiAgentComponent> b("AiAgentComponent", "AI Agent", "AI", 1u, "ai_agent");
        b.property("bt_asset_id", &AiAgentComponent::bt_asset_id, PropertyAttr{
            .display_name = "BT Asset ID", .category = "AI",
            .tooltip = "Behavior Tree asset handle ID"
        });
        b.property("sight_range", &AiAgentComponent::sight_range, PropertyAttr{
            .display_name = "Sight Range", .category = "Perception",
            .tooltip = "Maximum visual detection distance in meters",
            .has_range = true, .min_val = 0.0, .max_val = 500.0, .step = 0.5
        });
        b.property("fov_deg", &AiAgentComponent::fov_deg, PropertyAttr{
            .display_name = "Vision FOV (deg)", .category = "Perception",
            .tooltip = "Horizontal vision cone field of view",
            .has_range = true, .min_val = 1.0, .max_val = 360.0, .step = 1.0
        });
        b.property("eye_height", &AiAgentComponent::eye_height, PropertyAttr{
            .display_name = "Eye Height", .category = "Perception",
            .tooltip = "Vertical eye offset for line-of-sight rays",
            .has_range = true, .min_val = 0.0, .max_val = 20.0, .step = 0.1
        });
        b.property("hearing_range", &AiAgentComponent::hearing_range, PropertyAttr{
            .display_name = "Hearing Range", .category = "Perception",
            .tooltip = "Maximum audible stimulus radius in meters",
            .has_range = true, .min_val = 0.0, .max_val = 500.0, .step = 0.5
        });
        b.property("hearing_threshold", &AiAgentComponent::hearing_threshold, PropertyAttr{
            .display_name = "Hearing Threshold", .category = "Perception",
            .tooltip = "Minimum audible loudness threshold",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.05
        });
        b.property("memory_duration_sec", &AiAgentComponent::memory_duration_sec, PropertyAttr{
            .display_name = "Memory Duration", .category = "Perception",
            .tooltip = "Seconds a sensed target remains remembered after losing LOS",
            .has_range = true, .min_val = 0.0, .max_val = 600.0, .step = 0.5
        });
        b.property("los_collision_mask", &AiAgentComponent::los_collision_mask, PropertyType::Flags, PropertyAttr{
            .display_name = "LOS Mask", .category = "Perception",
            .tooltip = "Physics collision layer mask blocking sight rays"
        });
        b.property("team_id", &AiAgentComponent::team_id, PropertyAttr{
            .display_name = "Team ID", .category = "AI",
            .tooltip = "Faction identifier (0 = player, 1+ = AI teams)",
            .has_range = true, .min_val = 0.0, .max_val = 255.0, .step = 1.0
        });
        b.property("patrol_a", &AiAgentComponent::patrol_a, PropertyAttr{
            .display_name = "Patrol A", .category = "Patrol",
            .tooltip = "First patrol waypoint in world space"
        });
        b.property("patrol_b", &AiAgentComponent::patrol_b, PropertyAttr{
            .display_name = "Patrol B", .category = "Patrol",
            .tooltip = "Second patrol waypoint in world space"
        });
        b.property("has_patrol", &AiAgentComponent::has_patrol, PropertyAttr{
            .display_name = "Has Patrol", .category = "Patrol",
            .tooltip = "Enables patrolling between Patrol A and Patrol B"
        });
        b.property("enabled", &AiAgentComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "AI",
            .tooltip = "Enable AI perception and Behavior Tree execution"
        });
        add(b.build());
    }

    // 15. ParticleEmitterComponent
    {
        ComponentBuilder<ParticleEmitterComponent> b("ParticleEmitterComponent", "Particle Emitter", "VFX", 1u, "particle_emitter");
        b.property("seed", &ParticleEmitterComponent::seed, PropertyAttr{
            .display_name = "Seed", .category = "Emission",
            .tooltip = "Deterministic PRNG seed for particle emission"
        });
        b.property("max_particles", &ParticleEmitterComponent::max_particles, PropertyAttr{
            .display_name = "Max Particles", .category = "Emission",
            .tooltip = "Maximum simultaneous live particles",
            .has_range = true, .min_val = 1.0, .max_val = 65536.0, .step = 16.0
        });
        b.property("spawn_rate", &ParticleEmitterComponent::spawn_rate, PropertyAttr{
            .display_name = "Spawn Rate", .category = "Emission",
            .tooltip = "Continuous particle emission rate (particles/sec)",
            .has_range = true, .min_val = 0.0, .max_val = 10000.0, .step = 1.0
        });
        b.property("burst_count", &ParticleEmitterComponent::burst_count, PropertyAttr{
            .display_name = "Burst Count", .category = "Emission",
            .tooltip = "Instant burst particle count per burst interval",
            .has_range = true, .min_val = 0.0, .max_val = 4096.0, .step = 1.0
        });
        b.property("burst_interval", &ParticleEmitterComponent::burst_interval, PropertyAttr{
            .display_name = "Burst Interval", .category = "Emission",
            .tooltip = "Seconds between periodic particle bursts",
            .has_range = true, .min_val = 0.0, .max_val = 60.0, .step = 0.1
        });
        b.property("lifetime_min", &ParticleEmitterComponent::lifetime_min, PropertyAttr{
            .display_name = "Lifetime Min", .category = "Particle",
            .tooltip = "Minimum particle lifetime in seconds",
            .has_range = true, .min_val = 0.01, .max_val = 60.0, .step = 0.05
        });
        b.property("lifetime_max", &ParticleEmitterComponent::lifetime_max, PropertyAttr{
            .display_name = "Lifetime Max", .category = "Particle",
            .tooltip = "Maximum particle lifetime in seconds",
            .has_range = true, .min_val = 0.01, .max_val = 60.0, .step = 0.05
        });
        b.property("shape", &ParticleEmitterComponent::shape, PropertyType::Enum, PropertyAttr{
            .display_name = "Emitter Shape", .category = "Shape",
            .tooltip = "Volume shape for spawning new particles",
            .enum_entries = {
                {"Point", 0, "Point"},
                {"Sphere", 1, "Sphere"},
                {"Cone", 2, "Cone"},
                {"Box", 3, "Box"},
                {"Circle", 4, "Circle"}
            }
        });
        b.property("shape_radius", &ParticleEmitterComponent::shape_radius, PropertyAttr{
            .display_name = "Shape Radius", .category = "Shape",
            .tooltip = "Emitter sphere/cone/circle radius",
            .has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 0.05
        });
        b.property("cone_angle_deg", &ParticleEmitterComponent::cone_angle_deg, PropertyAttr{
            .display_name = "Cone Angle (deg)", .category = "Shape",
            .tooltip = "Cone emission half-angle in degrees",
            .has_range = true, .min_val = 0.0, .max_val = 90.0, .step = 1.0
        });
        b.property("box_extents", &ParticleEmitterComponent::box_extents, PropertyAttr{
            .display_name = "Box Extents", .category = "Shape",
            .tooltip = "Box emitter half-extents",
            .has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 0.05
        });
        b.property("emit_direction", &ParticleEmitterComponent::emit_direction, PropertyAttr{
            .display_name = "Emit Direction", .category = "Velocity",
            .tooltip = "Primary particle emission direction vector"
        });
        b.property("speed_min", &ParticleEmitterComponent::speed_min, PropertyAttr{
            .display_name = "Speed Min", .category = "Velocity",
            .tooltip = "Minimum initial speed (m/s)",
            .has_range = true, .min_val = 0.0, .max_val = 200.0, .step = 0.1
        });
        b.property("speed_max", &ParticleEmitterComponent::speed_max, PropertyAttr{
            .display_name = "Speed Max", .category = "Velocity",
            .tooltip = "Maximum initial speed (m/s)",
            .has_range = true, .min_val = 0.0, .max_val = 200.0, .step = 0.1
        });
        b.property("spread_deg", &ParticleEmitterComponent::spread_deg, PropertyAttr{
            .display_name = "Spread (deg)", .category = "Velocity",
            .tooltip = "Angular velocity spread in degrees",
            .has_range = true, .min_val = 0.0, .max_val = 180.0, .step = 1.0
        });
        b.property("gravity_scale", &ParticleEmitterComponent::gravity_scale, PropertyAttr{
            .display_name = "Gravity Scale", .category = "Forces",
            .tooltip = "Multiplier applied to scene gravity",
            .has_range = true, .min_val = -10.0, .max_val = 10.0, .step = 0.1
        });
        b.property("drag", &ParticleEmitterComponent::drag, PropertyAttr{
            .display_name = "Drag", .category = "Forces",
            .tooltip = "Aerodynamic velocity damping coefficient",
            .has_range = true, .min_val = 0.0, .max_val = 20.0, .step = 0.05
        });
        b.property("space", &ParticleEmitterComponent::space, PropertyType::Enum, PropertyAttr{
            .display_name = "Sim Space", .category = "Simulation",
            .tooltip = "Coordinate space for simulated particles",
            .enum_entries = {{"World", 0, "World"}, {"Local", 1, "Local"}}
        });
        b.property("blend_mode", &ParticleEmitterComponent::blend_mode, PropertyType::Enum, PropertyAttr{
            .display_name = "Blend Mode", .category = "Rendering",
            .tooltip = "Billboard transparency blend mode",
            .enum_entries = {{"Additive", 0, "Additive"}, {"AlphaBlend", 1, "Alpha Blend"}}
        });
        b.property("soft_fade_dist", &ParticleEmitterComponent::soft_fade_dist, PropertyAttr{
            .display_name = "Soft Fade Dist", .category = "Rendering",
            .tooltip = "Depth soft-particle intersection fade distance",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.05
        });
        b.property("sub_emitter_trigger", &ParticleEmitterComponent::sub_emitter_trigger, PropertyType::Enum, PropertyAttr{
            .display_name = "Sub-Emitter Trigger", .category = "Sub-Emitter",
            .tooltip = "Event triggering child particle spawns",
            .enum_entries = {{"None", 0, "None"}, {"OnDeath", 1, "On Death"}, {"OnBirth", 2, "On Birth"}}
        });
        b.property("sub_emitter_count", &ParticleEmitterComponent::sub_emitter_count, PropertyAttr{
            .display_name = "Sub-Emitter Count", .category = "Sub-Emitter",
            .tooltip = "Child particles emitted per trigger",
            .has_range = true, .min_val = 0.0, .max_val = 256.0, .step = 1.0
        });
        b.property("sub_emitter_target", &ParticleEmitterComponent::sub_emitter_target, PropertyAttr{
            .display_name = "Sub-Emitter Target", .category = "Sub-Emitter",
            .tooltip = "Optional target emitter entity name"
        });
        b.property("ribbon_enabled", &ParticleEmitterComponent::ribbon_enabled, PropertyAttr{
            .display_name = "Ribbon Trail", .category = "Ribbon",
            .tooltip = "Enable continuous ribbon trail geometry"
        });
        b.property("ribbon_max_points", &ParticleEmitterComponent::ribbon_max_points, PropertyAttr{
            .display_name = "Ribbon Points", .category = "Ribbon",
            .tooltip = "Maximum trail control points",
            .has_range = true, .min_val = 2.0, .max_val = 256.0, .step = 1.0
        });
        b.property("ribbon_lifetime", &ParticleEmitterComponent::ribbon_lifetime, PropertyAttr{
            .display_name = "Ribbon Lifetime", .category = "Ribbon",
            .tooltip = "Trail fade duration in seconds",
            .has_range = true, .min_val = 0.01, .max_val = 30.0, .step = 0.05
        });
        b.property("texture_uri", &ParticleEmitterComponent::texture_uri, PropertyType::AssetUri, PropertyAttr{
            .display_name = "Texture URI", .category = "Rendering",
            .tooltip = "Sprite texture asset URI",
            .asset_filter = ".png;.tga;.ppm"
        });
        b.property("vfx_uri", &ParticleEmitterComponent::vfx_uri, PropertyType::AssetUri, PropertyAttr{
            .display_name = "VFX Graph URI", .category = "Rendering",
            .tooltip = "Data-driven .stvfx multi-stage VFX graph asset URI",
            .asset_filter = ".stvfx"
        });
        b.property("looping", &ParticleEmitterComponent::looping, PropertyAttr{
            .display_name = "Looping", .category = "Emission",
            .tooltip = "Continuously emit particles"
        });
        b.property("enabled", &ParticleEmitterComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Emission",
            .tooltip = "Enable particle simulation and rendering"
        });
        b.property("use_gpu_compute", &ParticleEmitterComponent::use_gpu_compute, PropertyAttr{
            .display_name = "GPU Compute", .category = "Simulation",
            .tooltip = "Prefer Vulkan compute shader particle simulation"
        });
        add(b.build());
    }

    // 16. ClothComponent
    {
        ComponentBuilder<ClothComponent> b("ClothComponent", "Cloth Simulation", "Simulation", 1u, "cloth");
        b.property("cols", &ClothComponent::cols, PropertyAttr{
            .display_name = "Columns", .category = "Grid",
            .tooltip = "Cloth grid column count",
            .has_range = true, .min_val = 2.0, .max_val = 128.0, .step = 1.0
        });
        b.property("rows", &ClothComponent::rows, PropertyAttr{
            .display_name = "Rows", .category = "Grid",
            .tooltip = "Cloth grid row count",
            .has_range = true, .min_val = 2.0, .max_val = 128.0, .step = 1.0
        });
        b.property("width", &ClothComponent::width, PropertyAttr{
            .display_name = "Width", .category = "Grid",
            .tooltip = "Cloth top width in meters",
            .has_range = true, .min_val = 0.05, .max_val = 50.0, .step = 0.05
        });
        b.property("height", &ClothComponent::height, PropertyAttr{
            .display_name = "Height", .category = "Grid",
            .tooltip = "Cloth height in meters",
            .has_range = true, .min_val = 0.05, .max_val = 50.0, .step = 0.05
        });
        b.property("bottom_width", &ClothComponent::bottom_width, PropertyAttr{
            .display_name = "Bottom Width", .category = "Grid",
            .tooltip = "Cloth bottom hem width in meters",
            .has_range = true, .min_val = 0.05, .max_val = 50.0, .step = 0.05
        });
        b.property("pin_mode", &ClothComponent::pin_mode, PropertyType::Enum, PropertyAttr{
            .display_name = "Pin Mode", .category = "Grid",
            .tooltip = "Vertex pinning preset",
            .enum_entries = {
                {"TopEdge", 0, "Top Edge"},
                {"TopCorners", 1, "Top Corners"},
                {"LeftEdge", 2, "Left Edge"},
                {"CapeShoulders", 3, "Cape Shoulders"},
                {"None", 4, "None"}
            }
        });
        b.property("stretch_compliance", &ClothComponent::stretch_compliance, PropertyAttr{
            .display_name = "Stretch Compliance", .category = "XPBD",
            .tooltip = "XPBD stretch constraint compliance",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.0001
        });
        b.property("shear_compliance", &ClothComponent::shear_compliance, PropertyAttr{
            .display_name = "Shear Compliance", .category = "XPBD",
            .tooltip = "XPBD shear constraint compliance",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.0001
        });
        b.property("bend_compliance", &ClothComponent::bend_compliance, PropertyAttr{
            .display_name = "Bend Compliance", .category = "XPBD",
            .tooltip = "XPBD isometric bending compliance",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.001
        });
        b.property("damping", &ClothComponent::damping, PropertyAttr{
            .display_name = "Damping", .category = "XPBD",
            .tooltip = "Velocity damping ratio",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("drag_coeff", &ClothComponent::drag_coeff, PropertyAttr{
            .display_name = "Aerodynamic Drag", .category = "Wind",
            .tooltip = "Triangle aerodynamic drag coefficient",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05
        });
        b.property("lift_coeff", &ClothComponent::lift_coeff, PropertyAttr{
            .display_name = "Aerodynamic Lift", .category = "Wind",
            .tooltip = "Triangle aerodynamic lift coefficient",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05
        });
        b.property("wind_velocity", &ClothComponent::wind_velocity, PropertyAttr{
            .display_name = "Wind Velocity", .category = "Wind",
            .tooltip = "World-space wind vector (m/s)"
        });
        b.property("wind_turbulence", &ClothComponent::wind_turbulence, PropertyAttr{
            .display_name = "Wind Turbulence", .category = "Wind",
            .tooltip = "Procedural wind gust turbulence amplitude",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.05
        });
        b.property("gravity_scale", &ClothComponent::gravity_scale, PropertyAttr{
            .display_name = "Gravity Scale", .category = "XPBD",
            .tooltip = "Multiplier on scene gravity",
            .has_range = true, .min_val = -10.0, .max_val = 10.0, .step = 0.1
        });
        b.property("substeps", &ClothComponent::substeps, PropertyAttr{
            .display_name = "Substeps", .category = "XPBD",
            .tooltip = "XPBD substeps per fixed simulation tick",
            .has_range = true, .min_val = 1.0, .max_val = 32.0, .step = 1.0
        });
        b.property("solver_iterations", &ClothComponent::solver_iterations, PropertyAttr{
            .display_name = "Solver Iterations", .category = "XPBD",
            .tooltip = "Constraint projection iterations per substep",
            .has_range = true, .min_val = 1.0, .max_val = 32.0, .step = 1.0
        });
        b.property("enable_self_collision", &ClothComponent::enable_self_collision, PropertyAttr{
            .display_name = "Self Collision", .category = "Collision",
            .tooltip = "Enable spatial-hash cloth self-collision"
        });
        b.property("enable_tearing", &ClothComponent::enable_tearing, PropertyAttr{
            .display_name = "Enable Tearing", .category = "XPBD",
            .tooltip = "Allow cloth mesh tearing above strain threshold"
        });
        b.property("skeleton_entity_name", &ClothComponent::skeleton_entity_name, PropertyAttr{
            .display_name = "Skeleton Entity", .category = "Attachment",
            .tooltip = "Optional skeleton entity name for pinned attachment"
        });
        b.property("attach_bone_name", &ClothComponent::attach_bone_name, PropertyAttr{
            .display_name = "Attach Bone", .category = "Attachment",
            .tooltip = "Bone name to follow on skeleton entity"
        });
        b.property("collide_with_ground", &ClothComponent::collide_with_ground, PropertyAttr{
            .display_name = "Ground Collision", .category = "Collision",
            .tooltip = "Enable horizontal ground plane collision"
        });
        b.property("ground_y", &ClothComponent::ground_y, PropertyAttr{
            .display_name = "Ground Y", .category = "Collision",
            .tooltip = "World-space Y height of ground plane"
        });
        b.property("visible", &ClothComponent::visible, PropertyAttr{
            .display_name = "Visible", .category = "Rendering",
            .tooltip = "Render cloth geometry"
        });
        b.property("cast_shadows", &ClothComponent::cast_shadows, PropertyAttr{
            .display_name = "Cast Shadows", .category = "Rendering",
            .tooltip = "Cast shadows from dynamic cloth"
        });
        b.property("enabled", &ClothComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Simulation",
            .tooltip = "Enable cloth XPBD simulation"
        });
        add(b.build());
    }

    // 17. HairComponent
    {
        ComponentBuilder<HairComponent> b("HairComponent", "Hair Simulation", "Simulation", 1u, "hair");
        b.property("guide_strand_count", &HairComponent::guide_strand_count, PropertyAttr{
            .display_name = "Guide Strands", .category = "Strands",
            .tooltip = "Number of simulated guide hair strands",
            .has_range = true, .min_val = 1.0, .max_val = 4096.0, .step = 4.0
        });
        b.property("points_per_strand", &HairComponent::points_per_strand, PropertyAttr{
            .display_name = "Points / Strand", .category = "Strands",
            .tooltip = "XPBD particle nodes per guide strand",
            .has_range = true, .min_val = 3.0, .max_val = 64.0, .step = 1.0
        });
        b.property("child_strands_per_guide", &HairComponent::child_strands_per_guide, PropertyAttr{
            .display_name = "Children / Guide", .category = "Strands",
            .tooltip = "Interpolated render child strands per guide",
            .has_range = true, .min_val = 0.0, .max_val = 32.0, .step = 1.0
        });
        b.property("strand_length", &HairComponent::strand_length, PropertyAttr{
            .display_name = "Strand Length", .category = "Strands",
            .tooltip = "Hair strand length in meters",
            .has_range = true, .min_val = 0.02, .max_val = 5.0, .step = 0.02
        });
        b.property("root_width", &HairComponent::root_width, PropertyAttr{
            .display_name = "Root Width", .category = "Strands",
            .tooltip = "Ribbon width at strand root in meters",
            .has_range = true, .min_val = 0.0005, .max_val = 0.1, .step = 0.001
        });
        b.property("tip_width", &HairComponent::tip_width, PropertyAttr{
            .display_name = "Tip Width", .category = "Strands",
            .tooltip = "Ribbon width at strand tip in meters",
            .has_range = true, .min_val = 0.0001, .max_val = 0.1, .step = 0.0005
        });
        b.property("damping", &HairComponent::damping, PropertyAttr{
            .display_name = "Damping", .category = "XPBD",
            .tooltip = "Strand velocity damping",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("wind_velocity", &HairComponent::wind_velocity, PropertyAttr{
            .display_name = "Wind Velocity", .category = "Wind",
            .tooltip = "World-space wind vector affecting hair strands"
        });
        b.property("wind_turbulence", &HairComponent::wind_turbulence, PropertyAttr{
            .display_name = "Wind Turbulence", .category = "Wind",
            .tooltip = "Turbulent wind gust intensity",
            .has_range = true, .min_val = 0.0, .max_val = 10.0, .step = 0.05
        });
        b.property("gravity_scale", &HairComponent::gravity_scale, PropertyAttr{
            .display_name = "Gravity Scale", .category = "XPBD",
            .tooltip = "Gravity scale on hair strands",
            .has_range = true, .min_val = -10.0, .max_val = 10.0, .step = 0.1
        });
        b.property("substeps", &HairComponent::substeps, PropertyAttr{
            .display_name = "Substeps", .category = "XPBD",
            .tooltip = "XPBD strand substeps per tick",
            .has_range = true, .min_val = 1.0, .max_val = 32.0, .step = 1.0
        });
        b.property("solver_iterations", &HairComponent::solver_iterations, PropertyAttr{
            .display_name = "Solver Iterations", .category = "XPBD",
            .tooltip = "XPBD constraint iterations per substep",
            .has_range = true, .min_val = 1.0, .max_val = 32.0, .step = 1.0
        });
        b.property("root_color", &HairComponent::root_color, PropertyAttr{
            .display_name = "Root Color", .category = "Shading",
            .tooltip = "Marschner hair root pigment RGB",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("tip_color", &HairComponent::tip_color, PropertyAttr{
            .display_name = "Tip Color", .category = "Shading",
            .tooltip = "Marschner hair tip pigment RGB",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("roughness", &HairComponent::roughness, PropertyAttr{
            .display_name = "Roughness", .category = "Shading",
            .tooltip = "Longitudinal cuticle roughness",
            .has_range = true, .min_val = 0.05, .max_val = 1.0, .step = 0.01
        });
        b.property("specular_intensity", &HairComponent::specular_intensity, PropertyAttr{
            .display_name = "Specular Intensity", .category = "Shading",
            .tooltip = "Primary R-lobe specular intensity",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05
        });
        b.property("skeleton_entity_name", &HairComponent::skeleton_entity_name, PropertyAttr{
            .display_name = "Skeleton Entity", .category = "Attachment",
            .tooltip = "Skeleton entity name for scalp attachment"
        });
        b.property("scalp_bone_name", &HairComponent::scalp_bone_name, PropertyAttr{
            .display_name = "Scalp Bone", .category = "Attachment",
            .tooltip = "Head/scalp bone name"
        });
        b.property("visible", &HairComponent::visible, PropertyAttr{
            .display_name = "Visible", .category = "Rendering",
            .tooltip = "Render hair strands"
        });
        b.property("cast_shadows", &HairComponent::cast_shadows, PropertyAttr{
            .display_name = "Cast Shadows", .category = "Rendering",
            .tooltip = "Cast shadows from hair strands"
        });
        b.property("enabled", &HairComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Simulation",
            .tooltip = "Enable hair XPBD simulation"
        });
        add(b.build());
    }

    // 18. AtmosphereComponent
    {
        ComponentBuilder<AtmosphereComponent> b("AtmosphereComponent", "Atmosphere", "Environment", 1u, "atmosphere");
        b.property("planet_radius_km", &AtmosphereComponent::planet_radius_km, PropertyAttr{
            .display_name = "Planet Radius (km)", .category = "Planet",
            .tooltip = "Planetary surface radius in kilometers",
            .has_range = true, .min_val = 100.0, .max_val = 100000.0, .step = 10.0
        });
        b.property("atmosphere_height_km", &AtmosphereComponent::atmosphere_height_km, PropertyAttr{
            .display_name = "Atmosphere Height (km)", .category = "Planet",
            .tooltip = "Top-of-atmosphere shell height in kilometers",
            .has_range = true, .min_val = 1.0, .max_val = 1000.0, .step = 1.0
        });
        b.property("rayleigh_scattering_km", &AtmosphereComponent::rayleigh_scattering_km, PropertyAttr{
            .display_name = "Rayleigh Scattering", .category = "Scattering",
            .tooltip = "Sea-level Rayleigh scattering coefficients (1/km)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.001
        });
        b.property("rayleigh_scale_height_km", &AtmosphereComponent::rayleigh_scale_height_km, PropertyAttr{
            .display_name = "Rayleigh Scale Height", .category = "Scattering",
            .tooltip = "Rayleigh density exponential scale height (km)",
            .has_range = true, .min_val = 0.1, .max_val = 100.0, .step = 0.1
        });
        b.property("mie_scattering_km", &AtmosphereComponent::mie_scattering_km, PropertyAttr{
            .display_name = "Mie Scattering", .category = "Scattering",
            .tooltip = "Mie aerosol scattering coefficient (1/km)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.0005
        });
        b.property("mie_absorption_km", &AtmosphereComponent::mie_absorption_km, PropertyAttr{
            .display_name = "Mie Absorption", .category = "Scattering",
            .tooltip = "Mie aerosol absorption coefficient (1/km)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.0005
        });
        b.property("mie_scale_height_km", &AtmosphereComponent::mie_scale_height_km, PropertyAttr{
            .display_name = "Mie Scale Height", .category = "Scattering",
            .tooltip = "Mie density exponential scale height (km)",
            .has_range = true, .min_val = 0.1, .max_val = 100.0, .step = 0.1
        });
        b.property("mie_anisotropy", &AtmosphereComponent::mie_anisotropy, PropertyAttr{
            .display_name = "Mie Anisotropy", .category = "Scattering",
            .tooltip = "Henyey-Greenstein phase g parameter",
            .has_range = true, .min_val = -0.99, .max_val = 0.99, .step = 0.01
        });
        b.property("ozone_absorption_km", &AtmosphereComponent::ozone_absorption_km, PropertyAttr{
            .display_name = "Ozone Absorption", .category = "Ozone",
            .tooltip = "Stratospheric ozone absorption coefficients (1/km)",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.0005
        });
        b.property("ground_albedo", &AtmosphereComponent::ground_albedo, PropertyAttr{
            .display_name = "Ground Albedo", .category = "Planet",
            .tooltip = "Planetary surface diffuse bounce albedo",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("sun_illuminance", &AtmosphereComponent::sun_illuminance, PropertyAttr{
            .display_name = "Sun Illuminance", .category = "Sun",
            .tooltip = "Top-of-atmosphere solar illuminance scale",
            .has_range = true, .min_val = 0.0, .max_val = 200.0, .step = 0.5
        });
        b.property("aerial_perspective_strength", &AtmosphereComponent::aerial_perspective_strength, PropertyAttr{
            .display_name = "Aerial Perspective", .category = "Aerial",
            .tooltip = "Aerial perspective scattering blend factor",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05
        });
        b.property("multi_scattering_factor", &AtmosphereComponent::multi_scattering_factor, PropertyAttr{
            .display_name = "Multi-Scattering", .category = "Scattering",
            .tooltip = "Multiple-scattering contribution multiplier",
            .has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05
        });
        b.property("sun_elevation_deg", &AtmosphereComponent::sun_elevation_deg, PropertyAttr{
            .display_name = "Sun Elevation (deg)", .category = "Sun",
            .tooltip = "Solar altitude angle above horizon",
            .has_range = true, .min_val = -90.0, .max_val = 90.0, .step = 1.0
        });
        b.property("sun_azimuth_deg", &AtmosphereComponent::sun_azimuth_deg, PropertyAttr{
            .display_name = "Sun Azimuth (deg)", .category = "Sun",
            .tooltip = "Solar compass azimuth angle",
            .has_range = true, .min_val = 0.0, .max_val = 360.0, .step = 1.0
        });
        b.property("drive_directional_sun", &AtmosphereComponent::drive_directional_sun, PropertyAttr{
            .display_name = "Drive Sun Light", .category = "Sun",
            .tooltip = "Synchronize primary DirectionalLightComponent with sun angles"
        });
        b.property("enabled", &AtmosphereComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Environment",
            .tooltip = "Enable physical sky-atmosphere LUT rendering"
        });
        add(b.build());
    }

    // 19. VolumetricCloudComponent
    {
        ComponentBuilder<VolumetricCloudComponent> b("VolumetricCloudComponent", "Volumetric Clouds", "Environment", 1u, "volumetric_clouds");
        b.property("altitude_bottom_m", &VolumetricCloudComponent::altitude_bottom_m, PropertyAttr{
            .display_name = "Bottom Altitude (m)", .category = "Layer",
            .tooltip = "Cloud slab lower altitude above ground in meters",
            .has_range = true, .min_val = 50.0, .max_val = 20000.0, .step = 50.0
        });
        b.property("altitude_top_m", &VolumetricCloudComponent::altitude_top_m, PropertyAttr{
            .display_name = "Top Altitude (m)", .category = "Layer",
            .tooltip = "Cloud slab upper altitude above ground in meters",
            .has_range = true, .min_val = 100.0, .max_val = 40000.0, .step = 50.0
        });
        b.property("coverage", &VolumetricCloudComponent::coverage, PropertyAttr{
            .display_name = "Coverage", .category = "Density",
            .tooltip = "Global cloud sky coverage fraction",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("density", &VolumetricCloudComponent::density, PropertyAttr{
            .display_name = "Density", .category = "Density",
            .tooltip = "Cloud extinction density multiplier",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.005
        });
        b.property("silver_lining_g0", &VolumetricCloudComponent::silver_lining_g0, PropertyAttr{
            .display_name = "Phase G0", .category = "Scattering",
            .tooltip = "Forward Henyey-Greenstein lobe eccentricity",
            .has_range = true, .min_val = -0.99, .max_val = 0.99, .step = 0.01
        });
        b.property("silver_lining_g1", &VolumetricCloudComponent::silver_lining_g1, PropertyAttr{
            .display_name = "Phase G1", .category = "Scattering",
            .tooltip = "Backward Henyey-Greenstein lobe eccentricity",
            .has_range = true, .min_val = -0.99, .max_val = 0.99, .step = 0.01
        });
        b.property("phase_blend", &VolumetricCloudComponent::phase_blend, PropertyAttr{
            .display_name = "Phase Blend", .category = "Scattering",
            .tooltip = "Dual-lobe scattering blend factor",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.01
        });
        b.property("powder_strength", &VolumetricCloudComponent::powder_strength, PropertyAttr{
            .display_name = "Powder Strength", .category = "Scattering",
            .tooltip = "Beer-powder sugar effect intensity",
            .has_range = true, .min_val = 0.0, .max_val = 2.0, .step = 0.02
        });
        b.property("wind_velocity", &VolumetricCloudComponent::wind_velocity, PropertyAttr{
            .display_name = "Wind Velocity", .category = "Animation",
            .tooltip = "Cloud layer advection velocity (m/s)"
        });
        b.property("shadow_strength", &VolumetricCloudComponent::shadow_strength, PropertyAttr{
            .display_name = "Shadow Strength", .category = "Lighting",
            .tooltip = "Cloud ground shadow darkening strength",
            .has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.02
        });
        b.property("shape_scale", &VolumetricCloudComponent::shape_scale, PropertyAttr{
            .display_name = "Shape Scale", .category = "Noise",
            .tooltip = "Base Perlin-Worley macro noise scale",
            .has_range = true, .min_val = 0.05, .max_val = 20.0, .step = 0.05
        });
        b.property("detail_scale", &VolumetricCloudComponent::detail_scale, PropertyAttr{
            .display_name = "Detail Scale", .category = "Noise",
            .tooltip = "High-frequency Worley erosion detail scale",
            .has_range = true, .min_val = 0.1, .max_val = 32.0, .step = 0.1
        });
        b.property("temporal_blend", &VolumetricCloudComponent::temporal_blend, PropertyAttr{
            .display_name = "Temporal Blend", .category = "Quality",
            .tooltip = "Checkerboard temporal reprojection history weight",
            .has_range = true, .min_val = 0.0, .max_val = 0.99, .step = 0.01
        });
        b.property("noise_seed", &VolumetricCloudComponent::noise_seed, PropertyAttr{
            .display_name = "Noise Seed", .category = "Noise",
            .tooltip = "Deterministic cloud noise seed"
        });
        b.property("enabled", &VolumetricCloudComponent::enabled, PropertyAttr{
            .display_name = "Enabled", .category = "Environment",
            .tooltip = "Enable volumetric cloud raymarching"
        });
        add(b.build());
    }

    // 20. NetworkIdentityComponent
    {
        ComponentBuilder<NetworkIdentityComponent> b("NetworkIdentityComponent", "Network Identity", "Networking", 1u, "network");
        b.property("net_id", &NetworkIdentityComponent::net_id, PropertyAttr{
            .display_name = "Net ID", .category = "Networking",
            .tooltip = "Unique replicated network entity identifier", .replicated = true
        });
        b.property("owner_client_id", &NetworkIdentityComponent::owner_client_id, PropertyAttr{
            .display_name = "Owner Client ID", .category = "Networking",
            .tooltip = "Owning client peer ID (0 = server)", .replicated = true
        });
        b.property("interest_radius", &NetworkIdentityComponent::interest_radius, PropertyAttr{
            .display_name = "Interest Radius", .category = "Networking",
            .tooltip = "Spatial interest management radius in meters", .replicated = true,
            .has_range = true, .min_val = 1.0, .max_val = 10000.0, .step = 1.0
        });
        b.property("authority", &NetworkIdentityComponent::authority, PropertyType::Enum, PropertyAttr{
            .display_name = "Authority", .category = "Networking",
            .tooltip = "Simulation authority ownership mode", .replicated = true,
            .enum_entries = {{"Server", 0, "Server"}, {"Client", 1, "Client"}, {"Shared", 2, "Shared"}}
        });
        b.property("replicated", &NetworkIdentityComponent::replicated, PropertyAttr{
            .display_name = "Replicated", .category = "Networking",
            .tooltip = "Whether snapshots replicate this entity over the network", .replicated = true
        });
        b.property("dirty_mask", &NetworkIdentityComponent::dirty_mask, PropertyType::Flags, PropertyAttr{
            .display_name = "Dirty Mask", .category = "Runtime",
            .tooltip = "Internal network delta dirty-bit mask",
            .read_only = true, .serializable = false, .inspectable = true
        });
        add(b.build());
    }
}

} // namespace

// ============================================================================
// PropertyType & Validation
// ============================================================================

std::optional<PropertyType> property_type_from_string(std::string_view s) noexcept {
    if (ascii_iequals(s, "Bool") || ascii_iequals(s, "boolean")) return PropertyType::Bool;
    if (ascii_iequals(s, "Int32") || ascii_iequals(s, "int") || ascii_iequals(s, "integer")) return PropertyType::Int32;
    if (ascii_iequals(s, "UInt32") || ascii_iequals(s, "uint")) return PropertyType::UInt32;
    if (ascii_iequals(s, "Int64")) return PropertyType::Int64;
    if (ascii_iequals(s, "UInt64")) return PropertyType::UInt64;
    if (ascii_iequals(s, "Float") || ascii_iequals(s, "number")) return PropertyType::Float;
    if (ascii_iequals(s, "Double")) return PropertyType::Double;
    if (ascii_iequals(s, "Float2") || ascii_iequals(s, "vec2")) return PropertyType::Float2;
    if (ascii_iequals(s, "Float3") || ascii_iequals(s, "vec3")) return PropertyType::Float3;
    if (ascii_iequals(s, "Float4") || ascii_iequals(s, "vec4") || ascii_iequals(s, "color")) return PropertyType::Float4;
    if (ascii_iequals(s, "Quat") || ascii_iequals(s, "quaternion")) return PropertyType::Quat;
    if (ascii_iequals(s, "String")) return PropertyType::String;
    if (ascii_iequals(s, "AssetUri") || ascii_iequals(s, "asset_uri")) return PropertyType::AssetUri;
    if (ascii_iequals(s, "Enum")) return PropertyType::Enum;
    if (ascii_iequals(s, "Flags")) return PropertyType::Flags;
    return std::nullopt;
}

Result<PropertyValue> validate_and_coerce_property_value(const PropertyMeta& meta,
                                                         const PropertyValue& input,
                                                         RangePolicy range_policy,
                                                         bool check_read_only) {
    if (check_read_only && meta.read_only) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Property '" + meta.name + "' is read-only"));
    }

    switch (meta.type) {
        case PropertyType::Bool:
            if (input.type != PropertyType::Bool) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects Bool"));
            }
            return PropertyValue::make_bool(input.as_bool());

        case PropertyType::Int32: {
            auto dv = extract_numeric_double(input, meta.name);
            if (!dv) return std::unexpected(dv.error());
            double v = *dv;
            if (auto st = apply_double_range(meta, v, range_policy); !st) {
                return std::unexpected(st.error());
            }
            const double lo = static_cast<double>(std::numeric_limits<int32_t>::min());
            const double hi = static_cast<double>(std::numeric_limits<int32_t>::max());
            if (v < lo || v > hi) {
                if (range_policy == RangePolicy::Reject) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Property '" + meta.name + "' exceeds Int32 bounds"));
                }
                v = std::clamp(v, lo, hi);
            }
            return PropertyValue::make_int32(static_cast<int32_t>(std::llround(v)));
        }

        case PropertyType::UInt32: {
            auto dv = extract_numeric_double(input, meta.name);
            if (!dv) return std::unexpected(dv.error());
            double v = *dv;
            if (auto st = apply_double_range(meta, v, range_policy); !st) {
                return std::unexpected(st.error());
            }
            const double hi = static_cast<double>(std::numeric_limits<uint32_t>::max());
            if (v < 0.0 || v > hi) {
                if (range_policy == RangePolicy::Reject) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Property '" + meta.name + "' exceeds UInt32 bounds"));
                }
                v = std::clamp(v, 0.0, hi);
            }
            return PropertyValue::make_uint32(static_cast<uint32_t>(std::llround(v)));
        }

        case PropertyType::Int64: {
            if (input.type == PropertyType::Int64 || input.type == PropertyType::Int32 ||
                input.type == PropertyType::Enum) {
                auto checked = apply_int64_range(meta, input.int_val, range_policy);
                if (!checked) return std::unexpected(checked.error());
                return PropertyValue::make_int64(*checked);
            }
            if (input.type == PropertyType::UInt64 || input.type == PropertyType::UInt32 ||
                input.type == PropertyType::Flags) {
                constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                int64_t iv = 0;
                if (input.uint_val > kMaxI64) {
                    if (range_policy == RangePolicy::Reject) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Property '" + meta.name + "' exceeds Int64 bounds"));
                    }
                    iv = std::numeric_limits<int64_t>::max();
                } else {
                    iv = static_cast<int64_t>(input.uint_val);
                }
                auto checked = apply_int64_range(meta, iv, range_policy);
                if (!checked) return std::unexpected(checked.error());
                return PropertyValue::make_int64(*checked);
            }
            auto dv = extract_numeric_double(input, meta.name);
            if (!dv) return std::unexpected(dv.error());
            double v = *dv;
            if (auto st = apply_double_range(meta, v, range_policy); !st) {
                return std::unexpected(st.error());
            }
            if (v < kInt64MinDouble || v >= kInt64MaxExclDouble) {
                if (range_policy == RangePolicy::Reject) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Property '" + meta.name + "' exceeds Int64 bounds"));
                }
                return PropertyValue::make_int64(clamp_double_to_int64(v));
            }
            return PropertyValue::make_int64(static_cast<int64_t>(std::round(v)));
        }

        case PropertyType::UInt64: {
            if (input.type == PropertyType::UInt64 || input.type == PropertyType::UInt32 ||
                input.type == PropertyType::Flags) {
                auto checked = apply_uint64_range(meta, input.uint_val, range_policy);
                if (!checked) return std::unexpected(checked.error());
                return PropertyValue::make_uint64(*checked);
            }
            if (input.type == PropertyType::Int64 || input.type == PropertyType::Int32 ||
                input.type == PropertyType::Enum) {
                uint64_t uv = 0ULL;
                if (input.int_val < 0) {
                    if (range_policy == RangePolicy::Reject) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Property '" + meta.name + "' cannot be negative"));
                    }
                    uv = 0ULL;
                } else {
                    uv = static_cast<uint64_t>(input.int_val);
                }
                auto checked = apply_uint64_range(meta, uv, range_policy);
                if (!checked) return std::unexpected(checked.error());
                return PropertyValue::make_uint64(*checked);
            }
            auto dv = extract_numeric_double(input, meta.name);
            if (!dv) return std::unexpected(dv.error());
            double v = *dv;
            if (auto st = apply_double_range(meta, v, range_policy); !st) {
                return std::unexpected(st.error());
            }
            if (v < 0.0 || v >= kUInt64MaxExclDouble) {
                if (range_policy == RangePolicy::Reject) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Property '" + meta.name + "' exceeds UInt64 bounds"));
                }
                return PropertyValue::make_uint64(clamp_double_to_uint64(v));
            }
            return PropertyValue::make_uint64(static_cast<uint64_t>(std::round(v)));
        }

        case PropertyType::Float: {
            auto dv = extract_numeric_double(input, meta.name);
            if (!dv) return std::unexpected(dv.error());
            double v = *dv;
            if (auto st = apply_double_range(meta, v, range_policy); !st) {
                return std::unexpected(st.error());
            }
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (v < -fmax || v > fmax) {
                if (range_policy == RangePolicy::Reject) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Property '" + meta.name + "' exceeds Float bounds"));
                }
                v = std::clamp(v, -fmax, fmax);
            }
            return PropertyValue::make_float(static_cast<float>(v));
        }

        case PropertyType::Double: {
            auto dv = extract_numeric_double(input, meta.name);
            if (!dv) return std::unexpected(dv.error());
            double v = *dv;
            if (auto st = apply_double_range(meta, v, range_policy); !st) {
                return std::unexpected(st.error());
            }
            return PropertyValue::make_double(v);
        }

        case PropertyType::Float2: {
            if (input.type != PropertyType::Float2) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects Float2"));
            }
            Float2 v = input.as_float2();
            if (auto st = apply_float_range(meta, v.x, range_policy); !st) return std::unexpected(st.error());
            if (auto st = apply_float_range(meta, v.y, range_policy); !st) return std::unexpected(st.error());
            return PropertyValue::make_float2(v);
        }

        case PropertyType::Float3: {
            if (input.type != PropertyType::Float3) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects Float3"));
            }
            Float3 v = input.as_float3();
            if (auto st = apply_float_range(meta, v.x, range_policy); !st) return std::unexpected(st.error());
            if (auto st = apply_float_range(meta, v.y, range_policy); !st) return std::unexpected(st.error());
            if (auto st = apply_float_range(meta, v.z, range_policy); !st) return std::unexpected(st.error());
            return PropertyValue::make_float3(v);
        }

        case PropertyType::Float4: {
            if (input.type != PropertyType::Float4) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects Float4"));
            }
            Float4 v = input.as_float4();
            if (auto st = apply_float_range(meta, v.x, range_policy); !st) return std::unexpected(st.error());
            if (auto st = apply_float_range(meta, v.y, range_policy); !st) return std::unexpected(st.error());
            if (auto st = apply_float_range(meta, v.z, range_policy); !st) return std::unexpected(st.error());
            if (auto st = apply_float_range(meta, v.w, range_policy); !st) return std::unexpected(st.error());
            return PropertyValue::make_float4(v);
        }

        case PropertyType::Quat: {
            if (input.type != PropertyType::Quat && input.type != PropertyType::Float4) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects Quat"));
            }
            Quat q = input.as_quat();
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' quaternion components must be finite"));
            }
            const float len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            if (len_sq <= 1e-12f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' quaternion cannot be zero-length"));
            }
            return PropertyValue::make_quat(q);
        }

        case PropertyType::String:
            if (input.type != PropertyType::String && input.type != PropertyType::AssetUri) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects String"));
            }
            return PropertyValue::make_string(input.as_string());

        case PropertyType::AssetUri:
            if (input.type != PropertyType::AssetUri && input.type != PropertyType::String) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects AssetUri"));
            }
            return PropertyValue::make_asset_uri(input.as_string());

        case PropertyType::Enum: {
            int64_t resolved = 0;
            bool matched = false;
            if (input.type == PropertyType::String ||
                (input.type == PropertyType::Enum && !input.string_val.empty())) {
                const std::string_view needle = input.string_val;
                for (const EnumEntry& e : meta.enum_entries) {
                    if (e.name == needle || ascii_iequals(e.name, needle) ||
                        (!e.display_name.empty() && ascii_iequals(e.display_name, needle))) {
                        resolved = e.value;
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Invalid enum value '" + std::string(needle) + "' for property '" + meta.name + "'"));
                }
                return PropertyValue::make_enum(resolved, std::string(meta.enum_name_for(resolved)));
            }
            if (input.type == PropertyType::Enum || input.type == PropertyType::Int32 ||
                input.type == PropertyType::Int64 || input.type == PropertyType::UInt32 ||
                input.type == PropertyType::UInt64) {
                if (input.type == PropertyType::UInt64 &&
                    input.uint_val > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Enum ordinal exceeds Int64 range for property '" + meta.name + "'"));
                }
                resolved = (input.type == PropertyType::UInt32 || input.type == PropertyType::UInt64)
                    ? static_cast<int64_t>(input.uint_val)
                    : input.int_val;
                if (!meta.enum_entries.empty()) {
                    for (const EnumEntry& e : meta.enum_entries) {
                        if (e.value == resolved) {
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            std::format("Invalid enum ordinal {} for property '{}'", resolved, meta.name)));
                    }
                }
                return PropertyValue::make_enum(resolved, std::string(meta.enum_name_for(resolved)));
            }
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Property '" + meta.name + "' expects Enum ordinal or symbolic name"));
        }

        case PropertyType::Flags: {
            uint64_t allowed_mask = 0u;
            for (const EnumEntry& e : meta.enum_entries) {
                if (e.value >= 0) {
                    allowed_mask |= static_cast<uint64_t>(e.value);
                }
            }
            uint64_t mask = 0u;
            if (input.type == PropertyType::String ||
                (input.type == PropertyType::Flags && !input.string_val.empty())) {
                const std::string_view raw = trim_ws(input.string_val);
                if (!raw.empty() && !ascii_iequals(raw, "None") && raw != "0") {
                    size_t pos = 0u;
                    while (pos < raw.size()) {
                        size_t sep = raw.find_first_of("|,", pos);
                        if (sep == std::string_view::npos) sep = raw.size();
                        const std::string_view tok = trim_ws(raw.substr(pos, sep - pos));
                        if (!tok.empty()) {
                            bool found = false;
                            for (const EnumEntry& e : meta.enum_entries) {
                                if (ascii_iequals(e.name, tok) && e.value >= 0) {
                                    mask |= static_cast<uint64_t>(e.value);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                return std::unexpected(make_error(
                                    ErrorCode::ValidationError,
                                    "Unknown flag '" + std::string(tok) + "' for property '" + meta.name + "'"));
                            }
                        }
                        pos = (sep < raw.size()) ? (sep + 1u) : raw.size();
                    }
                }
                return PropertyValue::make_flags(mask);
            }
            if (input.type == PropertyType::Flags || input.type == PropertyType::UInt32 ||
                input.type == PropertyType::UInt64) {
                mask = input.uint_val;
            } else if (input.type == PropertyType::Int32 || input.type == PropertyType::Int64) {
                if (input.int_val < 0) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Property '" + meta.name + "' flags cannot be negative"));
                }
                mask = static_cast<uint64_t>(input.int_val);
            } else {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Property '" + meta.name + "' expects Flags bitmask or string"));
            }
            if (allowed_mask != 0u && (mask & ~allowed_mask) != 0u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Invalid flag bits 0x{:x} for property '{}'", mask & ~allowed_mask, meta.name)));
            }
            return PropertyValue::make_flags(mask);
        }
    }
    return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown PropertyType"));
}

// ============================================================================
// ComponentTypeDesc Methods
// ============================================================================

const PropertyMeta* ComponentTypeDesc::find_property(std::string_view prop_name) const noexcept {
    for (const PropertyMeta& p : properties) {
        if (p.name == prop_name) {
            return &p;
        }
    }
    return nullptr;
}

Result<PropertyValue> ComponentTypeDesc::get_property(const void* comp,
                                                      std::string_view prop_name) const {
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Null component pointer for '" + name + "'"));
    }
    const PropertyMeta* prop = find_property(prop_name);
    if (!prop) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Unknown property '" + std::string(prop_name) + "' on component '" + name + "'"));
    }
    if (!prop->getter) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Property '" + prop->name + "' on component '" + name + "' has no getter"));
    }
    auto res = prop->getter(comp);
    if (res && prop->type == PropertyType::Enum && res->string_val.empty()) {
        res->string_val = std::string(prop->enum_name_for(res->int_val));
    }
    return res;
}

Status ComponentTypeDesc::set_property(void* comp,
                                       std::string_view prop_name,
                                       const PropertyValue& value,
                                       RangePolicy range_policy) const {
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Null component pointer for '" + name + "'"));
    }
    const PropertyMeta* prop = find_property(prop_name);
    if (!prop) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unknown property '" + std::string(prop_name) + "' on component '" + name + "'"));
    }
    if (prop->read_only) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Property '" + name + "." + prop->name + "' is read-only"));
    }
    if (!prop->setter) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Property '" + name + "." + prop->name + "' has no setter"));
    }
    auto validated = validate_and_coerce_property_value(*prop, value, range_policy, true);
    if (!validated) {
        return std::unexpected(validated.error());
    }
    return prop->setter(comp, *validated);
}

Status ComponentTypeDesc::reset_property(void* comp, std::string_view prop_name) const {
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Null component pointer for '" + name + "'"));
    }
    const PropertyMeta* prop = find_property(prop_name);
    if (!prop) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unknown property '" + std::string(prop_name) + "' on component '" + name + "'"));
    }
    if (prop->read_only) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Cannot reset read-only property '" + name + "." + prop->name + "'"));
    }
    if (!prop->has_default || !prop->setter) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Property '" + name + "." + prop->name + "' has no default value"));
    }
    return prop->setter(comp, prop->default_value);
}

Result<std::string> default_serialize_component_json(const ComponentTypeDesc& desc,
                                                     const void* comp,
                                                     bool include_read_only) {
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Null component pointer for JSON serialization of '" + desc.name + "'"));
    }
    std::string out = "{";
    bool first = true;
    for (const PropertyMeta& prop : desc.properties) {
        if (!include_read_only && (!prop.serializable || prop.read_only)) {
            continue;
        }
        if (!prop.getter) {
            continue;
        }
        auto val = prop.getter(comp);
        if (!val) {
            return std::unexpected(val.error());
        }
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += escape_json_str(prop.name);
        out.push_back(':');
        out += serialize_property_value_json(prop, *val);
    }
    out.push_back('}');
    return out;
}

Status default_deserialize_component_json(const ComponentTypeDesc& desc,
                                          void* comp,
                                          std::string_view json_text,
                                          RangePolicy range_policy) {
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Null component pointer for JSON deserialization of '" + desc.name + "'"));
    }
    MiniJsonParser parser(json_text);
    auto parsed = parser.parse_document();
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    if (parsed->kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Component JSON for '" + desc.name + "' must be an object"));
    }

    // Two-phase validate-then-apply so any invalid/unknown/read-only field leaves `comp` untouched!
    std::vector<std::pair<const PropertyMeta*, PropertyValue>> staged;
    staged.reserve(parsed->obj_keys.size());

    for (size_t idx = 0u; idx < parsed->obj_keys.size(); ++idx) {
        const std::string& key = parsed->obj_keys[idx];
        const MiniJson& val = parsed->obj_vals[idx];
        const PropertyMeta* prop = desc.find_property(key);
        if (!prop) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Unknown field '" + key + "' on component '" + desc.name + "'"));
        }
        if (prop->read_only) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Read-only field '" + key + "' cannot be deserialized on component '" + desc.name + "'"));
        }
        if (!prop->setter) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Property '" + key + "' on component '" + desc.name + "' has no setter"));
        }
        auto raw_pv = mini_json_to_property_value(*prop, val);
        if (!raw_pv) {
            return std::unexpected(raw_pv.error());
        }
        auto validated = validate_and_coerce_property_value(*prop, *raw_pv, range_policy, true);
        if (!validated) {
            return std::unexpected(validated.error());
        }
        staged.emplace_back(prop, std::move(*validated));
    }

    for (const auto& [prop, pv] : staged) {
        if (auto st = prop->setter(comp, pv); !st) {
            return st;
        }
    }
    return {};
}

Result<std::string> ComponentTypeDesc::to_json(const void* comp, bool include_read_only) const {
    if (serialize_to_json) {
        return serialize_to_json(comp, include_read_only);
    }
    return default_serialize_component_json(*this, comp, include_read_only);
}

Status ComponentTypeDesc::from_json(void* comp,
                                    std::string_view json_text,
                                    RangePolicy range_policy) const {
    if (deserialize_from_json) {
        return deserialize_from_json(comp, json_text, range_policy);
    }
    return default_deserialize_component_json(*this, comp, json_text, range_policy);
}

// ============================================================================
// TypeRegistry Implementation
// ============================================================================

TypeRegistry& TypeRegistry::raw_instance() {
    static TypeRegistry reg;
    return reg;
}

void register_builtin_component_reflection() {
    std::call_once(g_builtin_reflection_once, []() {
        register_builtins_into(TypeRegistry::raw_instance());
    });
}

TypeRegistry& TypeRegistry::instance() {
    register_builtin_component_reflection();
    return raw_instance();
}

std::shared_lock<std::shared_mutex> TypeRegistry::lock_for_read() const {
    for (uint32_t n = waiting_writers_.load(std::memory_order_acquire); n != 0u;
         n = waiting_writers_.load(std::memory_order_acquire)) {
        waiting_writers_.wait(n, std::memory_order_acquire);
    }
    return std::shared_lock<std::shared_mutex>(mutex_);
}

std::unique_lock<std::shared_mutex> TypeRegistry::lock_for_write() {
    waiting_writers_.fetch_add(1u, std::memory_order_acq_rel);
    std::unique_lock<std::shared_mutex> lock(mutex_);
    waiting_writers_.fetch_sub(1u, std::memory_order_acq_rel);
    waiting_writers_.notify_all();
    return lock;
}

Status TypeRegistry::register_type(ComponentTypeDesc desc, bool allow_overwrite) {
    if (desc.name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "ComponentTypeDesc::name cannot be empty"));
    }
    // Validate every property descriptor before mutating registry state
    std::unordered_set<std::string_view> seen_props;
    seen_props.reserve(desc.properties.size());
    for (const PropertyMeta& pm : desc.properties) {
        if (pm.name.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Property name cannot be empty on component '" + desc.name + "'"));
        }
        if (!seen_props.insert(pm.name).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Duplicate property '" + pm.name + "' on component '" + desc.name + "'"));
        }
        if (pm.has_range) {
            if (!std::isfinite(pm.min_val) || !std::isfinite(pm.max_val) || pm.min_val > pm.max_val) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Invalid range on property '" + desc.name + "." + pm.name + "'"));
            }
        }
        if (!std::isfinite(pm.step) || pm.step < 0.0) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Invalid step on property '" + desc.name + "." + pm.name + "'"));
        }
    }
    if (desc.display_name.empty()) {
        desc.display_name = desc.name;
    }
    if (desc.category.empty()) {
        desc.category = desc.is_plugin_component ? "Plugin" : "Core";
    }
    if (desc.component_type_id == 0u) {
        const uint64_t h = fnv1a_64(desc.name);
        const uint32_t folded = static_cast<uint32_t>((h >> 32) ^ (h & 0xFFFFFFFFULL));
        desc.component_type_id = (folded == 0u) ? 1u : folded;
    }

    // Wire default serialize/deserialize callbacks using the finalized immutable descriptor
    auto sp = std::make_shared<ComponentTypeDesc>(std::move(desc));
    if (!sp->serialize_to_json) {
        std::weak_ptr<const ComponentTypeDesc> weak_desc = sp;
        sp->serialize_to_json = [weak_desc](const void* comp, bool include_read_only) -> Result<std::string> {
            auto locked = weak_desc.lock();
            if (!locked) {
                return std::unexpected(make_error(ErrorCode::Internal, "ComponentTypeDesc expired"));
            }
            return default_serialize_component_json(*locked, comp, include_read_only);
        };
    }
    if (!sp->deserialize_from_json) {
        std::weak_ptr<const ComponentTypeDesc> weak_desc = sp;
        sp->deserialize_from_json = [weak_desc](void* comp, std::string_view json_text, RangePolicy range_policy) -> Status {
            auto locked = weak_desc.lock();
            if (!locked) {
                return std::unexpected(make_error(ErrorCode::Internal, "ComponentTypeDesc expired"));
            }
            return default_deserialize_component_json(*locked, comp, json_text, range_policy);
        };
    }

    const auto lock = lock_for_write();
    const auto existing_it = by_name_.find(sp->name);
    if (existing_it != by_name_.end()) {
        if (!allow_overwrite) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Component type already registered: " + sp->name));
        }
        const auto& old = existing_it->second;
        if (old && !old->short_name.empty()) {
            if (auto sit = short_to_canonical_.find(old->short_name);
                sit != short_to_canonical_.end() && sit->second == old->name) {
                short_to_canonical_.erase(sit);
            }
        }
        if (old && old->component_type_id != 0u) {
            if (auto iit = id_to_canonical_.find(old->component_type_id);
                iit != id_to_canonical_.end() && iit->second == old->name) {
                id_to_canonical_.erase(iit);
            }
        }
        existing_it->second = sp;
    } else {
        insertion_order_.push_back(sp->name);
        by_name_.emplace(sp->name, sp);
    }

    if (!sp->short_name.empty()) {
        short_to_canonical_[sp->short_name] = sp->name;
    }
    if (sp->component_type_id != 0u) {
        id_to_canonical_[sp->component_type_id] = sp->name;
    }
    return {};
}

bool TypeRegistry::unregister_type(std::string_view name) {
    if (name.empty()) {
        return false;
    }
    const auto lock = lock_for_write();
    std::string canonical(name);
    auto it = by_name_.find(canonical);
    if (it == by_name_.end()) {
        auto sit = short_to_canonical_.find(canonical);
        if (sit == short_to_canonical_.end()) {
            return false;
        }
        canonical = sit->second;
        it = by_name_.find(canonical);
        if (it == by_name_.end()) {
            short_to_canonical_.erase(sit);
            return false;
        }
    }

    const auto old = it->second;
    if (old && !old->short_name.empty()) {
        if (auto sit = short_to_canonical_.find(old->short_name);
            sit != short_to_canonical_.end() && sit->second == canonical) {
            short_to_canonical_.erase(sit);
        }
    }
    if (old && old->component_type_id != 0u) {
        if (auto iit = id_to_canonical_.find(old->component_type_id);
            iit != id_to_canonical_.end() && iit->second == canonical) {
            id_to_canonical_.erase(iit);
        }
    }
    by_name_.erase(it);
    std::erase(insertion_order_, canonical);
    return true;
}

size_t TypeRegistry::unregister_by_plugin(std::string_view plugin_name) {
    if (plugin_name.empty()) {
        return 0u;
    }
    const auto lock = lock_for_write();
    std::vector<std::string> doomed;
    for (const auto& [cname, desc] : by_name_) {
        if (desc && desc->is_plugin_component && desc->plugin_name == plugin_name) {
            doomed.push_back(cname);
        }
    }
    for (const std::string& cname : doomed) {
        auto it = by_name_.find(cname);
        if (it != by_name_.end()) {
            const auto& old = it->second;
            if (old && !old->short_name.empty()) {
                if (auto sit = short_to_canonical_.find(old->short_name);
                    sit != short_to_canonical_.end() && sit->second == cname) {
                    short_to_canonical_.erase(sit);
                }
            }
            if (old && old->component_type_id != 0u) {
                if (auto iit = id_to_canonical_.find(old->component_type_id);
                    iit != id_to_canonical_.end() && iit->second == cname) {
                    id_to_canonical_.erase(iit);
                }
            }
            by_name_.erase(it);
        }
        std::erase(insertion_order_, cname);
    }
    return doomed.size();
}

std::shared_ptr<const ComponentTypeDesc> TypeRegistry::find_by_name(std::string_view name) const {
    if (name.empty()) {
        return nullptr;
    }
    const auto lock = lock_for_read();
    const std::string key(name);
    if (auto it = by_name_.find(key); it != by_name_.end()) {
        return it->second;
    }
    if (auto sit = short_to_canonical_.find(key); sit != short_to_canonical_.end()) {
        if (auto it = by_name_.find(sit->second); it != by_name_.end()) {
            return it->second;
        }
    }
    return nullptr;
}

std::shared_ptr<const ComponentTypeDesc> TypeRegistry::find_by_id(ComponentId id) const {
    if (id == 0u) {
        return nullptr;
    }
    const auto lock = lock_for_read();
    auto it = id_to_canonical_.find(id);
    if (it == id_to_canonical_.end()) {
        return nullptr;
    }
    auto nit = by_name_.find(it->second);
    return (nit != by_name_.end()) ? nit->second : nullptr;
}

bool TypeRegistry::has_type(std::string_view name) const {
    return find_by_name(name) != nullptr;
}

size_t TypeRegistry::type_count() const {
    const auto lock = lock_for_read();
    return by_name_.size();
}

std::vector<std::shared_ptr<const ComponentTypeDesc>> TypeRegistry::all_types() const {
    const auto lock = lock_for_read();
    std::vector<std::shared_ptr<const ComponentTypeDesc>> out;
    out.reserve(insertion_order_.size());
    for (const std::string& cname : insertion_order_) {
        if (auto it = by_name_.find(cname); it != by_name_.end() && it->second) {
            out.push_back(it->second);
        }
    }
    return out;
}

std::vector<std::shared_ptr<const ComponentTypeDesc>> TypeRegistry::builtin_types() const {
    const auto lock = lock_for_read();
    std::vector<std::shared_ptr<const ComponentTypeDesc>> out;
    for (const std::string& cname : insertion_order_) {
        if (auto it = by_name_.find(cname); it != by_name_.end() && it->second && !it->second->is_plugin_component) {
            out.push_back(it->second);
        }
    }
    return out;
}

std::vector<std::shared_ptr<const ComponentTypeDesc>> TypeRegistry::plugin_types() const {
    const auto lock = lock_for_read();
    std::vector<std::shared_ptr<const ComponentTypeDesc>> out;
    for (const std::string& cname : insertion_order_) {
        if (auto it = by_name_.find(cname); it != by_name_.end() && it->second && it->second->is_plugin_component) {
            out.push_back(it->second);
        }
    }
    return out;
}

} // namespace stratum::ecs
