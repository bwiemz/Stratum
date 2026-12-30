#include "stratum/ai/behavior_tree.hpp"
#include "stratum/ai/perception.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace stratum::ai {

namespace {

bool is_finite_f(float v) noexcept {
    return std::isfinite(v);
}

bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool is_composite(BtNodeKind k) noexcept {
    return k == BtNodeKind::Sequence || k == BtNodeKind::Selector || k == BtNodeKind::Parallel;
}

bool is_decorator(BtNodeKind k) noexcept {
    return k == BtNodeKind::Inverter || k == BtNodeKind::Repeater ||
           k == BtNodeKind::Cooldown || k == BtNodeKind::Condition;
}

std::string escape_quoted(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

std::string fmt_f(float v) {
    if (!std::isfinite(v) || v == 0.0f) {
        return "0.0";
    }
    const float av = std::abs(v);
    if (av < 1e-4f || av >= 1e7f) {
        return std::format("{:.9g}", v);
    }
    std::string s = std::format("{:.6f}", v);
    while (s.size() > 3u && s.back() == '0' && s[s.size() - 2u] != '.') {
        s.pop_back();
    }
    return s;
}

uint64_t hash_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

uint64_t hash_f32(uint64_t seed, float v) noexcept {
    const float norm = (v == 0.0f) ? 0.0f : v;
    uint32_t bits = 0u;
    std::memcpy(&bits, &norm, sizeof(bits));
    return hash_bytes(&bits, sizeof(bits), seed);
}

uint64_t hash_str(uint64_t seed, std::string_view sv) noexcept {
    uint64_t h = hash_u64(seed, static_cast<uint64_t>(sv.size()));
    if (!sv.empty()) {
        h = hash_bytes(sv.data(), sv.size(), h);
    }
    return h;
}

bool bb_value_is_finite(const BlackboardValue& v) noexcept {
    if (const auto* f = std::get_if<float>(&v.data)) return is_finite_f(*f);
    if (const auto* v3 = std::get_if<Vec3>(&v.data)) {
        return is_finite_f(v3->x) && is_finite_f(v3->y) && is_finite_f(v3->z);
    }
    return true;
}

scene::JsonValue to_json_f3(Float3 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    a.push_back(static_cast<double>(v.z));
    return a;
}

bool try_json_f32(const scene::JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (std::abs(v->number_val) > static_cast<double>(std::numeric_limits<float>::max())) return false;
    out = static_cast<float>(v->number_val);
    return true;
}

bool try_json_u32(const scene::JsonValue* v, uint32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (v->number_val < 0.0 || v->number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
        std::floor(v->number_val) != v->number_val) {
        return false;
    }
    out = static_cast<uint32_t>(v->number_val);
    return true;
}

bool try_json_i32(const scene::JsonValue* v, int32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (v->number_val < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        v->number_val > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
        std::floor(v->number_val) != v->number_val) {
        return false;
    }
    out = static_cast<int32_t>(v->number_val);
    return true;
}

bool try_json_f3(const scene::JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    return try_json_f32(&v->array_val[0], out.x) &&
           try_json_f32(&v->array_val[1], out.y) &&
           try_json_f32(&v->array_val[2], out.z);
}

// --- Lexer for .stbt DSL ---

struct StbtLexer {
    std::string_view src;
    size_t pos = 0u;
    uint32_t line = 1u;

    void skip_ws_and_comments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == '\n') {
                ++line;
                ++pos;
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                ++pos;
            } else if (c == '#' || (c == '/' && pos + 1u < src.size() && src[pos + 1u] == '/')) {
                while (pos < src.size() && src[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] bool eof() noexcept {
        skip_ws_and_comments();
        return pos >= src.size();
    }

    [[nodiscard]] char peek() noexcept {
        skip_ws_and_comments();
        return (pos < src.size()) ? src[pos] : '\0';
    }

    bool consume(char ch) noexcept {
        skip_ws_and_comments();
        if (pos < src.size() && src[pos] == ch) {
            ++pos;
            return true;
        }
        return false;
    }

    Result<std::string> read_ident() {
        skip_ws_and_comments();
        const size_t start = pos;
        while (pos < src.size()) {
            const unsigned char c = static_cast<unsigned char>(src[pos]);
            if (std::isalnum(c) || c == '_') {
                ++pos;
            } else {
                break;
            }
        }
        if (pos == start) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected identifier", line)));
        }
        return std::string(src.substr(start, pos - start));
    }

    Result<std::string> read_op_token() {
        skip_ws_and_comments();
        if (pos >= src.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected operator", line)));
        }
        if (src[pos] == '"') {
            return read_string();
        }
        if (pos + 1u < src.size()) {
            const std::string_view two = src.substr(pos, 2u);
            if (two == "==" || two == "!=" || two == "<=" || two == ">=") {
                pos += 2u;
                return std::string(two);
            }
        }
        if (src[pos] == '<' || src[pos] == '>') {
            const char c = src[pos++];
            return std::string(1u, c);
        }
        return read_ident();
    }

    Result<std::string> read_string() {
        skip_ws_and_comments();
        if (pos >= src.size() || src[pos] != '"') {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected quoted string", line)));
        }
        ++pos;
        std::string out;
        while (pos < src.size()) {
            const char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= src.size()) break;
                const char esc = src[pos++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(esc); break;
                }
            } else {
                if (c == '\n') ++line;
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unterminated string literal", line)));
    }

    Result<uint32_t> read_u32() {
        skip_ws_and_comments();
        const size_t start = pos;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos == start) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected uint32", line)));
        }
        uint32_t val = 0u;
        const auto [ptr, ec] = std::from_chars(src.data() + start, src.data() + pos, val);
        if (ec != std::errc{} || ptr != src.data() + pos) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: invalid uint32", line)));
        }
        return val;
    }

    Result<int32_t> read_i32() {
        skip_ws_and_comments();
        const size_t start = pos;
        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos == start || (pos == start + 1u && (src[start] == '+' || src[start] == '-'))) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected int32", line)));
        }
        int32_t val = 0;
        const auto [ptr, ec] = std::from_chars(src.data() + start, src.data() + pos, val);
        if (ec != std::errc{} || ptr != src.data() + pos) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: invalid int32", line)));
        }
        return val;
    }

    Result<float> read_float() {
        skip_ws_and_comments();
        const size_t start = pos;
        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
        while (pos < src.size()) {
            const char c = src[pos];
            if (std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == 'e' || c == 'E' ||
                ((c == '+' || c == '-') && pos > start && (src[pos - 1u] == 'e' || src[pos - 1u] == 'E'))) {
                ++pos;
            } else {
                break;
            }
        }
        if (pos == start) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected float", line)));
        }
        std::string tmp(src.substr(start, pos - start));
        char* end_ptr = nullptr;
        const double dv = std::strtod(tmp.c_str(), &end_ptr);
        if (end_ptr != tmp.c_str() + tmp.size() || !std::isfinite(dv) ||
            std::abs(dv) > static_cast<double>(std::numeric_limits<float>::max())) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: invalid float '{}'", line, tmp)));
        }
        return static_cast<float>(dv);
    }

    Result<bool> read_bool() {
        auto id = read_ident();
        if (!id) return std::unexpected(id.error());
        if (*id == "true") return true;
        if (*id == "false") return false;
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected 'true' or 'false', got '{}'", line, *id)));
    }

    Result<Float3> read_float3() {
        if (!consume('[')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        auto x = read_float(); if (!x) return std::unexpected(x.error());
        (void)consume(',');
        auto y = read_float(); if (!y) return std::unexpected(y.error());
        (void)consume(',');
        auto z = read_float(); if (!z) return std::unexpected(z.error());
        if (!consume(']')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", line)));
        return Float3{*x, *y, *z};
    }

    Result<std::vector<uint32_t>> read_u32_array() {
        if (!consume('[')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        std::vector<uint32_t> out;
        while (!eof()) {
            if (consume(']')) return out;
            auto v = read_u32();
            if (!v) return std::unexpected(v.error());
            out.push_back(*v);
            (void)consume(',');
        }
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unterminated uint32 array", line)));
    }

    Result<BlackboardValue> read_typed_bb_value() {
        auto type_tok = read_ident();
        if (!type_tok) return std::unexpected(type_tok.error());
        BlackboardValueType vt = BlackboardValueType::None;
        if (!parse_blackboard_type(*type_tok, vt)) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: unknown blackboard value type '{}'", line, *type_tok)));
        }
        if (vt == BlackboardValueType::None) {
            return BlackboardValue{};
        }
        switch (vt) {
            case BlackboardValueType::Bool: {
                auto b = read_bool(); if (!b) return std::unexpected(b.error());
                return BlackboardValue::make_bool(*b);
            }
            case BlackboardValueType::Int: {
                auto iv = read_i32(); if (!iv) return std::unexpected(iv.error());
                return BlackboardValue::make_int(*iv);
            }
            case BlackboardValueType::Float: {
                auto fv = read_float(); if (!fv) return std::unexpected(fv.error());
                return BlackboardValue::make_float(*fv);
            }
            case BlackboardValueType::Vec3: {
                auto v3 = read_float3(); if (!v3) return std::unexpected(v3.error());
                return BlackboardValue::make_vec3(Vec3(*v3));
            }
            case BlackboardValueType::String: {
                auto s = read_string(); if (!s) return std::unexpected(s.error());
                return BlackboardValue::make_string(std::move(*s));
            }
            case BlackboardValueType::Entity: {
                auto u = read_u32(); if (!u) return std::unexpected(u.error());
                return BlackboardValue::make_entity(ecs::Entity{*u, 0u});
            }
            case BlackboardValueType::None:
                return BlackboardValue{};
        }
        return BlackboardValue{};
    }
};

std::string format_typed_bb_value(const BlackboardValue& v) {
    switch (v.type()) {
        case BlackboardValueType::None:
            return "None";
        case BlackboardValueType::Bool:
            return std::get<bool>(v.data) ? "Bool true" : "Bool false";
        case BlackboardValueType::Int:
            return std::format("Int {}", std::get<int32_t>(v.data));
        case BlackboardValueType::Float:
            return "Float " + fmt_f(std::get<float>(v.data));
        case BlackboardValueType::Vec3: {
            const Vec3 p = std::get<Vec3>(v.data);
            return std::format("Vec3 [{}, {}, {}]", fmt_f(p.x), fmt_f(p.y), fmt_f(p.z));
        }
        case BlackboardValueType::Entity:
            return std::format("Entity {}", std::get<ecs::Entity>(v.data).index);
        case BlackboardValueType::String:
            return "String " + escape_quoted(std::get<std::string>(v.data));
    }
    return "None";
}

} // namespace

// --- Enum conversions ---

std::string_view bt_status_name(BtStatus status) noexcept {
    switch (status) {
        case BtStatus::Success: return "Success";
        case BtStatus::Failure: return "Failure";
        case BtStatus::Running: return "Running";
    }
    return "Failure";
}

std::string_view bt_node_kind_name(BtNodeKind kind) noexcept {
    switch (kind) {
        case BtNodeKind::Sequence:        return "Sequence";
        case BtNodeKind::Selector:        return "Selector";
        case BtNodeKind::Parallel:        return "Parallel";
        case BtNodeKind::Inverter:        return "Inverter";
        case BtNodeKind::Repeater:        return "Repeater";
        case BtNodeKind::Cooldown:        return "Cooldown";
        case BtNodeKind::Condition:       return "Condition";
        case BtNodeKind::Wait:            return "Wait";
        case BtNodeKind::SetBlackboard:   return "SetBlackboard";
        case BtNodeKind::ClearBlackboard: return "ClearBlackboard";
        case BtNodeKind::MoveTo:          return "MoveTo";
        case BtNodeKind::EmitSound:       return "EmitSound";
        case BtNodeKind::SetAnimParam:    return "SetAnimParam";
        case BtNodeKind::CustomLeaf:      return "CustomLeaf";
    }
    return "Wait";
}

bool parse_bt_node_kind(std::string_view sv, BtNodeKind& out) noexcept {
    if (sv == "Sequence")        { out = BtNodeKind::Sequence;        return true; }
    if (sv == "Selector")        { out = BtNodeKind::Selector;        return true; }
    if (sv == "Parallel")        { out = BtNodeKind::Parallel;        return true; }
    if (sv == "Inverter")        { out = BtNodeKind::Inverter;        return true; }
    if (sv == "Repeater")        { out = BtNodeKind::Repeater;        return true; }
    if (sv == "Cooldown")        { out = BtNodeKind::Cooldown;        return true; }
    if (sv == "Condition")       { out = BtNodeKind::Condition;       return true; }
    if (sv == "Wait")            { out = BtNodeKind::Wait;            return true; }
    if (sv == "SetBlackboard")   { out = BtNodeKind::SetBlackboard;   return true; }
    if (sv == "ClearBlackboard") { out = BtNodeKind::ClearBlackboard; return true; }
    if (sv == "MoveTo")          { out = BtNodeKind::MoveTo;          return true; }
    if (sv == "EmitSound")       { out = BtNodeKind::EmitSound;       return true; }
    if (sv == "SetAnimParam")    { out = BtNodeKind::SetAnimParam;    return true; }
    if (sv == "CustomLeaf")      { out = BtNodeKind::CustomLeaf;      return true; }
    return false;
}

std::string_view bt_parallel_policy_name(BtParallelPolicy policy) noexcept {
    switch (policy) {
        case BtParallelPolicy::RequireAll: return "RequireAll";
        case BtParallelPolicy::RequireOne: return "RequireOne";
    }
    return "RequireAll";
}

bool parse_bt_parallel_policy(std::string_view sv, BtParallelPolicy& out) noexcept {
    if (sv == "RequireAll") { out = BtParallelPolicy::RequireAll; return true; }
    if (sv == "RequireOne") { out = BtParallelPolicy::RequireOne; return true; }
    return false;
}

std::string_view bt_compare_op_name(BtCompareOp op) noexcept {
    switch (op) {
        case BtCompareOp::Equal:        return "==";
        case BtCompareOp::NotEqual:     return "!=";
        case BtCompareOp::Less:         return "<";
        case BtCompareOp::LessEqual:    return "<=";
        case BtCompareOp::Greater:      return ">";
        case BtCompareOp::GreaterEqual: return ">=";
        case BtCompareOp::IsSet:        return "IsSet";
        case BtCompareOp::NotSet:       return "NotSet";
    }
    return "IsSet";
}

bool parse_bt_compare_op(std::string_view sv, BtCompareOp& out) noexcept {
    if (sv == "==" || sv == "Equal")        { out = BtCompareOp::Equal;        return true; }
    if (sv == "!=" || sv == "NotEqual")     { out = BtCompareOp::NotEqual;     return true; }
    if (sv == "<"  || sv == "Less")         { out = BtCompareOp::Less;         return true; }
    if (sv == "<=" || sv == "LessEqual")    { out = BtCompareOp::LessEqual;    return true; }
    if (sv == ">"  || sv == "Greater")      { out = BtCompareOp::Greater;      return true; }
    if (sv == ">=" || sv == "GreaterEqual") { out = BtCompareOp::GreaterEqual; return true; }
    if (sv == "IsSet")                      { out = BtCompareOp::IsSet;        return true; }
    if (sv == "NotSet")                     { out = BtCompareOp::NotSet;       return true; }
    return false;
}

// --- Validation & canonical hash ---

Status validate_behavior_tree(const BehaviorTreeAsset& asset) {
    if (asset.version == 0u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "BehaviorTree version must be >= 1"));
    }
    if (asset.version > kCurrentBtVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported BehaviorTree version {} (max {})", asset.version, kCurrentBtVersion)));
    }
    if (asset.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "BehaviorTree name must not be empty"));
    }
    if (asset.nodes.empty() || asset.nodes.size() > kMaxBtNodes) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "BehaviorTree node count out of bounds"));
    }

    std::unordered_map<uint32_t, size_t> id_to_idx;
    id_to_idx.reserve(asset.nodes.size());
    for (size_t i = 0; i < asset.nodes.size(); ++i) {
        const BtNode& n = asset.nodes[i];
        if (n.id == 0u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "BehaviorTree node id must be non-zero"));
        }
        if (n.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, std::format("BehaviorTree node {} has empty name", n.id)));
        }
        if (!id_to_idx.emplace(n.id, i).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Duplicate BehaviorTree node id {}", n.id)));
        }
        if (n.children.size() > kMaxBtChildrenPerNode) {
            return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Node '{}' exceeds max child count", n.name)));
        }
        if (!is_finite_f(n.duration_sec) || n.duration_sec < 0.0f ||
            !is_finite_f3(n.target_pos) ||
            !is_finite_f(n.arrival_tolerance) || n.arrival_tolerance < 0.0f ||
            !is_finite_f(n.speed_scale) || n.speed_scale <= 0.0f ||
            !is_finite_f(n.sound_loudness) || n.sound_loudness <= 0.0f ||
            !is_finite_f(n.anim_float_val) ||
            !bb_value_is_finite(n.value)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("BehaviorTree node '{}' has invalid or non-finite numeric parameter", n.name)));
        }

        // Strict arity enforcement
        if (is_composite(n.kind)) {
            if (n.children.empty()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Composite node '{}' ({}) requires at least 1 child", n.name, bt_node_kind_name(n.kind))));
            }
        } else if (is_decorator(n.kind)) {
            if (n.children.size() != 1u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Decorator node '{}' ({}) requires exactly 1 child (got {})",
                                n.name, bt_node_kind_name(n.kind), n.children.size())));
            }
        } else {
            if (!n.children.empty()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Leaf node '{}' ({}) cannot have children", n.name, bt_node_kind_name(n.kind))));
            }
        }

        // Per-kind field checks
        switch (n.kind) {
            case BtNodeKind::Condition:
                if (n.bb_key.empty()) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Condition '{}' requires bb_key", n.name)));
                }
                if (n.compare_op != BtCompareOp::IsSet && n.compare_op != BtCompareOp::NotSet) {
                    if (n.value.is_none()) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            std::format("Condition '{}' comparison requires a typed value", n.name)));
                    }
                    if ((n.compare_op == BtCompareOp::Less || n.compare_op == BtCompareOp::LessEqual ||
                         n.compare_op == BtCompareOp::Greater || n.compare_op == BtCompareOp::GreaterEqual) &&
                        !n.value.is_int() && !n.value.is_float()) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            std::format("Condition '{}' ordering op requires Int or Float value", n.name)));
                    }
                }
                break;
            case BtNodeKind::SetBlackboard:
                if (n.bb_key.empty() || (n.bb_source_key.empty() && n.value.is_none())) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("SetBlackboard '{}' requires bb_key and either value or copy_from", n.name)));
                }
                break;
            case BtNodeKind::ClearBlackboard:
                if (n.bb_key.empty()) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, std::format("ClearBlackboard '{}' requires bb_key", n.name)));
                }
                break;
            case BtNodeKind::SetAnimParam:
                if (n.anim_param_name.empty()) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, std::format("SetAnimParam '{}' requires anim_param_name", n.name)));
                }
                break;
            case BtNodeKind::CustomLeaf:
                if (n.custom_type.empty() || n.custom_args.size() > kMaxBtCustomArgs) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, std::format("CustomLeaf '{}' has invalid custom_type or args", n.name)));
                }
                break;
            default:
                break;
        }
    }

    auto root_it = id_to_idx.find(asset.root_id);
    if (root_it == id_to_idx.end()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("BehaviorTree root_id {} not found", asset.root_id)));
    }

    // Strict tree & cycle validation across ALL nodes (rejects cycles, self-loops, and shared-parent DAGs!)
    std::vector<uint32_t> parent_count(asset.nodes.size(), 0u);
    for (size_t i = 0; i < asset.nodes.size(); ++i) {
        const BtNode& n = asset.nodes[i];
        for (uint32_t cid : n.children) {
            if (cid == n.id) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BehaviorTree self-loop on node {}", n.id)));
            }
            auto cit = id_to_idx.find(cid);
            if (cit == id_to_idx.end()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BehaviorTree node '{}' references missing child {}", n.name, cid)));
            }
            if (cit->second == root_it->second) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "BehaviorTree root node cannot be referenced as a child (cycle)"));
            }
            if (++parent_count[cit->second] > 1u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BehaviorTree node {} has multiple parents (must be a strict tree)", cid)));
            }
        }
    }

    // 3-color DFS across ALL nodes catches disconnected cycles too
    std::vector<uint8_t> color(asset.nodes.size(), 0u); // 0=unvisited, 1=visiting, 2=done
    auto dfs = [&](auto& self, size_t idx) -> bool {
        color[idx] = 1u;
        for (uint32_t cid : asset.nodes[idx].children) {
            const size_t cidx = id_to_idx.at(cid);
            if (color[cidx] == 1u) return false;
            if (color[cidx] == 0u && !self(self, cidx)) return false;
        }
        color[idx] = 2u;
        return true;
    };
    for (size_t i = 0; i < asset.nodes.size(); ++i) {
        if (color[i] == 0u && !dfs(dfs, i)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "BehaviorTree contains a cycle"));
        }
    }

    return {};
}

uint64_t compute_behavior_tree_hash(const BehaviorTreeAsset& asset) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, asset.version);
    h = hash_str(h, asset.name);
    h = hash_u64(h, asset.root_id);
    h = hash_u64(h, static_cast<uint64_t>(asset.nodes.size()));
    for (const BtNode& n : asset.nodes) {
        h = hash_u64(h, n.id);
        h = hash_u64(h, static_cast<uint64_t>(n.kind));
        h = hash_str(h, n.name);
        h = hash_u64(h, static_cast<uint64_t>(n.children.size()));
        for (uint32_t c : n.children) h = hash_u64(h, c);
        h = hash_u64(h, static_cast<uint64_t>(n.parallel_policy));
        h = hash_u64(h, n.repeat_count);
        h = hash_u64(h, n.stop_on_failure ? 1u : 0u);
        h = hash_f32(h, n.duration_sec);
        h = hash_str(h, n.bb_key);
        h = hash_str(h, n.bb_source_key);
        h = hash_u64(h, static_cast<uint64_t>(n.compare_op));
        h = hash_u64(h, static_cast<uint64_t>(n.value.type()));
        switch (n.value.type()) {
            case BlackboardValueType::None: break;
            case BlackboardValueType::Bool: h = hash_u64(h, std::get<bool>(n.value.data) ? 1u : 0u); break;
            case BlackboardValueType::Int: h = hash_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(std::get<int32_t>(n.value.data)))); break;
            case BlackboardValueType::Float: h = hash_f32(h, std::get<float>(n.value.data)); break;
            case BlackboardValueType::Vec3: {
                const Vec3 v = std::get<Vec3>(n.value.data);
                h = hash_f32(h, v.x); h = hash_f32(h, v.y); h = hash_f32(h, v.z);
                break;
            }
            case BlackboardValueType::Entity: h = hash_u64(h, std::get<ecs::Entity>(n.value.data).packed()); break;
            case BlackboardValueType::String: h = hash_str(h, std::get<std::string>(n.value.data)); break;
        }
        h = hash_str(h, n.target_key);
        h = hash_f32(h, n.target_pos.x); h = hash_f32(h, n.target_pos.y); h = hash_f32(h, n.target_pos.z);
        h = hash_f32(h, n.arrival_tolerance);
        h = hash_f32(h, n.speed_scale);
        h = hash_f32(h, n.sound_loudness);
        h = hash_str(h, n.sound_tag);
        h = hash_str(h, n.anim_param_name);
        h = hash_u64(h, static_cast<uint64_t>(n.anim_param_type));
        h = hash_f32(h, n.anim_float_val);
        h = hash_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(n.anim_int_val)));
        h = hash_u64(h, n.anim_bool_val ? 1u : 0u);
        h = hash_str(h, n.custom_type);
        h = hash_u64(h, static_cast<uint64_t>(n.custom_args.size()));
        for (const auto& [ak, av] : n.custom_args) {
            h = hash_str(h, ak);
            h = hash_str(h, av);
        }
    }
    return (h == 0u) ? 1u : h;
}

// --- .stbt DSL parse & format ---

Result<BehaviorTreeAsset> parse_stbt(std::string_view src) {
    StbtLexer lex{src, 0u, 1u};
    auto kw = lex.read_ident();
    if (!kw || *kw != "behavior_tree") {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected 'behavior_tree' header", lex.line)));
    }
    auto bname = lex.read_string();
    if (!bname) return std::unexpected(bname.error());
    if (!lex.consume('{')) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '{{'", lex.line)));
    }

    BehaviorTreeAsset asset{};
    asset.name = std::move(*bname);
    bool closed = false;

    while (!lex.eof()) {
        if (lex.consume('}')) {
            closed = true;
            break;
        }
        auto tok = lex.read_ident();
        if (!tok) return std::unexpected(tok.error());

        if (*tok == "version") {
            if (!lex.consume(':')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ':'", lex.line)));
            auto v = lex.read_u32(); if (!v) return std::unexpected(v.error());
            asset.version = *v;
            (void)lex.consume(',');
        } else if (*tok == "root") {
            if (!lex.consume(':')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ':'", lex.line)));
            auto v = lex.read_u32(); if (!v) return std::unexpected(v.error());
            asset.root_id = *v;
            (void)lex.consume(',');
        } else if (*tok == "node") {
            if (asset.nodes.size() >= kMaxBtNodes) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "BehaviorTree exceeds max node count"));
            }
            auto nid = lex.read_u32(); if (!nid) return std::unexpected(nid.error());
            auto nname = lex.read_string(); if (!nname) return std::unexpected(nname.error());
            if (!lex.consume('{')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '{{'", lex.line)));
            BtNode node{};
            node.id = *nid;
            node.name = std::move(*nname);
            bool saw_kind = false;
            bool closed_node = false;

            while (!lex.eof()) {
                if (lex.consume('}')) {
                    closed_node = true;
                    break;
                }
                auto field = lex.read_ident(); if (!field) return std::unexpected(field.error());
                if (!lex.consume(':')) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: expected ':' after node field '{}'", lex.line, *field)));
                }
                if (*field == "kind") {
                    std::string ks;
                    if (lex.peek() == '"') {
                        auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                        ks = std::move(*r);
                    } else {
                        auto r = lex.read_ident(); if (!r) return std::unexpected(r.error());
                        ks = std::move(*r);
                    }
                    if (!parse_bt_node_kind(ks, node.kind)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unknown BT node kind '{}'", lex.line, ks)));
                    }
                    saw_kind = true;
                } else if (*field == "children") {
                    auto r = lex.read_u32_array(); if (!r) return std::unexpected(r.error());
                    node.children = std::move(*r);
                } else if (*field == "child") {
                    auto r = lex.read_u32(); if (!r) return std::unexpected(r.error());
                    node.children.assign(1u, *r);
                } else if (*field == "policy") {
                    auto r = lex.read_ident(); if (!r) return std::unexpected(r.error());
                    if (!parse_bt_parallel_policy(*r, node.parallel_policy)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unknown parallel policy '{}'", lex.line, *r)));
                    }
                } else if (*field == "repeat") {
                    auto r = lex.read_u32(); if (!r) return std::unexpected(r.error());
                    node.repeat_count = *r;
                } else if (*field == "stop_on_failure") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.stop_on_failure = *r;
                } else if (*field == "duration" || *field == "cooldown") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.duration_sec = *r;
                } else if (*field == "key") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.bb_key = std::move(*r);
                } else if (*field == "copy_from") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.bb_source_key = std::move(*r);
                } else if (*field == "op") {
                    auto r = lex.read_op_token(); if (!r) return std::unexpected(r.error());
                    if (!parse_bt_compare_op(*r, node.compare_op)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unknown compare op '{}'", lex.line, *r)));
                    }
                } else if (*field == "value") {
                    auto r = lex.read_typed_bb_value(); if (!r) return std::unexpected(r.error());
                    node.value = std::move(*r);
                } else if (*field == "target_key") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.target_key = std::move(*r);
                } else if (*field == "target_pos") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.target_pos = *r;
                } else if (*field == "arrival_tolerance") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.arrival_tolerance = *r;
                } else if (*field == "speed_scale") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.speed_scale = *r;
                } else if (*field == "loudness") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.sound_loudness = *r;
                } else if (*field == "tag") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.sound_tag = std::move(*r);
                } else if (*field == "param") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.anim_param_name = std::move(*r);
                } else if (*field == "param_type") {
                    auto r = lex.read_ident(); if (!r) return std::unexpected(r.error());
                    if (!animation::parse_anim_param_type(*r, node.anim_param_type)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unknown anim param_type '{}'", lex.line, *r)));
                    }
                } else if (*field == "float_val") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.anim_float_val = *r;
                } else if (*field == "int_val") {
                    auto r = lex.read_i32(); if (!r) return std::unexpected(r.error());
                    node.anim_int_val = *r;
                } else if (*field == "bool_val") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.anim_bool_val = *r;
                } else if (*field == "custom_type") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.custom_type = std::move(*r);
                } else if (*field == "arg") {
                    auto ak = lex.read_string(); if (!ak) return std::unexpected(ak.error());
                    if (!lex.consume('=')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '=' in arg", lex.line)));
                    auto av = lex.read_string(); if (!av) return std::unexpected(av.error());
                    node.custom_args.insert_or_assign(std::move(*ak), std::move(*av));
                } else {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: unknown BT node field '{}'", lex.line, *field)));
                }
                (void)lex.consume(',');
            }
            if (!closed_node || !saw_kind) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: invalid or unterminated node '{}'", lex.line, node.name)));
            }
            asset.nodes.push_back(std::move(node));
        } else {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: unexpected token '{}' in behavior_tree", lex.line, *tok)));
        }
    }

    if (!closed) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated behavior_tree block"));
    }
    if (!lex.eof()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected trailing tokens after behavior_tree"));
    }
    if (auto vst = validate_behavior_tree(asset); !vst) {
        return std::unexpected(vst.error());
    }
    return asset;
}

std::string format_stbt(const BehaviorTreeAsset& asset) {
    std::string out;
    out.reserve(512u + asset.nodes.size() * 144u);
    out += "behavior_tree " + escape_quoted(asset.name) + " {\n";
    out += std::format("  version: {}\n", asset.version);
    out += std::format("  root: {}\n", asset.root_id);

    for (const BtNode& n : asset.nodes) {
        out += std::format("\n  node {} {} {{\n", n.id, escape_quoted(n.name));
        out += std::format("    kind: {}\n", bt_node_kind_name(n.kind));

        if (!n.children.empty()) {
            out += "    children: [";
            for (size_t i = 0; i < n.children.size(); ++i) {
                if (i > 0u) out += ", ";
                out += std::to_string(n.children[i]);
            }
            out += "]\n";
        }

        switch (n.kind) {
            case BtNodeKind::Parallel:
                out += std::format("    policy: {}\n", bt_parallel_policy_name(n.parallel_policy));
                break;
            case BtNodeKind::Repeater:
                out += std::format("    repeat: {}\n", n.repeat_count);
                out += std::format("    stop_on_failure: {}\n", n.stop_on_failure ? "true" : "false");
                break;
            case BtNodeKind::Cooldown:
                out += "    cooldown: " + fmt_f(n.duration_sec) + "\n";
                break;
            case BtNodeKind::Condition:
                out += "    key: " + escape_quoted(n.bb_key) + "\n";
                out += std::format("    op: {}\n", bt_compare_op_name(n.compare_op));
                if (!n.value.is_none()) {
                    out += "    value: " + format_typed_bb_value(n.value) + "\n";
                }
                break;
            case BtNodeKind::Wait:
                out += "    duration: " + fmt_f(n.duration_sec) + "\n";
                break;
            case BtNodeKind::SetBlackboard:
                out += "    key: " + escape_quoted(n.bb_key) + "\n";
                if (!n.bb_source_key.empty()) {
                    out += "    copy_from: " + escape_quoted(n.bb_source_key) + "\n";
                }
                if (!n.value.is_none()) {
                    out += "    value: " + format_typed_bb_value(n.value) + "\n";
                }
                break;
            case BtNodeKind::ClearBlackboard:
                out += "    key: " + escape_quoted(n.bb_key) + "\n";
                break;
            case BtNodeKind::MoveTo:
                if (!n.target_key.empty()) {
                    out += "    target_key: " + escape_quoted(n.target_key) + "\n";
                }
                out += std::format("    target_pos: [{}, {}, {}]\n",
                                   fmt_f(n.target_pos.x), fmt_f(n.target_pos.y), fmt_f(n.target_pos.z));
                out += "    arrival_tolerance: " + fmt_f(n.arrival_tolerance) + "\n";
                out += "    speed_scale: " + fmt_f(n.speed_scale) + "\n";
                break;
            case BtNodeKind::EmitSound:
                out += "    loudness: " + fmt_f(n.sound_loudness) + "\n";
                if (!n.sound_tag.empty()) {
                    out += "    tag: " + escape_quoted(n.sound_tag) + "\n";
                }
                break;
            case BtNodeKind::SetAnimParam:
                out += "    param: " + escape_quoted(n.anim_param_name) + "\n";
                out += std::format("    param_type: {}\n", animation::anim_param_type_name(n.anim_param_type));
                if (n.anim_param_type == animation::AnimGraphParamType::Float) {
                    out += "    float_val: " + fmt_f(n.anim_float_val) + "\n";
                } else if (n.anim_param_type == animation::AnimGraphParamType::Int) {
                    out += std::format("    int_val: {}\n", n.anim_int_val);
                } else if (n.anim_param_type == animation::AnimGraphParamType::Bool) {
                    out += std::format("    bool_val: {}\n", n.anim_bool_val ? "true" : "false");
                }
                break;
            case BtNodeKind::CustomLeaf:
                out += "    custom_type: " + escape_quoted(n.custom_type) + "\n";
                for (const auto& [ak, av] : n.custom_args) {
                    out += std::format("    arg: {} = {}\n", escape_quoted(ak), escape_quoted(av));
                }
                break;
            case BtNodeKind::Sequence:
            case BtNodeKind::Selector:
            case BtNodeKind::Inverter:
                break;
        }
        out += "  }\n";
    }
    out += "}\n";
    return out;
}

Result<BehaviorTreeAsset> load_stbt(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed to open .stbt file: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();

    size_t first = 0u;
    while (first < content.size() && std::isspace(static_cast<unsigned char>(content[first]))) ++first;
    if (first < content.size() && content[first] == '{') {
        auto jv = scene::parse_json(content);
        if (!jv) return std::unexpected(jv.error());
        return bt_from_json(*jv);
    }
    return parse_stbt(content);
}

Status save_stbt(const std::filesystem::path& path, const BehaviorTreeAsset& asset) {
    if (auto vst = validate_behavior_tree(asset); !vst) {
        return vst;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed creating .stbt directory: " + ec.message()));
        }
    }
    const std::string text = format_stbt(asset);
    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), tmp_seq.fetch_add(1u, std::memory_order_relaxed));
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed creating temp .stbt file"));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing temp .stbt file"));
        }
    }
    auto rst = core::os_atomic_replace_file(tmp_path, path);
    if (!rst) {
        std::filesystem::remove(tmp_path, ec);
    }
    return rst;
}

// --- Lossless JSON roundtrip ---

scene::JsonValue bt_to_json(const BehaviorTreeAsset& asset) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("version", static_cast<double>(asset.version));
    root.set("name", asset.name);
    root.set("root_id", static_cast<double>(asset.root_id));

    scene::JsonValue nodes = scene::JsonValue::make_array();
    for (const BtNode& n : asset.nodes) {
        scene::JsonValue nj = scene::JsonValue::make_object();
        nj.set("id", static_cast<double>(n.id));
        nj.set("kind", std::string(bt_node_kind_name(n.kind)));
        nj.set("name", n.name);

        scene::JsonValue ch = scene::JsonValue::make_array();
        for (uint32_t cid : n.children) ch.push_back(static_cast<double>(cid));
        nj.set("children", std::move(ch));

        nj.set("parallel_policy", std::string(bt_parallel_policy_name(n.parallel_policy)));
        nj.set("repeat_count", static_cast<double>(n.repeat_count));
        nj.set("stop_on_failure", n.stop_on_failure);
        nj.set("duration_sec", static_cast<double>(n.duration_sec));
        nj.set("bb_key", n.bb_key);
        nj.set("bb_source_key", n.bb_source_key);
        nj.set("compare_op", std::string(bt_compare_op_name(n.compare_op)));

        scene::JsonValue vj = scene::JsonValue::make_object();
        vj.set("type", std::string(blackboard_type_name(n.value.type())));
        switch (n.value.type()) {
            case BlackboardValueType::None: break;
            case BlackboardValueType::Bool: vj.set("val", std::get<bool>(n.value.data)); break;
            case BlackboardValueType::Int: vj.set("val", static_cast<double>(std::get<int32_t>(n.value.data))); break;
            case BlackboardValueType::Float: vj.set("val", static_cast<double>(std::get<float>(n.value.data))); break;
            case BlackboardValueType::Vec3: vj.set("val", to_json_f3(std::get<Vec3>(n.value.data).to_float3())); break;
            case BlackboardValueType::Entity: vj.set("val", static_cast<double>(std::get<ecs::Entity>(n.value.data).index)); break;
            case BlackboardValueType::String: vj.set("val", std::get<std::string>(n.value.data)); break;
        }
        nj.set("value", std::move(vj));

        nj.set("target_key", n.target_key);
        nj.set("target_pos", to_json_f3(n.target_pos));
        nj.set("arrival_tolerance", static_cast<double>(n.arrival_tolerance));
        nj.set("speed_scale", static_cast<double>(n.speed_scale));
        nj.set("sound_loudness", static_cast<double>(n.sound_loudness));
        nj.set("sound_tag", n.sound_tag);
        nj.set("anim_param_name", n.anim_param_name);
        nj.set("anim_param_type", std::string(animation::anim_param_type_name(n.anim_param_type)));
        nj.set("anim_float_val", static_cast<double>(n.anim_float_val));
        nj.set("anim_int_val", static_cast<double>(n.anim_int_val));
        nj.set("anim_bool_val", n.anim_bool_val);
        nj.set("custom_type", n.custom_type);

        scene::JsonValue args_j = scene::JsonValue::make_object();
        for (const auto& [ak, av] : n.custom_args) {
            args_j.set(ak, av);
        }
        nj.set("custom_args", std::move(args_j));
        nodes.push_back(std::move(nj));
    }
    root.set("nodes", std::move(nodes));
    return root;
}

Result<BehaviorTreeAsset> bt_from_json(const scene::JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "BehaviorTree JSON must be an object"));
    }
    BehaviorTreeAsset asset{};
    if (const auto* v = json.find("version"); v && !try_json_u32(v, asset.version)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid BehaviorTree JSON version"));
    }
    if (const auto* nm = json.find("name"); nm && nm->is_string()) {
        asset.name = nm->string_val;
    } else {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing BehaviorTree JSON name"));
    }
    if (!try_json_u32(json.find("root_id"), asset.root_id)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid BehaviorTree JSON root_id"));
    }
    const auto* nodes_j = json.find("nodes");
    if (!nodes_j || !nodes_j->is_array() || nodes_j->array_val.size() > kMaxBtNodes) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid BehaviorTree JSON nodes"));
    }

    asset.nodes.reserve(nodes_j->array_val.size());
    for (const scene::JsonValue& nj : nodes_j->array_val) {
        if (!nj.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "BT node must be object"));
        BtNode n{};
        if (!try_json_u32(nj.find("id"), n.id)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid BT node id"));
        const auto* kj = nj.find("kind");
        const auto* nnj = nj.find("name");
        if (!kj || !kj->is_string() || !parse_bt_node_kind(kj->string_val, n.kind) || !nnj || !nnj->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid BT node kind or name"));
        }
        n.name = nnj->string_val;

        if (const auto* cj = nj.find("children")) {
            if (!cj->is_array() || cj->array_val.size() > kMaxBtChildrenPerNode) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid BT node children"));
            }
            for (const scene::JsonValue& item : cj->array_val) {
                uint32_t cid = 0u;
                if (!try_json_u32(&item, cid)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid child id"));
                n.children.push_back(cid);
            }
        }
        if (const auto* pj = nj.find("parallel_policy"); pj && pj->is_string()) {
            if (!parse_bt_parallel_policy(pj->string_val, n.parallel_policy)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid parallel_policy"));
            }
        }
        if (const auto* u = nj.find("repeat_count"); u && !try_json_u32(u, n.repeat_count)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid repeat_count"));
        if (const auto* b = nj.find("stop_on_failure"); b && b->is_bool()) n.stop_on_failure = b->bool_val;
        if (const auto* f = nj.find("duration_sec"); f && !try_json_f32(f, n.duration_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid duration_sec"));
        if (const auto* s = nj.find("bb_key"); s && s->is_string()) n.bb_key = s->string_val;
        if (const auto* s = nj.find("bb_source_key"); s && s->is_string()) n.bb_source_key = s->string_val;
        if (const auto* s = nj.find("compare_op"); s && s->is_string()) {
            if (!parse_bt_compare_op(s->string_val, n.compare_op)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid compare_op"));
            }
        }
        if (const auto* vj = nj.find("value"); vj && vj->is_object()) {
            const auto* tj = vj->find("type");
            if (!tj || !tj->is_string()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid value.type"));
            BlackboardValueType vt = BlackboardValueType::None;
            if (!parse_blackboard_type(tj->string_val, vt)) return std::unexpected(make_error(ErrorCode::ParseError, "Unknown value.type"));
            const auto* raw_v = vj->find("val");
            switch (vt) {
                case BlackboardValueType::None: break;
                case BlackboardValueType::Bool:
                    if (!raw_v || !raw_v->is_bool()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Bool value"));
                    n.value = BlackboardValue::make_bool(raw_v->bool_val);
                    break;
                case BlackboardValueType::Int: {
                    int32_t iv = 0;
                    if (!try_json_i32(raw_v, iv)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Int value"));
                    n.value = BlackboardValue::make_int(iv);
                    break;
                }
                case BlackboardValueType::Float: {
                    float fv = 0.0f;
                    if (!try_json_f32(raw_v, fv)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Float value"));
                    n.value = BlackboardValue::make_float(fv);
                    break;
                }
                case BlackboardValueType::Vec3: {
                    Float3 v3{};
                    if (!try_json_f3(raw_v, v3)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Vec3 value"));
                    n.value = BlackboardValue::make_vec3(Vec3(v3));
                    break;
                }
                case BlackboardValueType::Entity: {
                    uint32_t idx = 0u;
                    if (!try_json_u32(raw_v, idx)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid Entity value"));
                    n.value = BlackboardValue::make_entity(ecs::Entity{idx, 0u});
                    break;
                }
                case BlackboardValueType::String:
                    if (!raw_v || !raw_v->is_string()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid String value"));
                    n.value = BlackboardValue::make_string(raw_v->string_val);
                    break;
            }
        }
        if (const auto* s = nj.find("target_key"); s && s->is_string()) n.target_key = s->string_val;
        if (const auto* f3 = nj.find("target_pos"); f3 && !try_json_f3(f3, n.target_pos)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid target_pos"));
        if (const auto* f = nj.find("arrival_tolerance"); f && !try_json_f32(f, n.arrival_tolerance)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid arrival_tolerance"));
        if (const auto* f = nj.find("speed_scale"); f && !try_json_f32(f, n.speed_scale)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid speed_scale"));
        if (const auto* f = nj.find("sound_loudness"); f && !try_json_f32(f, n.sound_loudness)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sound_loudness"));
        if (const auto* s = nj.find("sound_tag"); s && s->is_string()) n.sound_tag = s->string_val;
        if (const auto* s = nj.find("anim_param_name"); s && s->is_string()) n.anim_param_name = s->string_val;
        if (const auto* s = nj.find("anim_param_type"); s && s->is_string()) {
            if (!animation::parse_anim_param_type(s->string_val, n.anim_param_type)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid anim_param_type"));
            }
        }
        if (const auto* f = nj.find("anim_float_val"); f && !try_json_f32(f, n.anim_float_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid anim_float_val"));
        if (const auto* iv = nj.find("anim_int_val"); iv && !try_json_i32(iv, n.anim_int_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid anim_int_val"));
        if (const auto* b = nj.find("anim_bool_val"); b && b->is_bool()) n.anim_bool_val = b->bool_val;
        if (const auto* s = nj.find("custom_type"); s && s->is_string()) n.custom_type = s->string_val;
        if (const auto* aj = nj.find("custom_args"); aj && aj->is_object()) {
            for (const auto& [ak, av] : aj->object_val) {
                if (!av.is_string()) return std::unexpected(make_error(ErrorCode::ParseError, "custom_args values must be strings"));
                n.custom_args.insert_or_assign(ak, av.string_val);
            }
        }
        asset.nodes.push_back(std::move(n));
    }

    if (auto vst = validate_behavior_tree(asset); !vst) {
        return std::unexpected(vst.error());
    }
    return asset;
}

// --- BtLeafRegistry ---

bool BtLeafRegistry::register_leaf_node(std::string_view type_name, CustomLeafFn fn) {
    if (type_name.empty() || !fn) return false;
    leaves_.insert_or_assign(std::string(type_name), std::move(fn));
    return true;
}

bool BtLeafRegistry::unregister_leaf_node(std::string_view type_name) {
    return leaves_.erase(std::string(type_name)) > 0u;
}

bool BtLeafRegistry::has_leaf_node(std::string_view type_name) const noexcept {
    return leaves_.find(type_name) != leaves_.end();
}

const CustomLeafFn* BtLeafRegistry::find(std::string_view type_name) const noexcept {
    auto it = leaves_.find(type_name);
    return (it != leaves_.end()) ? &it->second : nullptr;
}

// --- BtInstance ---

BtInstance::BtInstance(const BehaviorTreeAsset& asset) {
    (void)init(asset);
}

BtInstance::~BtInstance() {
    release_tracked_bytes();
}

BtInstance::BtInstance(const BtInstance& other)
    : asset_(other.asset_),
      asset_hash_(other.asset_hash_),
      root_index_(other.root_index_),
      id_to_index_(other.id_to_index_),
      child_indices_(other.child_indices_),
      memory_(other.memory_),
      last_status_(other.last_status_),
      tick_count_(other.tick_count_),
      last_active_leaf_(other.last_active_leaf_),
      valid_(other.valid_),
      tracked_bytes_(0u) {
    sync_tracked_bytes();
}

BtInstance& BtInstance::operator=(const BtInstance& other) {
    if (this != &other) {
        asset_ = other.asset_;
        asset_hash_ = other.asset_hash_;
        root_index_ = other.root_index_;
        id_to_index_ = other.id_to_index_;
        child_indices_ = other.child_indices_;
        memory_ = other.memory_;
        last_status_ = other.last_status_;
        tick_count_ = other.tick_count_;
        last_active_leaf_ = other.last_active_leaf_;
        valid_ = other.valid_;
        sync_tracked_bytes();
    }
    return *this;
}

BtInstance::BtInstance(BtInstance&& other) noexcept
    : asset_(std::move(other.asset_)),
      asset_hash_(other.asset_hash_),
      root_index_(other.root_index_),
      id_to_index_(std::move(other.id_to_index_)),
      child_indices_(std::move(other.child_indices_)),
      memory_(std::move(other.memory_)),
      last_status_(other.last_status_),
      tick_count_(other.tick_count_),
      last_active_leaf_(std::move(other.last_active_leaf_)),
      valid_(other.valid_),
      tracked_bytes_(other.tracked_bytes_) {
    other.valid_ = false;
    other.root_index_ = UINT32_MAX;
    other.tracked_bytes_ = 0u;
}

BtInstance& BtInstance::operator=(BtInstance&& other) noexcept {
    if (this != &other) {
        release_tracked_bytes();
        asset_ = std::move(other.asset_);
        asset_hash_ = other.asset_hash_;
        root_index_ = other.root_index_;
        id_to_index_ = std::move(other.id_to_index_);
        child_indices_ = std::move(other.child_indices_);
        memory_ = std::move(other.memory_);
        last_status_ = other.last_status_;
        tick_count_ = other.tick_count_;
        last_active_leaf_ = std::move(other.last_active_leaf_);
        valid_ = other.valid_;
        tracked_bytes_ = other.tracked_bytes_;
        other.valid_ = false;
        other.root_index_ = UINT32_MAX;
        other.tracked_bytes_ = 0u;
    }
    return *this;
}

void BtInstance::sync_tracked_bytes() noexcept {
    size_t total = memory_.capacity() * sizeof(BtNodeMemory) +
                   asset_.nodes.capacity() * sizeof(BtNode);
    for (const auto& cv : child_indices_) {
        total += cv.capacity() * sizeof(uint32_t);
    }
    if (total > tracked_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::AI, total - tracked_bytes_);
    } else if (tracked_bytes_ > total) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_ - total);
    }
    tracked_bytes_ = total;
}

void BtInstance::release_tracked_bytes() noexcept {
    if (tracked_bytes_ > 0u) {
        MemoryTracker::record_free(MemoryTag::AI, tracked_bytes_);
        tracked_bytes_ = 0u;
    }
}

Status BtInstance::init(const BehaviorTreeAsset& asset) {
    if (auto vst = validate_behavior_tree(asset); !vst) {
        return vst;
    }
    BehaviorTreeAsset next_asset = asset;
    std::unordered_map<uint32_t, uint32_t> next_map;
    next_map.reserve(next_asset.nodes.size());
    for (size_t i = 0; i < next_asset.nodes.size(); ++i) {
        next_map.emplace(next_asset.nodes[i].id, static_cast<uint32_t>(i));
    }
    std::vector<std::vector<uint32_t>> next_children(next_asset.nodes.size());
    for (size_t i = 0; i < next_asset.nodes.size(); ++i) {
        next_children[i].reserve(next_asset.nodes[i].children.size());
        for (uint32_t cid : next_asset.nodes[i].children) {
            next_children[i].push_back(next_map.at(cid));
        }
    }

    asset_ = std::move(next_asset);
    asset_hash_ = compute_behavior_tree_hash(asset_);
    root_index_ = next_map.at(asset_.root_id);
    id_to_index_ = std::move(next_map);
    child_indices_ = std::move(next_children);
    memory_.assign(asset_.nodes.size(), BtNodeMemory{});
    last_status_ = BtStatus::Failure;
    tick_count_ = 0u;
    last_active_leaf_.clear();
    valid_ = true;
    sync_tracked_bytes();
    return {};
}

void BtInstance::reset_runtime_state() noexcept {
    for (BtNodeMemory& m : memory_) {
        m = BtNodeMemory{};
    }
    last_status_ = BtStatus::Failure;
    last_active_leaf_.clear();
}

void BtInstance::clear() noexcept {
    asset_ = BehaviorTreeAsset{};
    asset_hash_ = 0u;
    root_index_ = UINT32_MAX;
    id_to_index_.clear();
    child_indices_.clear();
    memory_.clear();
    last_status_ = BtStatus::Failure;
    tick_count_ = 0u;
    last_active_leaf_.clear();
    valid_ = false;
    release_tracked_bytes();
}

void BtInstance::advance_cooldowns(float dt) noexcept {
    if (dt <= 0.0f) return;
    constexpr float kCooldownEps = 1e-6f;
    for (size_t i = 0; i < asset_.nodes.size(); ++i) {
        if (asset_.nodes[i].kind == BtNodeKind::Cooldown && memory_[i].cooldown_remaining > 0.0f) {
            memory_[i].cooldown_remaining -= dt;
            if (memory_[i].cooldown_remaining <= kCooldownEps) {
                memory_[i].cooldown_remaining = 0.0f;
            }
        }
    }
}

void BtInstance::reset_subtree(uint32_t node_index) noexcept {
    if (node_index >= memory_.size()) return;
    BtNodeMemory& m = memory_[node_index];
    const float preserved_cd = (asset_.nodes[node_index].kind == BtNodeKind::Cooldown)
        ? m.cooldown_remaining
        : 0.0f;
    m = BtNodeMemory{};
    m.cooldown_remaining = preserved_cd;
    for (uint32_t cidx : child_indices_[node_index]) {
        reset_subtree(cidx);
    }
}

bool BtInstance::evaluate_condition(const BtNode& node, const Blackboard& bb) const noexcept {
    const BlackboardValue* cur = bb.find(node.bb_key);
    if (node.compare_op == BtCompareOp::IsSet) {
        return cur != nullptr && !cur->is_none();
    }
    if (node.compare_op == BtCompareOp::NotSet) {
        return cur == nullptr || cur->is_none();
    }
    if (!cur || cur->is_none()) {
        return false;
    }

    // Numeric comparison (supports Int/Float cross-comparison cleanly)
    const bool lhs_num = cur->is_int() || cur->is_float();
    const bool rhs_num = node.value.is_int() || node.value.is_float();
    if (lhs_num && rhs_num) {
        if (cur->is_int() && node.value.is_int()) {
            const int32_t a = std::get<int32_t>(cur->data);
            const int32_t b = std::get<int32_t>(node.value.data);
            switch (node.compare_op) {
                case BtCompareOp::Equal:        return a == b;
                case BtCompareOp::NotEqual:     return a != b;
                case BtCompareOp::Less:         return a < b;
                case BtCompareOp::LessEqual:    return a <= b;
                case BtCompareOp::Greater:      return a > b;
                case BtCompareOp::GreaterEqual: return a >= b;
                default:                        return false;
            }
        }
        const double a = cur->is_int()
            ? static_cast<double>(std::get<int32_t>(cur->data))
            : static_cast<double>(std::get<float>(cur->data));
        const double b = node.value.is_int()
            ? static_cast<double>(std::get<int32_t>(node.value.data))
            : static_cast<double>(std::get<float>(node.value.data));
        switch (node.compare_op) {
            case BtCompareOp::Equal:        return std::abs(a - b) <= 1e-5;
            case BtCompareOp::NotEqual:     return std::abs(a - b) > 1e-5;
            case BtCompareOp::Less:         return a < b;
            case BtCompareOp::LessEqual:    return a <= b;
            case BtCompareOp::Greater:      return a > b;
            case BtCompareOp::GreaterEqual: return a >= b;
            default:                        return false;
        }
    }

    if (cur->type() != node.value.type()) {
        return node.compare_op == BtCompareOp::NotEqual;
    }
    const bool eq = (*cur == node.value);
    if (node.compare_op == BtCompareOp::Equal) return eq;
    if (node.compare_op == BtCompareOp::NotEqual) return !eq;
    return false;
}

BtStatus BtInstance::tick_move_to(const BtNode& node, float dt, BtTickContext& ctx, BtNodeMemory& mem) {
    Vec3 dst(node.target_pos);
    if (!node.target_key.empty()) {
        if (!ctx.blackboard) return BtStatus::Failure;
        auto v = ctx.blackboard->get_vec3(node.target_key);
        if (!v) return BtStatus::Failure;
        dst = *v;
    }

    Vec3 cur_pos = Vec3::zero();
    bool has_pos = false;
    if (ctx.crowd && ctx.crowd_handle != nav::kInvalidCrowdAgent) {
        if (const nav::CrowdAgent* ca = ctx.crowd->get_agent(ctx.crowd_handle)) {
            cur_pos = ca->position;
            has_pos = true;
        }
    }
    if (!has_pos && ctx.world && ctx.agent.is_valid()) {
        if (const auto* tf = ctx.world->get<ecs::TransformComponent>(ctx.agent)) {
            cur_pos = Vec3(tf->position);
            has_pos = true;
        }
    }
    if (!has_pos) {
        return BtStatus::Failure;
    }

    const float dx = dst.x - cur_pos.x;
    const float dz = dst.z - cur_pos.z;
    const float dist_xz = std::sqrt(dx * dx + dz * dz);
    if (dist_xz <= node.arrival_tolerance) {
        if (ctx.crowd && ctx.crowd_handle != nav::kInvalidCrowdAgent) {
            ctx.crowd->clear_agent_target(ctx.crowd_handle);
        }
        if (ctx.world && ctx.agent.is_valid()) {
            if (auto* na = ctx.world->get<ecs::NavAgentComponent>(ctx.agent)) {
                na->has_target = false;
            }
        }
        mem.started = false;
        return BtStatus::Success;
    }

    // Update ECS NavAgentComponent target for telemetry & persistence
    float move_speed = 3.5f * node.speed_scale;
    if (ctx.world && ctx.agent.is_valid()) {
        if (auto* na = ctx.world->get<ecs::NavAgentComponent>(ctx.agent)) {
            na->target = dst.to_float3();
            na->has_target = true;
            move_speed = na->max_speed * node.speed_scale;
        }
    }

    // Drive Rank 14 CrowdManager target if bound
    Vec3 steer_vel = Vec3::zero();
    bool has_steer = false;
    if (ctx.crowd && ctx.crowd_handle != nav::kInvalidCrowdAgent) {
        if (nav::CrowdAgent* ca = ctx.crowd->get_agent_mut(ctx.crowd_handle)) {
            const Vec3 prev_t = ca->target;
            const bool need_set = !ca->has_target || length(prev_t - dst) > 0.05f ||
                                  ca->state == nav::CrowdAgentState::Idle ||
                                  ca->state == nav::CrowdAgentState::Arrived;
            if (need_set) {
                if (!ctx.crowd->set_agent_target(ctx.crowd_handle, dst)) {
                    return BtStatus::Failure;
                }
            }
            steer_vel = ca->desired_velocity;
            if (length(steer_vel) < 1e-4f) {
                steer_vel = ca->velocity;
            }
            if (length(steer_vel) > 1e-4f) {
                steer_vel = steer_vel * node.speed_scale;
                has_steer = true;
            }
        }
    }

    // Drive Rank 7 CharacterController directly if attached to this AI agent
    if (ctx.controller && ctx.physics && dt > 0.0f) {
        Vec3 move_v = has_steer ? steer_vel : Vec3(dx / dist_xz * move_speed, 0.0f, dz / dist_xz * move_speed);
        move_v.y = -6.0f;
        const auto mres = ctx.controller->move(*ctx.physics, move_v, dt);
        if (ctx.crowd && ctx.crowd_handle != nav::kInvalidCrowdAgent) {
            const float foot_y = mres.final_pos.y - ctx.controller->capsule_bottom_offset();
            ctx.crowd->set_agent_position(ctx.crowd_handle, Vec3(mres.final_pos.x, foot_y, mres.final_pos.z));
            ctx.crowd->set_agent_velocity(ctx.crowd_handle, Vec3(mres.actual_vel.x, 0.0f, mres.actual_vel.z));
        }
        if (ctx.world && ctx.agent.is_valid()) {
            if (auto* tf = ctx.world->get<ecs::TransformComponent>(ctx.agent)) {
                tf->position = mres.final_pos.to_float3();
                tf->dirty = true;
                if (auto* ccc = ctx.world->get<ecs::CharacterControllerComponent>(ctx.agent)) {
                    ctx.controller->sync_to_ecs(*tf, *ccc);
                }
            }
        }
    }

    mem.started = true;
    return BtStatus::Running;
}

BtStatus BtInstance::tick(float dt, BtTickContext& ctx) {
    if (!valid_ || root_index_ >= asset_.nodes.size()) {
        return BtStatus::Failure;
    }
    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    ++tick_count_;
    advance_cooldowns(safe_dt);
    last_status_ = tick_node(root_index_, safe_dt, ctx);
    return last_status_;
}

BtStatus BtInstance::tick_node(uint32_t node_index, float dt, BtTickContext& ctx) {
    const BtNode& node = asset_.nodes[node_index];
    BtNodeMemory& mem = memory_[node_index];
    const auto& children = child_indices_[node_index];

    BtStatus st = BtStatus::Failure;

    switch (node.kind) {
        case BtNodeKind::Sequence: {
            const uint32_t start = (mem.active_child < children.size()) ? mem.active_child : 0u;
            st = BtStatus::Success;
            for (uint32_t ci = start; ci < static_cast<uint32_t>(children.size()); ++ci) {
                const BtStatus cst = tick_node(children[ci], dt, ctx);
                if (cst == BtStatus::Running) {
                    mem.active_child = ci;
                    st = BtStatus::Running;
                    break;
                }
                if (cst == BtStatus::Failure) {
                    mem.active_child = 0u;
                    st = BtStatus::Failure;
                    break;
                }
            }
            if (st == BtStatus::Success) {
                mem.active_child = 0u;
            }
            break;
        }
        case BtNodeKind::Selector: {
            // Reactive priority evaluation from child 0 so higher-priority branches preempt Running lower-priority branches!
            const bool had_running = (mem.last_status == BtStatus::Running) && (mem.active_child < children.size());
            const uint32_t prev_active = mem.active_child;
            st = BtStatus::Failure;
            uint32_t chosen = 0u;
            for (uint32_t ci = 0u; ci < static_cast<uint32_t>(children.size()); ++ci) {
                const BtStatus cst = tick_node(children[ci], dt, ctx);
                if (cst != BtStatus::Failure) {
                    st = cst;
                    chosen = ci;
                    break;
                }
            }
            if (had_running && (st == BtStatus::Failure || chosen != prev_active)) {
                reset_subtree(children[prev_active]);
            }
            mem.active_child = (st == BtStatus::Running) ? chosen : 0u;
            break;
        }
        case BtNodeKind::Parallel: {
            uint32_t succ = 0u;
            uint32_t fail = 0u;
            const bool resuming = mem.started;
            for (uint32_t cidx : children) {
                BtStatus cst = BtStatus::Running;
                if (resuming && memory_[cidx].last_status != BtStatus::Running) {
                    cst = memory_[cidx].last_status;
                } else {
                    cst = tick_node(cidx, dt, ctx);
                }
                if (cst == BtStatus::Success) ++succ;
                else if (cst == BtStatus::Failure) ++fail;
            }
            if (node.parallel_policy == BtParallelPolicy::RequireAll) {
                if (fail > 0u) st = BtStatus::Failure;
                else if (succ == children.size()) st = BtStatus::Success;
                else st = BtStatus::Running;
            } else {
                if (succ > 0u) st = BtStatus::Success;
                else if (fail == children.size()) st = BtStatus::Failure;
                else st = BtStatus::Running;
            }
            if (st != BtStatus::Running) {
                mem.started = false;
                for (uint32_t cidx : children) reset_subtree(cidx);
            } else {
                mem.started = true;
            }
            break;
        }
        case BtNodeKind::Inverter: {
            const BtStatus cst = tick_node(children[0], dt, ctx);
            if (cst == BtStatus::Success) st = BtStatus::Failure;
            else if (cst == BtStatus::Failure) st = BtStatus::Success;
            else st = BtStatus::Running;
            break;
        }
        case BtNodeKind::Repeater: {
            const BtStatus cst = tick_node(children[0], dt, ctx);
            if (cst == BtStatus::Running) {
                st = BtStatus::Running;
            } else if (cst == BtStatus::Failure && node.stop_on_failure) {
                mem.repeat_done = 0u;
                st = BtStatus::Failure;
            } else {
                ++mem.repeat_done;
                if (node.repeat_count > 0u && mem.repeat_done >= node.repeat_count) {
                    mem.repeat_done = 0u;
                    st = BtStatus::Success;
                } else {
                    st = BtStatus::Running;
                }
            }
            break;
        }
        case BtNodeKind::Cooldown: {
            if (!mem.started && mem.cooldown_remaining > 1e-6f) {
                st = BtStatus::Failure;
            } else {
                const BtStatus cst = tick_node(children[0], dt, ctx);
                if (cst == BtStatus::Running) {
                    mem.started = true;
                    st = BtStatus::Running;
                } else {
                    mem.started = false;
                    if (cst == BtStatus::Success) {
                        mem.cooldown_remaining = node.duration_sec;
                    }
                    st = cst;
                }
            }
            break;
        }
        case BtNodeKind::Condition: {
            if (!ctx.blackboard || !evaluate_condition(node, *ctx.blackboard)) {
                if (mem.last_status == BtStatus::Running) {
                    reset_subtree(children[0]);
                }
                st = BtStatus::Failure;
            } else {
                st = tick_node(children[0], dt, ctx);
            }
            break;
        }
        case BtNodeKind::Wait: {
            last_active_leaf_ = node.name;
            mem.elapsed_sec += dt;
            if (mem.elapsed_sec + 1e-6f >= node.duration_sec) {
                mem.elapsed_sec = 0.0f;
                st = BtStatus::Success;
            } else {
                st = BtStatus::Running;
            }
            break;
        }
        case BtNodeKind::SetBlackboard: {
            last_active_leaf_ = node.name;
            if (!ctx.blackboard) {
                st = BtStatus::Failure;
            } else if (!node.bb_source_key.empty()) {
                const BlackboardValue* src = ctx.blackboard->find(node.bb_source_key);
                st = (src && ctx.blackboard->set(node.bb_key, *src)) ? BtStatus::Success : BtStatus::Failure;
            } else {
                st = ctx.blackboard->set(node.bb_key, node.value) ? BtStatus::Success : BtStatus::Failure;
            }
            break;
        }
        case BtNodeKind::ClearBlackboard: {
            last_active_leaf_ = node.name;
            if (!ctx.blackboard) {
                st = BtStatus::Failure;
            } else {
                (void)ctx.blackboard->erase(node.bb_key);
                st = BtStatus::Success;
            }
            break;
        }
        case BtNodeKind::MoveTo: {
            last_active_leaf_ = node.name;
            st = tick_move_to(node, dt, ctx, mem);
            break;
        }
        case BtNodeKind::EmitSound: {
            last_active_leaf_ = node.name;
            Vec3 pos = Vec3::zero();
            if (ctx.world && ctx.agent.is_valid()) {
                if (const auto* tf = ctx.world->get<ecs::TransformComponent>(ctx.agent)) {
                    pos = Vec3(tf->position);
                }
            }
            if (ctx.perception) {
                (void)ctx.perception->report_sound_stimulus(
                    pos, node.sound_loudness, ctx.agent, node.sound_tag, ctx.team_id);
            }
            if (ctx.on_emit_sound) {
                ctx.on_emit_sound(ctx.agent, pos, node.sound_loudness, node.sound_tag);
            }
            st = BtStatus::Success;
            break;
        }
        case BtNodeKind::SetAnimParam: {
            last_active_leaf_ = node.name;
            if (ctx.on_set_anim_param) {
                ctx.on_set_anim_param(
                    ctx.agent,
                    node.anim_param_name,
                    node.anim_param_type,
                    node.anim_float_val,
                    node.anim_int_val,
                    node.anim_bool_val);
            }
            st = BtStatus::Success;
            break;
        }
        case BtNodeKind::CustomLeaf: {
            last_active_leaf_ = node.name;
            if (!ctx.leaf_registry) {
                st = BtStatus::Failure;
            } else if (const CustomLeafFn* fn = ctx.leaf_registry->find(node.custom_type)) {
                st = (*fn)(node, dt, ctx, mem);
            } else {
                st = BtStatus::Failure;
            }
            break;
        }
    }

    mem.last_status = st;
    return st;
}

void BtInstance::capture_memory(std::vector<scene::SaveBtNodeMemory>& out) const {
    out.clear();
    out.reserve(asset_.nodes.size());
    for (size_t i = 0; i < asset_.nodes.size(); ++i) {
        const BtNodeMemory& m = memory_[i];
        out.push_back(scene::SaveBtNodeMemory{
            asset_.nodes[i].id,
            m.active_child,
            m.repeat_done,
            m.elapsed_sec,
            m.cooldown_remaining,
            static_cast<uint8_t>(m.last_status),
            m.started
        });
    }
}

void BtInstance::restore_memory(const std::vector<scene::SaveBtNodeMemory>& saved) {
    reset_runtime_state();
    for (const scene::SaveBtNodeMemory& sm : saved) {
        auto it = id_to_index_.find(sm.node_id);
        if (it == id_to_index_.end()) continue;
        BtNodeMemory& m = memory_[it->second];
        m.active_child = sm.active_child;
        m.repeat_done = sm.repeat_done;
        m.elapsed_sec = std::max(0.0f, sm.elapsed_sec);
        m.cooldown_remaining = std::max(0.0f, sm.cooldown_remaining);
        m.last_status = (sm.last_status <= 2u) ? static_cast<BtStatus>(sm.last_status) : BtStatus::Failure;
        m.started = sm.started;
    }
    if (root_index_ < memory_.size()) {
        last_status_ = memory_[root_index_].last_status;
    }
}

uint64_t BtInstance::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, asset_hash_);
    h = hash_u64(h, static_cast<uint64_t>(last_status_));
    for (size_t i = 0; i < memory_.size(); ++i) {
        const BtNodeMemory& m = memory_[i];
        h = hash_u64(h, asset_.nodes[i].id);
        h = hash_u64(h, m.active_child);
        h = hash_u64(h, m.repeat_done);
        h = hash_f32(h, m.elapsed_sec);
        h = hash_f32(h, m.cooldown_remaining);
        h = hash_u64(h, static_cast<uint64_t>(m.last_status));
        h = hash_u64(h, m.started ? 1u : 0u);
    }
    return (h == 0u) ? 1u : h;
}

} // namespace stratum::ai
