#include "stratum/animation/anim_graph.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_set>

namespace stratum::animation {

namespace {

bool is_finite_f(float v) noexcept {
    return std::isfinite(v);
}

bool is_finite_f2(Float2 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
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

uint64_t hash_i32(uint64_t seed, int32_t v) noexcept {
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

// --- Lexer for .stanim text DSL ---

struct StanimLexer {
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
                while (pos < src.size() && src[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
    }

    bool eof() noexcept {
        skip_ws_and_comments();
        return pos >= src.size();
    }

    char peek() noexcept {
        skip_ws_and_comments();
        return (pos < src.size()) ? src[pos] : '\0';
    }

    bool consume(char expected) noexcept {
        skip_ws_and_comments();
        if (pos < src.size() && src[pos] == expected) {
            ++pos;
            return true;
        }
        return false;
    }

    bool consume_arrow() noexcept {
        skip_ws_and_comments();
        if (pos + 1u < src.size() && src[pos] == '-' && src[pos + 1u] == '>') {
            pos += 2u;
            return true;
        }
        return false;
    }

    Result<std::string> read_ident() {
        skip_ws_and_comments();
        const size_t start = pos;
        while (pos < src.size()) {
            const unsigned char c = static_cast<unsigned char>(src[pos]);
            if (std::isalnum(c) || c == '_' || c == '-') {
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
        if (pos + 1u < src.size()) {
            const std::string_view two = src.substr(pos, 2u);
            if (two == "==" || two == "!=" || two == "<=" || two == ">=") {
                pos += 2u;
                return std::string(two);
            }
        }
        if (pos < src.size() && (src[pos] == '<' || src[pos] == '>')) {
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
        while (pos < src.size() && src[pos] != '"') {
            const char c = src[pos++];
            if (c == '\n') {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: unterminated string literal", line)));
            }
            if (c == '\\') {
                if (pos >= src.size()) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: trailing backslash in string", line)));
                }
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
                out.push_back(c);
            }
        }
        if (pos >= src.size() || src[pos] != '"') {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: unterminated string literal", line)));
        }
        ++pos;
        return out;
    }

    Result<uint32_t> read_u32() {
        skip_ws_and_comments();
        const size_t start = pos;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) {
            ++pos;
        }
        if (pos == start) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected unsigned integer", line)));
        }
        uint32_t val = 0u;
        const auto [ptr, ec] = std::from_chars(src.data() + start, src.data() + pos, val);
        if (ec != std::errc{} || ptr != src.data() + pos) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: invalid uint32 literal", line)));
        }
        return val;
    }

    Result<int32_t> read_i32() {
        skip_ws_and_comments();
        const size_t start = pos;
        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) {
            ++pos;
        }
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) {
            ++pos;
        }
        if (pos == start || (pos == start + 1u && (src[start] == '+' || src[start] == '-'))) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected signed integer", line)));
        }
        int32_t val = 0;
        const auto [ptr, ec] = std::from_chars(src.data() + start, src.data() + pos, val);
        if (ec != std::errc{} || ptr != src.data() + pos) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: invalid int32 literal", line)));
        }
        return val;
    }

    Result<std::string> read_raw_number_token() {
        skip_ws_and_comments();
        const size_t start = pos;
        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) {
            ++pos;
        }
        while (pos < src.size()) {
            const char c = src[pos];
            if (std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == 'e' || c == 'E' ||
                ((c == '+' || c == '-') && pos > start && (src[pos - 1u] == 'e' || src[pos - 1u] == 'E'))) {
                ++pos;
            } else {
                break;
            }
        }
        if (pos == start || (pos == start + 1u && (src[start] == '+' || src[start] == '-'))) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected numeric literal", line)));
        }
        return std::string(src.substr(start, pos - start));
    }

    Result<float> read_float() {
        skip_ws_and_comments();
        const size_t start = pos;
        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) {
            ++pos;
        }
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
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: expected floating-point number", line)));
        }
        std::string tmp(src.substr(start, pos - start));
        char* end_ptr = nullptr;
        const double dv = std::strtod(tmp.c_str(), &end_ptr);
        if (end_ptr != tmp.c_str() + tmp.size() || !std::isfinite(dv) ||
            dv < -static_cast<double>(std::numeric_limits<float>::max()) ||
            dv >  static_cast<double>(std::numeric_limits<float>::max())) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: invalid or non-finite float '{}'", line, tmp)));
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

    Result<Float2> read_float2() {
        if (!consume('[')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        }
        auto x = read_float(); if (!x) return std::unexpected(x.error());
        (void)consume(',');
        auto y = read_float(); if (!y) return std::unexpected(y.error());
        if (!consume(']')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", line)));
        }
        return Float2{*x, *y};
    }

    Result<Float3> read_float3() {
        if (!consume('[')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        }
        auto x = read_float(); if (!x) return std::unexpected(x.error());
        (void)consume(',');
        auto y = read_float(); if (!y) return std::unexpected(y.error());
        (void)consume(',');
        auto z = read_float(); if (!z) return std::unexpected(z.error());
        if (!consume(']')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", line)));
        }
        return Float3{*x, *y, *z};
    }

    Result<std::vector<std::string>> read_string_array() {
        if (!consume('[')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        }
        std::vector<std::string> out;
        while (!eof()) {
            if (consume(']')) {
                return out;
            }
            auto s = read_string();
            if (!s) return std::unexpected(s.error());
            out.push_back(std::move(*s));
            (void)consume(',');
        }
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unterminated string array", line)));
    }

    Result<std::vector<float>> read_float_array() {
        if (!consume('[')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        }
        std::vector<float> out;
        while (!eof()) {
            if (consume(']')) {
                return out;
            }
            auto f = read_float();
            if (!f) return std::unexpected(f.error());
            out.push_back(*f);
            (void)consume(',');
        }
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: unterminated float array", line)));
    }
};

bool find_pin(const std::vector<AnimGraphPinDesc>& pins,
              std::string_view name,
              bool want_output) noexcept {
    for (const AnimGraphPinDesc& p : pins) {
        if (p.is_output == want_output && p.name == name) {
            return true;
        }
    }
    return false;
}

// --- JSON helpers ---

bool try_json_f32(const scene::JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (v->number_val < -static_cast<double>(std::numeric_limits<float>::max()) ||
        v->number_val >  static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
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

bool try_json_f2(const scene::JsonValue* v, Float2& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 2u) return false;
    return try_json_f32(&v->array_val[0], out.x) && try_json_f32(&v->array_val[1], out.y);
}

bool try_json_f3(const scene::JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    return try_json_f32(&v->array_val[0], out.x) &&
           try_json_f32(&v->array_val[1], out.y) &&
           try_json_f32(&v->array_val[2], out.z);
}

bool try_json_quat(const scene::JsonValue* v, Quat& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 4u) return false;
    return try_json_f32(&v->array_val[0], out.x) &&
           try_json_f32(&v->array_val[1], out.y) &&
           try_json_f32(&v->array_val[2], out.z) &&
           try_json_f32(&v->array_val[3], out.w);
}

scene::JsonValue to_json_f2(Float2 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    return a;
}

scene::JsonValue to_json_f3(Float3 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    a.push_back(static_cast<double>(v.z));
    return a;
}

scene::JsonValue to_json_quat(Quat q) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(q.x));
    a.push_back(static_cast<double>(q.y));
    a.push_back(static_cast<double>(q.z));
    a.push_back(static_cast<double>(q.w));
    return a;
}

struct AnalyzedAnimGraph {
    std::unordered_map<std::string, uint32_t> param_index;
    std::unordered_map<uint32_t, const AnimGraphNode*> node_by_id;
    std::unordered_map<uint32_t, std::unordered_map<std::string, const AnimGraphLink*>> incoming;
    std::vector<uint32_t> topo_order;
    uint32_t output_node_id = 0u;
};

Result<AnalyzedAnimGraph> analyze_and_validate_anim(const AnimGraph& graph) {
    if (graph.version == 0u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph version must be >= 1"));
    }
    if (graph.version > kCurrentAnimGraphVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported AnimGraph version {} (max {})",
                        graph.version, kCurrentAnimGraphVersion)));
    }
    if (graph.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph name must not be empty"));
    }
    if (graph.params.size() > kMaxAnimGraphParams) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds maximum parameter count"));
    }
    if (graph.nodes.empty() || graph.nodes.size() > kMaxAnimGraphNodes) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph node count out of bounds"));
    }
    if (graph.links.size() > kMaxAnimGraphLinks) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds maximum link count"));
    }
    if (graph.transitions.size() > kMaxAnimGraphTransitions) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds maximum transition count"));
    }

    AnalyzedAnimGraph out{};
    out.param_index.reserve(graph.params.size());
    for (size_t i = 0; i < graph.params.size(); ++i) {
        const AnimGraphParam& p = graph.params[i];
        if (p.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraphParam has empty name"));
        }
        if (!is_finite_f(p.float_val)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraphParam '{}' has non-finite default value", p.name)));
        }
        if (!out.param_index.emplace(p.name, static_cast<uint32_t>(i)).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Duplicate AnimGraphParam '{}'", p.name)));
        }
    }

    out.node_by_id.reserve(graph.nodes.size());
    uint32_t output_count = 0u;
    uint32_t entry_state_count = 0u;
    std::unordered_set<std::string> state_names;

    for (const AnimGraphNode& n : graph.nodes) {
        if (n.id == 0u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraphNode id must be non-zero"));
        }
        if (n.name.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraphNode {} has empty name", n.id)));
        }
        if (!out.node_by_id.emplace(n.id, &n).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Duplicate AnimGraphNode id {}", n.id)));
        }
        if (!is_finite_f2(n.pos) || !is_finite_f(n.speed) ||
            !is_finite_f(n.event_weight_threshold) ||
            !is_finite_f(n.weight) || n.weight < 0.0f || n.weight > 1.0f ||
            !is_finite_f3(n.target_pos) || !is_finite_f3(n.pole_target) ||
            !is_finite_f(n.max_extension_ratio) || n.max_extension_ratio <= 0.0f || n.max_extension_ratio > 1.0f ||
            !is_finite_f(n.default_max_cone_angle_deg) ||
            !is_finite_f(n.tolerance) || n.tolerance <= 0.0f) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraphNode '{}' has invalid or non-finite numeric parameter", n.name)));
        }
        if (n.kind == AnimGraphNodeKind::OutputPose) {
            ++output_count;
            out.output_node_id = n.id;
        }
        if (n.kind == AnimGraphNodeKind::State) {
            if (!state_names.insert(n.name).second) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Duplicate State node name '{}'", n.name)));
            }
            if (n.entry_state) {
                ++entry_state_count;
            }
        }
        if (!n.weight_param.empty()) {
            auto pit = out.param_index.find(n.weight_param);
            if (pit == out.param_index.end() ||
                graph.params[pit->second].type != AnimGraphParamType::Float) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Node '{}' weight_param '{}' must reference a Float parameter",
                                n.name, n.weight_param)));
            }
        }
        if (n.kind == AnimGraphNodeKind::BlendSpace1D) {
            if (n.samples_1d.empty() || n.samples_1d.size() > kMaxAnimGraphSamples) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BlendSpace1D '{}' must have 1..{} samples", n.name, kMaxAnimGraphSamples)));
            }
            auto pit = out.param_index.find(n.param_x);
            if (pit == out.param_index.end() || graph.params[pit->second].type != AnimGraphParamType::Float) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BlendSpace1D '{}' param_x '{}' must be a Float parameter", n.name, n.param_x)));
            }
            for (const AnimGraphSample1D& s : n.samples_1d) {
                if (!is_finite_f(s.position) || !is_finite_f(s.speed)) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("BlendSpace1D '{}' has non-finite sample", n.name)));
                }
            }
        }
        if (n.kind == AnimGraphNodeKind::BlendSpace2D) {
            if (n.samples_2d.empty() || n.samples_2d.size() > kMaxAnimGraphSamples) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BlendSpace2D '{}' must have 1..{} samples", n.name, kMaxAnimGraphSamples)));
            }
            auto px = out.param_index.find(n.param_x);
            auto py = out.param_index.find(n.param_y);
            if (px == out.param_index.end() || graph.params[px->second].type != AnimGraphParamType::Float ||
                py == out.param_index.end() || graph.params[py->second].type != AnimGraphParamType::Float) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("BlendSpace2D '{}' param_x/param_y must reference Float parameters", n.name)));
            }
            for (const AnimGraphSample2D& s : n.samples_2d) {
                if (!is_finite_f2(s.position) || !is_finite_f(s.speed)) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("BlendSpace2D '{}' has non-finite sample", n.name)));
                }
            }
        }
        if (n.kind == AnimGraphNodeKind::TwoBoneIK) {
            if (n.root_bone.empty() || n.mid_bone.empty() || n.end_bone.empty()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("TwoBoneIK '{}' requires root_bone, mid_bone, and end_bone", n.name)));
            }
        }
        if (n.kind == AnimGraphNodeKind::FabrikIK) {
            if (n.chain_bones.size() < 2u || n.max_iterations == 0u || n.max_iterations > 256u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("FabrikIK '{}' requires >= 2 chain_bones and max_iterations in 1..256", n.name)));
            }
            for (const std::string& b : n.chain_bones) {
                if (b.empty()) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("FabrikIK '{}' contains empty bone name", n.name)));
                }
            }
            for (float ca : n.max_cone_angles_deg) {
                if (!is_finite_f(ca) || ca < 0.0f) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("FabrikIK '{}' contains invalid cone angle", n.name)));
                }
            }
        }
        if (n.kind == AnimGraphNodeKind::EventEmit) {
            if (n.events.size() > kMaxAnimGraphEventsPerNode) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("EventEmit '{}' exceeds max event count", n.name)));
            }
            for (const AnimGraphEventDef& ev : n.events) {
                if (ev.name.empty() || !is_finite_f(ev.time) || ev.time < 0.0f || !is_finite_f(ev.param)) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("EventEmit '{}' has invalid event definition", n.name)));
                }
                if (ev.normalized && ev.time > 1.0f) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("EventEmit '{}' normalized time must be in [0, 1]", n.name)));
                }
            }
        }
        if (n.kind == AnimGraphNodeKind::MotionMatch) {
            if (n.motion_clips.empty() || n.motion_clips.size() > kMaxAnimGraphSamples) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("MotionMatch '{}' must specify 1..{} motion clips", n.name, kMaxAnimGraphSamples)));
            }
            if (!is_finite_f(n.sample_rate_hz) || n.sample_rate_hz < 1.0f || n.sample_rate_hz > 240.0f ||
                !is_finite_f(n.search_interval_sec) || n.search_interval_sec < 0.0f ||
                !is_finite_f(n.continue_cost_bias) ||
                !is_finite_f(n.foot_unlock_blend_sec) || n.foot_unlock_blend_sec <= 0.0f ||
                !is_finite_f(n.motion_weights.trajectory_pos_w) || n.motion_weights.trajectory_pos_w < 0.0f ||
                !is_finite_f(n.motion_weights.trajectory_dir_w) || n.motion_weights.trajectory_dir_w < 0.0f ||
                !is_finite_f(n.motion_weights.pose_pos_w) || n.motion_weights.pose_pos_w < 0.0f ||
                !is_finite_f(n.motion_weights.pose_vel_w) || n.motion_weights.pose_vel_w < 0.0f ||
                !is_finite_f(n.motion_weights.hip_vel_w) || n.motion_weights.hip_vel_w < 0.0f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("MotionMatch '{}' has invalid numeric parameters", n.name)));
            }
            for (const AnimGraphMotionClipDef& mc : n.motion_clips) {
                if (mc.clip_name.empty() && mc.clip_index == UINT32_MAX) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("MotionMatch '{}' clip entry must specify clip_name or clip_index", n.name)));
                }
                if (!is_finite_f3(mc.synthetic_root_velocity) || !is_finite_f(mc.synthetic_yaw_rate_rad)) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("MotionMatch '{}' clip entry has non-finite velocity", n.name)));
                }
            }
        }
        if (n.kind == AnimGraphNodeKind::Inertialize) {
            if (!is_finite_f(n.half_life_sec) || n.half_life_sec <= 0.0f || n.half_life_sec > 5.0f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Inertialize '{}' half_life_sec must be in (0, 5]", n.name)));
            }
        }
        if (n.kind == AnimGraphNodeKind::FootPlacementIK) {
            const bool has_left = !n.left_hip_bone.empty() && !n.left_knee_bone.empty() && !n.left_foot_bone.empty();
            const bool has_right = !n.right_hip_bone.empty() && !n.right_knee_bone.empty() && !n.right_foot_bone.empty();
            if (n.pelvis_bone.empty() && !has_left && !has_right) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("FootPlacementIK '{}' requires pelvis_bone or a complete hip/knee/foot leg chain", n.name)));
            }
            if (!is_finite_f(n.foot_height_offset) ||
                !is_finite_f(n.max_step_up) || n.max_step_up < 0.0f ||
                !is_finite_f(n.max_step_down) || n.max_step_down < 0.0f ||
                !is_finite_f(n.half_life_sec) || n.half_life_sec <= 0.0f ||
                !is_finite_f(n.max_ankle_pitch_deg) || n.max_ankle_pitch_deg < 0.0f || n.max_ankle_pitch_deg > 80.0f ||
                !is_finite_f(n.max_ankle_roll_deg) || n.max_ankle_roll_deg < 0.0f || n.max_ankle_roll_deg > 80.0f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("FootPlacementIK '{}' has invalid numeric parameters", n.name)));
            }
        }
        if (n.kind == AnimGraphNodeKind::AimIK) {
            if (n.chain_bones.empty()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("AimIK '{}' requires >= 1 chain_bones", n.name)));
            }
            for (const std::string& b : n.chain_bones) {
                if (b.empty()) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("AimIK '{}' contains empty bone name", n.name)));
                }
            }
            for (float bw : n.bone_weights) {
                if (!is_finite_f(bw) || bw < 0.0f) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("AimIK '{}' contains invalid bone weight", n.name)));
                }
            }
            if (!is_finite_f3(n.aim_axis) || !is_finite_f3(n.up_axis) ||
                !is_finite_f(n.max_yaw_deg) || n.max_yaw_deg < 0.0f || n.max_yaw_deg > 180.0f ||
                !is_finite_f(n.max_pitch_deg) || n.max_pitch_deg < 0.0f || n.max_pitch_deg > 89.0f ||
                !is_finite_f(n.deadzone_deg) || n.deadzone_deg < 0.0f || n.deadzone_deg > 45.0f ||
                !is_finite_f(n.half_life_sec) || n.half_life_sec <= 0.0f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("AimIK '{}' has invalid numeric parameters", n.name)));
            }
        }
        if (n.kind == AnimGraphNodeKind::HandIK) {
            if (n.root_bone.empty() || n.mid_bone.empty() || n.end_bone.empty()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("HandIK '{}' requires root_bone (shoulder), mid_bone (elbow), and end_bone (wrist)", n.name)));
            }
            if (!is_finite_f(n.target_rot.x) || !is_finite_f(n.target_rot.y) ||
                !is_finite_f(n.target_rot.z) || !is_finite_f(n.target_rot.w) ||
                !is_finite_f(n.engage_blend_sec) || n.engage_blend_sec <= 0.0f ||
                !is_finite_f(n.release_blend_sec) || n.release_blend_sec <= 0.0f) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("HandIK '{}' has invalid numeric parameters", n.name)));
            }
        }
    }

    if (output_count != 1u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("AnimGraph must contain exactly 1 OutputPose node (found {})", output_count)));
    }
    if (entry_state_count > 1u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "AnimGraph cannot mark more than 1 State node as entry_state"));
    }

    // Validate pose links & run deterministic Kahn topological sort
    std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
    std::unordered_map<uint32_t, uint32_t> in_degree;
    in_degree.reserve(graph.nodes.size());
    for (const AnimGraphNode& n : graph.nodes) {
        in_degree[n.id] = 0u;
    }

    for (const AnimGraphLink& lk : graph.links) {
        auto fit = out.node_by_id.find(lk.from_node);
        auto tit = out.node_by_id.find(lk.to_node);
        if (fit == out.node_by_id.end() || tit == out.node_by_id.end()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraphLink references missing node ({} -> {})", lk.from_node, lk.to_node)));
        }
        if (lk.from_node == lk.to_node) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraphLink self-loop on node {}", lk.from_node)));
        }
        const AnimGraphNode& fn = *fit->second;
        const AnimGraphNode& tn = *tit->second;
        if (!find_pin(describe_anim_node_pins(fn.kind), lk.from_pin, true)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Unknown output pin '{}.{}'", fn.name, lk.from_pin)));
        }
        if (!find_pin(describe_anim_node_pins(tn.kind), lk.to_pin, false)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Unknown input pin '{}.{}'", tn.name, lk.to_pin)));
        }
        auto& node_in = out.incoming[lk.to_node];
        if (!node_in.emplace(lk.to_pin, &lk).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Duplicate link into input pin '{}.{}'", tn.name, lk.to_pin)));
        }
        adj[lk.from_node].push_back(lk.to_node);
        in_degree[lk.to_node] += 1u;
    }

    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (const AnimGraphNode& n : graph.nodes) {
        if (in_degree[n.id] == 0u) {
            ready.push(n.id);
        }
    }
    out.topo_order.reserve(graph.nodes.size());
    while (!ready.empty()) {
        const uint32_t cur = ready.top();
        ready.pop();
        out.topo_order.push_back(cur);
        if (auto ait = adj.find(cur); ait != adj.end()) {
            for (uint32_t nxt : ait->second) {
                uint32_t& deg = in_degree[nxt];
                if (deg > 0u) {
                    --deg;
                    if (deg == 0u) {
                        ready.push(nxt);
                    }
                }
            }
        }
    }
    if (out.topo_order.size() != graph.nodes.size()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "AnimGraph pose links contain a cycle"));
    }

    // Validate state-machine transitions
    for (const AnimGraphTransition& tr : graph.transitions) {
        auto fit = out.node_by_id.find(tr.from_state_node);
        auto tit = out.node_by_id.find(tr.to_state_node);
        if (fit == out.node_by_id.end() || tit == out.node_by_id.end()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraphTransition references missing state node ({} -> {})",
                            tr.from_state_node, tr.to_state_node)));
        }
        if (fit->second->kind != AnimGraphNodeKind::State ||
            tit->second->kind != AnimGraphNodeKind::State) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "AnimGraphTransition endpoints must both be State nodes"));
        }
        if (tr.from_state_node == tr.to_state_node) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "AnimGraphTransition self-transition is not allowed"));
        }
        if (!is_finite_f(tr.crossfade_sec) || tr.crossfade_sec < 0.0f ||
            !is_finite_f(tr.exit_time_norm) || tr.exit_time_norm < 0.0f || tr.exit_time_norm > 1.0f) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "AnimGraphTransition has invalid crossfade_sec or exit_time_norm"));
        }
        for (const AnimGraphCondition& cond : tr.conditions) {
            auto pit = out.param_index.find(cond.param_name);
            if (pit == out.param_index.end()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Transition condition references unknown parameter '{}'", cond.param_name)));
            }
            const AnimGraphParamType ptype = graph.params[pit->second].type;
            if (!is_finite_f(cond.float_val)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Transition condition has non-finite float threshold"));
            }
            if (ptype == AnimGraphParamType::Trigger) {
                if (cond.op != AnimGraphCompareOp::Trigger) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("Trigger parameter '{}' must use Trigger operator", cond.param_name)));
                }
            } else if (ptype == AnimGraphParamType::Bool) {
                if (cond.op != AnimGraphCompareOp::Equal && cond.op != AnimGraphCompareOp::NotEqual) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("Bool parameter '{}' only supports == or != operators", cond.param_name)));
                }
            } else {
                if (cond.op == AnimGraphCompareOp::Trigger) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("Numeric parameter '{}' cannot use Trigger operator", cond.param_name)));
                }
            }
        }
    }

    return out;
}

RootMotionDelta extract_blendspace_root_motion_local(std::span<const BlendWeight> weights,
                                                     float prev_phase,
                                                     float next_phase_raw,
                                                     bool looping,
                                                     const Skeleton& skel,
                                                     std::span<const AnimationClip> clips,
                                                     const RootMotionConfig& cfg) noexcept {
    if (!cfg.enabled || weights.empty()) {
        return RootMotionDelta::identity();
    }
    Vec3 total_pos = Vec3::zero();
    Quat blended_rot = Quat::identity();
    float rot_w_accum = 0.0f;

    for (const BlendWeight& bw : weights) {
        if (bw.weight <= 1e-5f || bw.clip_index >= clips.size()) {
            continue;
        }
        const AnimationClip& clip = clips[bw.clip_index];
        const float dur = clip.duration_sec;
        if (dur <= 1e-6f) {
            continue;
        }
        const RootMotionDelta rm = extract_clip_root_motion(
            clip, skel, prev_phase * dur, next_phase_raw * dur, looping, cfg);
        total_pos = total_pos + rm.delta_pos * bw.weight;
        if (rot_w_accum <= 1e-5f) {
            blended_rot = rm.delta_rot;
            rot_w_accum = bw.weight;
        } else {
            const float alpha = bw.weight / (rot_w_accum + bw.weight);
            blended_rot = Quat::slerp(blended_rot, rm.delta_rot, alpha);
            rot_w_accum += bw.weight;
        }
    }
    return RootMotionDelta{total_pos, normalize(blended_rot)};
}

} // namespace

// --- Enum string conversions ---

std::string_view anim_param_type_name(AnimGraphParamType type) noexcept {
    switch (type) {
        case AnimGraphParamType::Float:   return "Float";
        case AnimGraphParamType::Bool:    return "Bool";
        case AnimGraphParamType::Int:     return "Int";
        case AnimGraphParamType::Trigger: return "Trigger";
    }
    return "Float";
}

bool parse_anim_param_type(std::string_view sv, AnimGraphParamType& out) noexcept {
    if (sv == "Float")   { out = AnimGraphParamType::Float;   return true; }
    if (sv == "Bool")    { out = AnimGraphParamType::Bool;    return true; }
    if (sv == "Int")     { out = AnimGraphParamType::Int;     return true; }
    if (sv == "Trigger") { out = AnimGraphParamType::Trigger; return true; }
    return false;
}

std::string_view anim_node_kind_name(AnimGraphNodeKind kind) noexcept {
    switch (kind) {
        case AnimGraphNodeKind::State:           return "State";
        case AnimGraphNodeKind::ClipSample:      return "ClipSample";
        case AnimGraphNodeKind::BlendSpace1D:    return "BlendSpace1D";
        case AnimGraphNodeKind::BlendSpace2D:    return "BlendSpace2D";
        case AnimGraphNodeKind::TwoBoneIK:       return "TwoBoneIK";
        case AnimGraphNodeKind::FabrikIK:        return "FabrikIK";
        case AnimGraphNodeKind::LayeredMask:     return "LayeredMask";
        case AnimGraphNodeKind::AdditiveBlend:   return "AdditiveBlend";
        case AnimGraphNodeKind::EventEmit:       return "EventEmit";
        case AnimGraphNodeKind::RootMotion:      return "RootMotion";
        case AnimGraphNodeKind::OutputPose:      return "OutputPose";
        case AnimGraphNodeKind::MotionMatch:     return "MotionMatch";
        case AnimGraphNodeKind::Inertialize:     return "Inertialize";
        case AnimGraphNodeKind::FootPlacementIK: return "FootPlacementIK";
        case AnimGraphNodeKind::AimIK:           return "AimIK";
        case AnimGraphNodeKind::HandIK:          return "HandIK";
    }
    return "ClipSample";
}

bool parse_anim_node_kind(std::string_view sv, AnimGraphNodeKind& out) noexcept {
    if (sv == "State")           { out = AnimGraphNodeKind::State;           return true; }
    if (sv == "ClipSample")      { out = AnimGraphNodeKind::ClipSample;      return true; }
    if (sv == "BlendSpace1D")    { out = AnimGraphNodeKind::BlendSpace1D;    return true; }
    if (sv == "BlendSpace2D")    { out = AnimGraphNodeKind::BlendSpace2D;    return true; }
    if (sv == "TwoBoneIK")       { out = AnimGraphNodeKind::TwoBoneIK;       return true; }
    if (sv == "FabrikIK")        { out = AnimGraphNodeKind::FabrikIK;        return true; }
    if (sv == "LayeredMask")     { out = AnimGraphNodeKind::LayeredMask;     return true; }
    if (sv == "AdditiveBlend")   { out = AnimGraphNodeKind::AdditiveBlend;   return true; }
    if (sv == "EventEmit")       { out = AnimGraphNodeKind::EventEmit;       return true; }
    if (sv == "RootMotion")      { out = AnimGraphNodeKind::RootMotion;      return true; }
    if (sv == "OutputPose")      { out = AnimGraphNodeKind::OutputPose;      return true; }
    if (sv == "MotionMatch")     { out = AnimGraphNodeKind::MotionMatch;     return true; }
    if (sv == "Inertialize")     { out = AnimGraphNodeKind::Inertialize;     return true; }
    if (sv == "FootPlacementIK") { out = AnimGraphNodeKind::FootPlacementIK; return true; }
    if (sv == "AimIK")           { out = AnimGraphNodeKind::AimIK;           return true; }
    if (sv == "HandIK")          { out = AnimGraphNodeKind::HandIK;          return true; }
    return false;
}

std::string_view anim_compare_op_name(AnimGraphCompareOp op) noexcept {
    switch (op) {
        case AnimGraphCompareOp::Equal:        return "==";
        case AnimGraphCompareOp::NotEqual:     return "!=";
        case AnimGraphCompareOp::Less:         return "<";
        case AnimGraphCompareOp::LessEqual:    return "<=";
        case AnimGraphCompareOp::Greater:      return ">";
        case AnimGraphCompareOp::GreaterEqual: return ">=";
        case AnimGraphCompareOp::Trigger:      return "Trigger";
    }
    return "==";
}

bool parse_anim_compare_op(std::string_view sv, AnimGraphCompareOp& out) noexcept {
    if (sv == "==" || sv == "Equal")        { out = AnimGraphCompareOp::Equal;        return true; }
    if (sv == "!=" || sv == "NotEqual")     { out = AnimGraphCompareOp::NotEqual;     return true; }
    if (sv == "<"  || sv == "Less")         { out = AnimGraphCompareOp::Less;         return true; }
    if (sv == "<=" || sv == "LessEqual")    { out = AnimGraphCompareOp::LessEqual;    return true; }
    if (sv == ">"  || sv == "Greater")      { out = AnimGraphCompareOp::Greater;      return true; }
    if (sv == ">=" || sv == "GreaterEqual") { out = AnimGraphCompareOp::GreaterEqual; return true; }
    if (sv == "Trigger")                    { out = AnimGraphCompareOp::Trigger;      return true; }
    return false;
}

std::vector<AnimGraphPinDesc> describe_anim_node_pins(AnimGraphNodeKind kind) {
    switch (kind) {
        case AnimGraphNodeKind::ClipSample:
        case AnimGraphNodeKind::BlendSpace1D:
        case AnimGraphNodeKind::BlendSpace2D:
        case AnimGraphNodeKind::MotionMatch:
            return {{"pose", true}};
        case AnimGraphNodeKind::State:
        case AnimGraphNodeKind::TwoBoneIK:
        case AnimGraphNodeKind::FabrikIK:
        case AnimGraphNodeKind::EventEmit:
        case AnimGraphNodeKind::RootMotion:
        case AnimGraphNodeKind::Inertialize:
        case AnimGraphNodeKind::FootPlacementIK:
        case AnimGraphNodeKind::AimIK:
        case AnimGraphNodeKind::HandIK:
            return {{"pose", false}, {"pose", true}};
        case AnimGraphNodeKind::LayeredMask:
            return {{"base", false}, {"overlay", false}, {"pose", true}};
        case AnimGraphNodeKind::AdditiveBlend:
            return {{"base", false}, {"additive", false}, {"pose", true}};
        case AnimGraphNodeKind::OutputPose:
            return {{"pose", false}};
    }
    return {};
}

AnimGraph make_default_anim_graph(std::string_view name, std::string_view default_clip) {
    AnimGraph g{};
    g.version = kCurrentAnimGraphVersion;
    g.name = name.empty() ? std::string("DefaultAnimGraph") : std::string(name);

    AnimGraphNode clip{};
    clip.id = 1u;
    clip.kind = AnimGraphNodeKind::ClipSample;
    clip.name = "IdleClip";
    clip.pos = {40.0f, 100.0f};
    clip.clip_name = std::string(default_clip);
    clip.clip_index = 0u;
    clip.speed = 1.0f;
    clip.looping = true;

    AnimGraphNode st{};
    st.id = 2u;
    st.kind = AnimGraphNodeKind::State;
    st.name = "Idle";
    st.pos = {260.0f, 100.0f};
    st.entry_state = true;

    AnimGraphNode out{};
    out.id = 3u;
    out.kind = AnimGraphNodeKind::OutputPose;
    out.name = "OutputPose";
    out.pos = {480.0f, 100.0f};

    g.nodes = {std::move(clip), std::move(st), std::move(out)};
    g.links = {
        {1u, "pose", 2u, "pose"},
        {2u, "pose", 3u, "pose"},
    };
    return g;
}

// --- .stanim DSL parser & formatter ---

Result<AnimGraph> parse_stanim(std::string_view src) {
    StanimLexer lex{src, 0u, 1u};
    auto kw = lex.read_ident();
    if (!kw || *kw != "anim_graph") {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected 'anim_graph' block header", lex.line)));
    }
    auto gname = lex.read_string();
    if (!gname) return std::unexpected(gname.error());
    if (!lex.consume('{')) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected '{{' after anim_graph name", lex.line)));
    }

    AnimGraph graph{};
    graph.name = std::move(*gname);
    bool closed_graph = false;
    struct DeferredCondLiteral {
        size_t tr_idx = 0u;
        size_t cond_idx = 0u;
        std::string raw;
        uint32_t line = 1u;
        bool is_bool_token = false;
    };
    std::vector<DeferredCondLiteral> deferred_cond_literals;

    while (!lex.eof()) {
        if (lex.consume('}')) {
            closed_graph = true;
            break;
        }
        auto tok = lex.read_ident();
        if (!tok) return std::unexpected(tok.error());

        if (*tok == "version") {
            if (!lex.consume(':')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ':'", lex.line)));
            }
            auto v = lex.read_u32();
            if (!v) return std::unexpected(v.error());
            graph.version = *v;
            (void)lex.consume(',');
        } else if (*tok == "param") {
            if (graph.params.size() >= kMaxAnimGraphParams) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds max param count"));
            }
            auto pname = lex.read_string();
            if (!pname) return std::unexpected(pname.error());
            auto ptype_str = lex.read_ident();
            if (!ptype_str) return std::unexpected(ptype_str.error());
            AnimGraphParam p{};
            p.name = std::move(*pname);
            if (!parse_anim_param_type(*ptype_str, p.type)) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: unknown parameter type '{}'", lex.line, *ptype_str)));
            }
            if (lex.consume('=')) {
                if (p.type == AnimGraphParamType::Float) {
                    auto f = lex.read_float(); if (!f) return std::unexpected(f.error());
                    p.float_val = *f;
                } else if (p.type == AnimGraphParamType::Bool) {
                    auto b = lex.read_bool(); if (!b) return std::unexpected(b.error());
                    p.bool_val = *b;
                } else if (p.type == AnimGraphParamType::Int) {
                    auto iv = lex.read_i32(); if (!iv) return std::unexpected(iv.error());
                    p.int_val = *iv;
                } else {
                    auto b = lex.read_bool(); if (!b) return std::unexpected(b.error());
                    p.bool_val = *b;
                }
            }
            (void)lex.consume(',');
            graph.params.push_back(std::move(p));
        } else if (*tok == "node") {
            if (graph.nodes.size() >= kMaxAnimGraphNodes) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds max node count"));
            }
            auto nid = lex.read_u32(); if (!nid) return std::unexpected(nid.error());
            auto nname = lex.read_string(); if (!nname) return std::unexpected(nname.error());
            if (!lex.consume('{')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '{{' for node", lex.line)));
            }
            AnimGraphNode node{};
            node.id = *nid;
            node.name = std::move(*nname);
            bool saw_kind = false;
            bool closed_node = false;

            while (!lex.eof()) {
                if (lex.consume('}')) {
                    closed_node = true;
                    break;
                }
                auto field = lex.read_ident();
                if (!field) return std::unexpected(field.error());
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
                    if (!parse_anim_node_kind(ks, node.kind)) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: unknown node kind '{}'", lex.line, ks)));
                    }
                    saw_kind = true;
                } else if (*field == "pos") {
                    auto r = lex.read_float2(); if (!r) return std::unexpected(r.error());
                    node.pos = *r;
                } else if (*field == "entry") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.entry_state = *r;
                } else if (*field == "clip") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.clip_name = std::move(*r);
                } else if (*field == "clip_index") {
                    auto r = lex.read_u32(); if (!r) return std::unexpected(r.error());
                    node.clip_index = *r;
                } else if (*field == "speed") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.speed = *r;
                } else if (*field == "looping") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.looping = *r;
                } else if (*field == "param_x") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.param_x = std::move(*r);
                } else if (*field == "param_y") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.param_y = std::move(*r);
                } else if (*field == "event_weight_threshold") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.event_weight_threshold = *r;
                } else if (*field == "sample1d") {
                    if (!lex.consume('[')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", lex.line)));
                    AnimGraphSample1D s{};
                    auto px = lex.read_float(); if (!px) return std::unexpected(px.error());
                    s.position = *px;
                    (void)lex.consume(',');
                    if (lex.peek() == '"') {
                        auto cn = lex.read_string(); if (!cn) return std::unexpected(cn.error());
                        s.clip_name = std::move(*cn);
                    } else {
                        auto ci = lex.read_u32(); if (!ci) return std::unexpected(ci.error());
                        s.clip_index = *ci;
                    }
                    if (lex.consume(',')) {
                        auto sp = lex.read_float(); if (!sp) return std::unexpected(sp.error());
                        s.speed = *sp;
                    }
                    if (!lex.consume(']')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", lex.line)));
                    node.samples_1d.push_back(std::move(s));
                } else if (*field == "sample2d") {
                    if (!lex.consume('[')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", lex.line)));
                    AnimGraphSample2D s{};
                    auto px = lex.read_float(); if (!px) return std::unexpected(px.error());
                    (void)lex.consume(',');
                    auto py = lex.read_float(); if (!py) return std::unexpected(py.error());
                    s.position = {*px, *py};
                    (void)lex.consume(',');
                    if (lex.peek() == '"') {
                        auto cn = lex.read_string(); if (!cn) return std::unexpected(cn.error());
                        s.clip_name = std::move(*cn);
                    } else {
                        auto ci = lex.read_u32(); if (!ci) return std::unexpected(ci.error());
                        s.clip_index = *ci;
                    }
                    if (lex.consume(',')) {
                        auto sp = lex.read_float(); if (!sp) return std::unexpected(sp.error());
                        s.speed = *sp;
                    }
                    if (!lex.consume(']')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", lex.line)));
                    node.samples_2d.push_back(std::move(s));
                } else if (*field == "weight") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.weight = *r;
                } else if (*field == "weight_param") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.weight_param = std::move(*r);
                } else if (*field == "mask_root") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.mask_root_bone = std::move(*r);
                } else if (*field == "ref_clip") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.ref_clip_name = std::move(*r);
                } else if (*field == "ref_clip_index") {
                    auto r = lex.read_u32(); if (!r) return std::unexpected(r.error());
                    node.ref_clip_index = *r;
                } else if (*field == "root_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.root_bone = std::move(*r);
                } else if (*field == "mid_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.mid_bone = std::move(*r);
                } else if (*field == "end_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.end_bone = std::move(*r);
                } else if (*field == "target") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.target_pos = *r;
                } else if (*field == "pole") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.pole_target = *r;
                } else if (*field == "use_pole") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.use_pole_target = *r;
                } else if (*field == "max_extension") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_extension_ratio = *r;
                } else if (*field == "chain") {
                    auto r = lex.read_string_array(); if (!r) return std::unexpected(r.error());
                    node.chain_bones = std::move(*r);
                } else if (*field == "cone_angles") {
                    auto r = lex.read_float_array(); if (!r) return std::unexpected(r.error());
                    node.max_cone_angles_deg = std::move(*r);
                } else if (*field == "default_cone_angle") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.default_max_cone_angle_deg = *r;
                } else if (*field == "tolerance") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.tolerance = *r;
                } else if (*field == "max_iterations") {
                    auto r = lex.read_u32(); if (!r) return std::unexpected(r.error());
                    node.max_iterations = *r;
                } else if (*field == "event") {
                    if (!lex.consume('[')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", lex.line)));
                    AnimGraphEventDef ev{};
                    if (lex.peek() == '"') {
                        auto cn = lex.read_string(); if (!cn) return std::unexpected(cn.error());
                        ev.clip_name = std::move(*cn);
                    } else {
                        auto ci = lex.read_u32(); if (!ci) return std::unexpected(ci.error());
                        ev.clip_index = *ci;
                    }
                    (void)lex.consume(',');
                    auto t = lex.read_float(); if (!t) return std::unexpected(t.error());
                    ev.time = *t;
                    (void)lex.consume(',');
                    auto norm = lex.read_bool(); if (!norm) return std::unexpected(norm.error());
                    ev.normalized = *norm;
                    (void)lex.consume(',');
                    auto enm = lex.read_string(); if (!enm) return std::unexpected(enm.error());
                    ev.name = std::move(*enm);
                    if (lex.consume(',')) {
                        auto ep = lex.read_float(); if (!ep) return std::unexpected(ep.error());
                        ev.param = *ep;
                    }
                    if (!lex.consume(']')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", lex.line)));
                    node.events.push_back(std::move(ev));
                } else if (*field == "extract_xz") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.extract_xz = *r;
                } else if (*field == "extract_y") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.extract_y = *r;
                } else if (*field == "extract_yaw") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.extract_yaw = *r;
                } else if (*field == "zero_extracted") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.zero_extracted_in_pose = *r;
                } else if (*field == "motion_clip") {
                    if (!lex.consume('[')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", lex.line)));
                    AnimGraphMotionClipDef mc{};
                    if (lex.peek() == '"') {
                        auto cn = lex.read_string(); if (!cn) return std::unexpected(cn.error());
                        mc.clip_name = std::move(*cn);
                    } else {
                        auto ci = lex.read_u32(); if (!ci) return std::unexpected(ci.error());
                        mc.clip_index = *ci;
                    }
                    if (lex.consume(',')) {
                        auto tm = lex.read_u32(); if (!tm) return std::unexpected(tm.error());
                        mc.tag_mask = *tm;
                    }
                    if (lex.consume(',')) {
                        auto lp = lex.read_bool(); if (!lp) return std::unexpected(lp.error());
                        mc.looping = *lp;
                    }
                    if (lex.consume(',')) {
                        auto sv = lex.read_float3(); if (!sv) return std::unexpected(sv.error());
                        mc.synthetic_root_velocity = *sv;
                    }
                    if (lex.consume(',')) {
                        auto yr = lex.read_float(); if (!yr) return std::unexpected(yr.error());
                        mc.synthetic_yaw_rate_rad = *yr;
                    }
                    if (!lex.consume(']')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", lex.line)));
                    node.motion_clips.push_back(std::move(mc));
                } else if (*field == "sample_rate_hz") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.sample_rate_hz = *r;
                } else if (*field == "search_interval") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.search_interval_sec = *r;
                } else if (*field == "continue_bias") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.continue_cost_bias = *r;
                } else if (*field == "motion_weights") {
                    auto arr = lex.read_float_array(); if (!arr) return std::unexpected(arr.error());
                    if (arr->size() != 5u) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: motion_weights requires 5 floats", lex.line)));
                    node.motion_weights.trajectory_pos_w = (*arr)[0];
                    node.motion_weights.trajectory_dir_w = (*arr)[1];
                    node.motion_weights.pose_pos_w = (*arr)[2];
                    node.motion_weights.pose_vel_w = (*arr)[3];
                    node.motion_weights.hip_vel_w = (*arr)[4];
                } else if (*field == "foot_lock") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.foot_lock_enabled = *r;
                } else if (*field == "foot_unlock_blend") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.foot_unlock_blend_sec = *r;
                } else if (*field == "hips_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.hips_bone = std::move(*r);
                } else if (*field == "left_foot_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.left_foot_bone = std::move(*r);
                } else if (*field == "right_foot_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.right_foot_bone = std::move(*r);
                } else if (*field == "half_life") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.half_life_sec = *r;
                } else if (*field == "quintic") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.inertialize_quintic = *r;
                } else if (*field == "pelvis_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.pelvis_bone = std::move(*r);
                } else if (*field == "left_hip_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.left_hip_bone = std::move(*r);
                } else if (*field == "left_knee_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.left_knee_bone = std::move(*r);
                } else if (*field == "right_hip_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.right_hip_bone = std::move(*r);
                } else if (*field == "right_knee_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.right_knee_bone = std::move(*r);
                } else if (*field == "foot_height_offset") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.foot_height_offset = *r;
                } else if (*field == "max_step_up") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_step_up = *r;
                } else if (*field == "max_step_down") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_step_down = *r;
                } else if (*field == "max_ankle_pitch") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_ankle_pitch_deg = *r;
                } else if (*field == "max_ankle_roll") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_ankle_roll_deg = *r;
                } else if (*field == "bone_weights") {
                    auto r = lex.read_float_array(); if (!r) return std::unexpected(r.error());
                    node.bone_weights = std::move(*r);
                } else if (*field == "aim_axis") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.aim_axis = *r;
                } else if (*field == "up_axis") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.up_axis = *r;
                } else if (*field == "max_yaw") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_yaw_deg = *r;
                } else if (*field == "max_pitch") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.max_pitch_deg = *r;
                } else if (*field == "deadzone") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.deadzone_deg = *r;
                } else if (*field == "clavicle_bone") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.clavicle_bone = std::move(*r);
                } else if (*field == "target_rot") {
                    auto arr = lex.read_float_array(); if (!arr) return std::unexpected(arr.error());
                    if (arr->size() != 4u) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: target_rot requires 4 floats", lex.line)));
                    node.target_rot = Quat((*arr)[0], (*arr)[1], (*arr)[2], (*arr)[3]);
                } else if (*field == "align_wrist") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.align_wrist_rotation = *r;
                } else if (*field == "engage_blend") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.engage_blend_sec = *r;
                } else if (*field == "release_blend") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.release_blend_sec = *r;
                } else {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: unknown node field '{}'", lex.line, *field)));
                }
                (void)lex.consume(',');
            }
            if (!closed_node) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: unterminated node '{}' block", lex.line, node.name)));
            }
            if (!saw_kind) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Node '{}' missing required 'kind' field", node.name)));
            }
            graph.nodes.push_back(std::move(node));
        } else if (*tok == "link") {
            if (graph.links.size() >= kMaxAnimGraphLinks) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds max link count"));
            }
            auto fn = lex.read_u32(); if (!fn) return std::unexpected(fn.error());
            if (!lex.consume('.')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '.'", lex.line)));
            auto fp = lex.read_ident(); if (!fp) return std::unexpected(fp.error());
            if (!lex.consume_arrow()) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '->'", lex.line)));
            auto tn = lex.read_u32(); if (!tn) return std::unexpected(tn.error());
            if (!lex.consume('.')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '.'", lex.line)));
            auto tp = lex.read_ident(); if (!tp) return std::unexpected(tp.error());
            (void)lex.consume(',');
            graph.links.push_back(AnimGraphLink{*fn, std::move(*fp), *tn, std::move(*tp)});
        } else if (*tok == "transition") {
            if (graph.transitions.size() >= kMaxAnimGraphTransitions) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "AnimGraph exceeds max transition count"));
            }
            auto fn = lex.read_u32(); if (!fn) return std::unexpected(fn.error());
            if (!lex.consume_arrow()) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '->'", lex.line)));
            auto tn = lex.read_u32(); if (!tn) return std::unexpected(tn.error());
            if (!lex.consume('{')) return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '{{' for transition", lex.line)));
            AnimGraphTransition tr{};
            tr.from_state_node = *fn;
            tr.to_state_node = *tn;
            bool closed_tr = false;

            while (!lex.eof()) {
                if (lex.consume('}')) {
                    closed_tr = true;
                    break;
                }
                auto tf = lex.read_ident(); if (!tf) return std::unexpected(tf.error());
                if (*tf == "when") {
                    auto pn = lex.read_string(); if (!pn) return std::unexpected(pn.error());
                    auto op_s = lex.read_op_token(); if (!op_s) return std::unexpected(op_s.error());
                    AnimGraphCondition cond{};
                    cond.param_name = std::move(*pn);
                    if (!parse_anim_compare_op(*op_s, cond.op)) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: unknown compare op '{}'", lex.line, *op_s)));
                    }
                    if (cond.op != AnimGraphCompareOp::Trigger) {
                        // Look up declared param type if already parsed, else inspect token
                        std::optional<AnimGraphParamType> known_type;
                        for (const AnimGraphParam& p : graph.params) {
                            if (p.name == cond.param_name) {
                                known_type = p.type;
                                break;
                            }
                        }
                        if (known_type == AnimGraphParamType::Bool) {
                            auto bv = lex.read_bool(); if (!bv) return std::unexpected(bv.error());
                            cond.bool_val = *bv;
                        } else if (known_type == AnimGraphParamType::Int) {
                            auto iv = lex.read_i32(); if (!iv) return std::unexpected(iv.error());
                            cond.int_val = *iv;
                        } else if (known_type == AnimGraphParamType::Float) {
                            auto fv = lex.read_float(); if (!fv) return std::unexpected(fv.error());
                            cond.float_val = *fv;
                        } else if (lex.peek() == 't' || lex.peek() == 'f') {
                            const uint32_t tok_line = lex.line;
                            auto bv = lex.read_bool(); if (!bv) return std::unexpected(bv.error());
                            cond.bool_val = *bv;
                            deferred_cond_literals.push_back(DeferredCondLiteral{
                                graph.transitions.size(), tr.conditions.size(), *bv ? "true" : "false", tok_line, true
                            });
                        } else {
                            // Param not declared yet: preserve exact raw numeric token until after all params are parsed
                            const uint32_t tok_line = lex.line;
                            auto raw = lex.read_raw_number_token();
                            if (!raw) return std::unexpected(raw.error());
                            deferred_cond_literals.push_back(DeferredCondLiteral{
                                graph.transitions.size(), tr.conditions.size(), std::move(*raw), tok_line, false
                            });
                        }
                    }
                    (void)lex.consume(',');
                    tr.conditions.push_back(std::move(cond));
                } else {
                    if (!lex.consume(':')) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: expected ':' after transition field '{}'", lex.line, *tf)));
                    }
                    if (*tf == "crossfade") {
                        auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                        tr.crossfade_sec = *r;
                    } else if (*tf == "has_exit_time") {
                        auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                        tr.has_exit_time = *r;
                    } else if (*tf == "exit_time") {
                        auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                        tr.exit_time_norm = *r;
                    } else {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: unknown transition field '{}'", lex.line, *tf)));
                    }
                    (void)lex.consume(',');
                }
            }
            if (!closed_tr) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: unterminated transition block", lex.line)));
            }
            graph.transitions.push_back(std::move(tr));
        } else {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: unexpected token '{}' in anim_graph", lex.line, *tok)));
        }
    }

    if (!closed_graph) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unterminated anim_graph block", lex.line)));
    }
    if (!lex.eof()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unexpected trailing tokens after anim_graph", lex.line)));
    }

    // Resolve deferred numeric condition literals & normalize condition fields against declared parameter types
    {
        std::unordered_map<std::string, AnimGraphParamType> ptypes;
        ptypes.reserve(graph.params.size());
        for (const AnimGraphParam& p : graph.params) {
            ptypes[p.name] = p.type;
        }
        for (const DeferredCondLiteral& def : deferred_cond_literals) {
            if (def.tr_idx >= graph.transitions.size()) continue;
            auto& conds = graph.transitions[def.tr_idx].conditions;
            if (def.cond_idx >= conds.size()) continue;
            AnimGraphCondition& c = conds[def.cond_idx];
            auto it = ptypes.find(c.param_name);
            if (it == ptypes.end()) continue; // validate_anim_graph reports unknown param
            if (def.is_bool_token) {
                if (it->second != AnimGraphParamType::Bool && it->second != AnimGraphParamType::Trigger) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: boolean literal '{}' invalid for non-Bool param '{}'",
                                    def.line, def.raw, c.param_name)));
                }
            } else if (it->second == AnimGraphParamType::Int) {
                int32_t iv = 0;
                const auto [ptr, ec] = std::from_chars(def.raw.data(), def.raw.data() + def.raw.size(), iv);
                if (ec != std::errc{} || ptr != def.raw.data() + def.raw.size()) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: invalid int32 literal '{}' for Int param '{}'",
                                    def.line, def.raw, c.param_name)));
                }
                c.int_val = iv;
                c.float_val = 0.0f;
                c.bool_val = false;
            } else if (it->second == AnimGraphParamType::Float) {
                char* end_ptr = nullptr;
                const double dv = std::strtod(def.raw.c_str(), &end_ptr);
                if (end_ptr != def.raw.c_str() + def.raw.size() || !std::isfinite(dv) ||
                    dv < -static_cast<double>(std::numeric_limits<float>::max()) ||
                    dv >  static_cast<double>(std::numeric_limits<float>::max())) {
                    return std::unexpected(make_error(
                        ErrorCode::ParseError,
                        std::format("Line {}: invalid or non-finite float '{}' for Float param '{}'",
                                    def.line, def.raw, c.param_name)));
                }
                c.float_val = static_cast<float>(dv);
                c.int_val = 0;
                c.bool_val = false;
            } else if (it->second == AnimGraphParamType::Bool) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: expected 'true' or 'false' for Bool param '{}', got '{}'",
                                def.line, c.param_name, def.raw)));
            }
        }
        for (AnimGraphTransition& tr : graph.transitions) {
            for (AnimGraphCondition& c : tr.conditions) {
                auto it = ptypes.find(c.param_name);
                if (it == ptypes.end()) continue;
                switch (it->second) {
                    case AnimGraphParamType::Float:
                        c.int_val = 0;
                        c.bool_val = false;
                        break;
                    case AnimGraphParamType::Int:
                        c.float_val = 0.0f;
                        c.bool_val = false;
                        break;
                    case AnimGraphParamType::Bool:
                        c.float_val = 0.0f;
                        c.int_val = 0;
                        break;
                    case AnimGraphParamType::Trigger:
                        c.float_val = 0.0f;
                        c.int_val = 0;
                        c.bool_val = false;
                        break;
                }
            }
        }
    }

    if (auto vst = validate_anim_graph(graph); !vst) {
        return std::unexpected(vst.error());
    }
    return graph;
}

Result<AnimGraph> load_stanim(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Failed to open .stanim file: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();

    size_t first = 0u;
    while (first < content.size() && std::isspace(static_cast<unsigned char>(content[first]))) {
        ++first;
    }
    if (first < content.size() && content[first] == '{') {
        auto jv = scene::parse_json(content);
        if (!jv) return std::unexpected(jv.error());
        return anim_graph_from_json(*jv);
    }
    return parse_stanim(content);
}

std::string format_stanim(const AnimGraph& graph) {
    std::string out;
    out.reserve(1024u + graph.nodes.size() * 192u);
    out += "anim_graph " + escape_quoted(graph.name) + " {\n";
    out += std::format("  version: {}\n", graph.version);

    if (!graph.params.empty()) {
        out += "\n";
        for (const AnimGraphParam& p : graph.params) {
            out += std::format("  param {} {}", escape_quoted(p.name), anim_param_type_name(p.type));
            if (p.type == AnimGraphParamType::Float) {
                out += " = " + fmt_f(p.float_val);
            } else if (p.type == AnimGraphParamType::Bool) {
                out += p.bool_val ? " = true" : " = false";
            } else if (p.type == AnimGraphParamType::Int) {
                out += std::format(" = {}", p.int_val);
            }
            out += "\n";
        }
    }

    for (const AnimGraphNode& n : graph.nodes) {
        out += std::format("\n  node {} {} {{\n", n.id, escape_quoted(n.name));
        out += std::format("    kind: {}\n", anim_node_kind_name(n.kind));
        out += std::format("    pos: [{}, {}]\n", fmt_f(n.pos.x), fmt_f(n.pos.y));

        switch (n.kind) {
            case AnimGraphNodeKind::State:
                if (n.entry_state) out += "    entry: true\n";
                if (!n.clip_name.empty()) out += "    clip: " + escape_quoted(n.clip_name) + "\n";
                if (n.clip_index != UINT32_MAX) out += std::format("    clip_index: {}\n", n.clip_index);
                if (n.speed != 1.0f) out += "    speed: " + fmt_f(n.speed) + "\n";
                if (!n.looping) out += "    looping: false\n";
                break;
            case AnimGraphNodeKind::ClipSample:
                if (!n.clip_name.empty()) out += "    clip: " + escape_quoted(n.clip_name) + "\n";
                if (n.clip_index != UINT32_MAX) out += std::format("    clip_index: {}\n", n.clip_index);
                out += "    speed: " + fmt_f(n.speed) + "\n";
                out += std::format("    looping: {}\n", n.looping ? "true" : "false");
                break;
            case AnimGraphNodeKind::BlendSpace1D:
                out += "    param_x: " + escape_quoted(n.param_x) + "\n";
                out += std::format("    looping: {}\n", n.looping ? "true" : "false");
                out += "    event_weight_threshold: " + fmt_f(n.event_weight_threshold) + "\n";
                for (const AnimGraphSample1D& s : n.samples_1d) {
                    const std::string ctok = !s.clip_name.empty() ? escape_quoted(s.clip_name) : std::to_string(s.clip_index);
                    out += std::format("    sample1d: [{}, {}, {}]\n", fmt_f(s.position), ctok, fmt_f(s.speed));
                }
                break;
            case AnimGraphNodeKind::BlendSpace2D:
                out += "    param_x: " + escape_quoted(n.param_x) + "\n";
                out += "    param_y: " + escape_quoted(n.param_y) + "\n";
                out += std::format("    looping: {}\n", n.looping ? "true" : "false");
                out += "    event_weight_threshold: " + fmt_f(n.event_weight_threshold) + "\n";
                for (const AnimGraphSample2D& s : n.samples_2d) {
                    const std::string ctok = !s.clip_name.empty() ? escape_quoted(s.clip_name) : std::to_string(s.clip_index);
                    out += std::format("    sample2d: [{}, {}, {}, {}]\n",
                                       fmt_f(s.position.x), fmt_f(s.position.y), ctok, fmt_f(s.speed));
                }
                break;
            case AnimGraphNodeKind::TwoBoneIK:
                out += "    root_bone: " + escape_quoted(n.root_bone) + "\n";
                out += "    mid_bone: " + escape_quoted(n.mid_bone) + "\n";
                out += "    end_bone: " + escape_quoted(n.end_bone) + "\n";
                out += std::format("    target: [{}, {}, {}]\n",
                                   fmt_f(n.target_pos.x), fmt_f(n.target_pos.y), fmt_f(n.target_pos.z));
                out += std::format("    pole: [{}, {}, {}]\n",
                                   fmt_f(n.pole_target.x), fmt_f(n.pole_target.y), fmt_f(n.pole_target.z));
                out += std::format("    use_pole: {}\n", n.use_pole_target ? "true" : "false");
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                out += "    max_extension: " + fmt_f(n.max_extension_ratio) + "\n";
                break;
            case AnimGraphNodeKind::FabrikIK:
                out += "    chain: [";
                for (size_t i = 0; i < n.chain_bones.size(); ++i) {
                    if (i > 0u) out += ", ";
                    out += escape_quoted(n.chain_bones[i]);
                }
                out += "]\n";
                if (!n.max_cone_angles_deg.empty()) {
                    out += "    cone_angles: [";
                    for (size_t i = 0; i < n.max_cone_angles_deg.size(); ++i) {
                        if (i > 0u) out += ", ";
                        out += fmt_f(n.max_cone_angles_deg[i]);
                    }
                    out += "]\n";
                }
                out += "    default_cone_angle: " + fmt_f(n.default_max_cone_angle_deg) + "\n";
                out += std::format("    target: [{}, {}, {}]\n",
                                   fmt_f(n.target_pos.x), fmt_f(n.target_pos.y), fmt_f(n.target_pos.z));
                out += "    tolerance: " + fmt_f(n.tolerance) + "\n";
                out += std::format("    max_iterations: {}\n", n.max_iterations);
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                break;
            case AnimGraphNodeKind::LayeredMask:
                if (!n.mask_root_bone.empty()) out += "    mask_root: " + escape_quoted(n.mask_root_bone) + "\n";
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                break;
            case AnimGraphNodeKind::AdditiveBlend:
                if (!n.mask_root_bone.empty()) out += "    mask_root: " + escape_quoted(n.mask_root_bone) + "\n";
                if (!n.ref_clip_name.empty()) out += "    ref_clip: " + escape_quoted(n.ref_clip_name) + "\n";
                if (n.ref_clip_index != UINT32_MAX) out += std::format("    ref_clip_index: {}\n", n.ref_clip_index);
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                break;
            case AnimGraphNodeKind::EventEmit:
                for (const AnimGraphEventDef& ev : n.events) {
                    const std::string ctok = (!ev.clip_name.empty() || ev.clip_index == UINT32_MAX)
                        ? escape_quoted(ev.clip_name)
                        : std::to_string(ev.clip_index);
                    out += std::format("    event: [{}, {}, {}, {}, {}]\n",
                                       ctok, fmt_f(ev.time), ev.normalized ? "true" : "false",
                                       escape_quoted(ev.name), fmt_f(ev.param));
                }
                break;
            case AnimGraphNodeKind::RootMotion:
                if (!n.root_bone.empty()) out += "    root_bone: " + escape_quoted(n.root_bone) + "\n";
                out += std::format("    extract_xz: {}\n", n.extract_xz ? "true" : "false");
                out += std::format("    extract_y: {}\n", n.extract_y ? "true" : "false");
                out += std::format("    extract_yaw: {}\n", n.extract_yaw ? "true" : "false");
                out += std::format("    zero_extracted: {}\n", n.zero_extracted_in_pose ? "true" : "false");
                break;
            case AnimGraphNodeKind::OutputPose:
                break;
            case AnimGraphNodeKind::MotionMatch:
                out += "    sample_rate_hz: " + fmt_f(n.sample_rate_hz) + "\n";
                out += "    search_interval: " + fmt_f(n.search_interval_sec) + "\n";
                out += "    continue_bias: " + fmt_f(n.continue_cost_bias) + "\n";
                out += std::format("    motion_weights: [{}, {}, {}, {}, {}]\n",
                                   fmt_f(n.motion_weights.trajectory_pos_w),
                                   fmt_f(n.motion_weights.trajectory_dir_w),
                                   fmt_f(n.motion_weights.pose_pos_w),
                                   fmt_f(n.motion_weights.pose_vel_w),
                                   fmt_f(n.motion_weights.hip_vel_w));
                out += std::format("    foot_lock: {}\n", n.foot_lock_enabled ? "true" : "false");
                out += "    foot_unlock_blend: " + fmt_f(n.foot_unlock_blend_sec) + "\n";
                if (!n.root_bone.empty()) out += "    root_bone: " + escape_quoted(n.root_bone) + "\n";
                if (!n.hips_bone.empty()) out += "    hips_bone: " + escape_quoted(n.hips_bone) + "\n";
                if (!n.left_foot_bone.empty()) out += "    left_foot_bone: " + escape_quoted(n.left_foot_bone) + "\n";
                if (!n.right_foot_bone.empty()) out += "    right_foot_bone: " + escape_quoted(n.right_foot_bone) + "\n";
                for (const AnimGraphMotionClipDef& mc : n.motion_clips) {
                    const std::string ctok = !mc.clip_name.empty() ? escape_quoted(mc.clip_name) : std::to_string(mc.clip_index);
                    out += std::format("    motion_clip: [{}, {}, {}, [{}, {}, {}], {}]\n",
                                       ctok, mc.tag_mask, mc.looping ? "true" : "false",
                                       fmt_f(mc.synthetic_root_velocity.x),
                                       fmt_f(mc.synthetic_root_velocity.y),
                                       fmt_f(mc.synthetic_root_velocity.z),
                                       fmt_f(mc.synthetic_yaw_rate_rad));
                }
                break;
            case AnimGraphNodeKind::Inertialize:
                out += "    half_life: " + fmt_f(n.half_life_sec) + "\n";
                out += std::format("    quintic: {}\n", n.inertialize_quintic ? "true" : "false");
                break;
            case AnimGraphNodeKind::FootPlacementIK:
                if (!n.pelvis_bone.empty()) out += "    pelvis_bone: " + escape_quoted(n.pelvis_bone) + "\n";
                if (!n.left_hip_bone.empty()) out += "    left_hip_bone: " + escape_quoted(n.left_hip_bone) + "\n";
                if (!n.left_knee_bone.empty()) out += "    left_knee_bone: " + escape_quoted(n.left_knee_bone) + "\n";
                if (!n.left_foot_bone.empty()) out += "    left_foot_bone: " + escape_quoted(n.left_foot_bone) + "\n";
                if (!n.right_hip_bone.empty()) out += "    right_hip_bone: " + escape_quoted(n.right_hip_bone) + "\n";
                if (!n.right_knee_bone.empty()) out += "    right_knee_bone: " + escape_quoted(n.right_knee_bone) + "\n";
                if (!n.right_foot_bone.empty()) out += "    right_foot_bone: " + escape_quoted(n.right_foot_bone) + "\n";
                out += "    foot_height_offset: " + fmt_f(n.foot_height_offset) + "\n";
                out += "    max_step_up: " + fmt_f(n.max_step_up) + "\n";
                out += "    max_step_down: " + fmt_f(n.max_step_down) + "\n";
                out += "    half_life: " + fmt_f(n.half_life_sec) + "\n";
                out += "    max_ankle_pitch: " + fmt_f(n.max_ankle_pitch_deg) + "\n";
                out += "    max_ankle_roll: " + fmt_f(n.max_ankle_roll_deg) + "\n";
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                break;
            case AnimGraphNodeKind::AimIK:
                out += "    chain: [";
                for (size_t i = 0; i < n.chain_bones.size(); ++i) {
                    if (i > 0u) out += ", ";
                    out += escape_quoted(n.chain_bones[i]);
                }
                out += "]\n";
                if (!n.bone_weights.empty()) {
                    out += "    bone_weights: [";
                    for (size_t i = 0; i < n.bone_weights.size(); ++i) {
                        if (i > 0u) out += ", ";
                        out += fmt_f(n.bone_weights[i]);
                    }
                    out += "]\n";
                }
                out += std::format("    target: [{}, {}, {}]\n",
                                   fmt_f(n.target_pos.x), fmt_f(n.target_pos.y), fmt_f(n.target_pos.z));
                out += std::format("    aim_axis: [{}, {}, {}]\n",
                                   fmt_f(n.aim_axis.x), fmt_f(n.aim_axis.y), fmt_f(n.aim_axis.z));
                out += std::format("    up_axis: [{}, {}, {}]\n",
                                   fmt_f(n.up_axis.x), fmt_f(n.up_axis.y), fmt_f(n.up_axis.z));
                out += "    max_yaw: " + fmt_f(n.max_yaw_deg) + "\n";
                out += "    max_pitch: " + fmt_f(n.max_pitch_deg) + "\n";
                out += "    deadzone: " + fmt_f(n.deadzone_deg) + "\n";
                out += "    half_life: " + fmt_f(n.half_life_sec) + "\n";
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                break;
            case AnimGraphNodeKind::HandIK:
                out += "    root_bone: " + escape_quoted(n.root_bone) + "\n";
                out += "    mid_bone: " + escape_quoted(n.mid_bone) + "\n";
                out += "    end_bone: " + escape_quoted(n.end_bone) + "\n";
                if (!n.clavicle_bone.empty()) out += "    clavicle_bone: " + escape_quoted(n.clavicle_bone) + "\n";
                out += std::format("    target: [{}, {}, {}]\n",
                                   fmt_f(n.target_pos.x), fmt_f(n.target_pos.y), fmt_f(n.target_pos.z));
                out += std::format("    target_rot: [{}, {}, {}, {}]\n",
                                   fmt_f(n.target_rot.x), fmt_f(n.target_rot.y),
                                   fmt_f(n.target_rot.z), fmt_f(n.target_rot.w));
                out += std::format("    pole: [{}, {}, {}]\n",
                                   fmt_f(n.pole_target.x), fmt_f(n.pole_target.y), fmt_f(n.pole_target.z));
                out += std::format("    align_wrist: {}\n", n.align_wrist_rotation ? "true" : "false");
                out += "    engage_blend: " + fmt_f(n.engage_blend_sec) + "\n";
                out += "    release_blend: " + fmt_f(n.release_blend_sec) + "\n";
                out += "    weight: " + fmt_f(n.weight) + "\n";
                if (!n.weight_param.empty()) out += "    weight_param: " + escape_quoted(n.weight_param) + "\n";
                break;
        }
        out += "  }\n";
    }

    if (!graph.links.empty()) {
        out += "\n";
        for (const AnimGraphLink& lk : graph.links) {
            out += std::format("  link {}.{} -> {}.{}\n",
                               lk.from_node, lk.from_pin, lk.to_node, lk.to_pin);
        }
    }

    if (!graph.transitions.empty()) {
        std::unordered_map<std::string, AnimGraphParamType> ptypes;
        for (const AnimGraphParam& p : graph.params) {
            ptypes[p.name] = p.type;
        }
        for (const AnimGraphTransition& tr : graph.transitions) {
            out += std::format("\n  transition {} -> {} {{\n", tr.from_state_node, tr.to_state_node);
            out += "    crossfade: " + fmt_f(tr.crossfade_sec) + "\n";
            out += std::format("    has_exit_time: {}\n", tr.has_exit_time ? "true" : "false");
            out += "    exit_time: " + fmt_f(tr.exit_time_norm) + "\n";
            for (const AnimGraphCondition& c : tr.conditions) {
                out += std::format("    when {} {}", escape_quoted(c.param_name), anim_compare_op_name(c.op));
                if (c.op != AnimGraphCompareOp::Trigger) {
                    const auto it = ptypes.find(c.param_name);
                    const AnimGraphParamType pt = (it != ptypes.end()) ? it->second : AnimGraphParamType::Float;
                    if (pt == AnimGraphParamType::Bool) {
                        out += c.bool_val ? " true" : " false";
                    } else if (pt == AnimGraphParamType::Int) {
                        out += std::format(" {}", c.int_val);
                    } else {
                        out += " " + fmt_f(c.float_val);
                    }
                }
                out += "\n";
            }
            out += "  }\n";
        }
    }

    out += "}\n";
    return out;
}

Status save_stanim(const std::filesystem::path& path, const AnimGraph& graph) {
    if (auto vst = validate_anim_graph(graph); !vst) {
        return vst;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed creating .stanim directory: " + ec.message()));
        }
    }
    const std::string text = format_stanim(graph);
    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), tmp_seq.fetch_add(1u, std::memory_order_relaxed));
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed creating temp .stanim file"));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing temp .stanim file"));
        }
    }
    auto rst = core::os_atomic_replace_file(tmp_path, path);
    if (!rst) {
        std::filesystem::remove(tmp_path, ec);
    }
    return rst;
}

// --- Lossless JSON roundtrip ---

scene::JsonValue anim_graph_to_json(const AnimGraph& graph) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("version", static_cast<double>(graph.version));
    root.set("name", graph.name);

    scene::JsonValue params_arr = scene::JsonValue::make_array();
    for (const AnimGraphParam& p : graph.params) {
        scene::JsonValue pj = scene::JsonValue::make_object();
        pj.set("name", p.name);
        pj.set("type", std::string(anim_param_type_name(p.type)));
        pj.set("float_val", static_cast<double>(p.float_val));
        pj.set("bool_val", p.bool_val);
        pj.set("int_val", static_cast<double>(p.int_val));
        params_arr.push_back(std::move(pj));
    }
    root.set("params", std::move(params_arr));

    scene::JsonValue nodes_arr = scene::JsonValue::make_array();
    for (const AnimGraphNode& n : graph.nodes) {
        scene::JsonValue nj = scene::JsonValue::make_object();
        nj.set("id", static_cast<double>(n.id));
        nj.set("kind", std::string(anim_node_kind_name(n.kind)));
        nj.set("name", n.name);
        nj.set("pos", to_json_f2(n.pos));
        nj.set("entry_state", n.entry_state);
        nj.set("clip_name", n.clip_name);
        nj.set("clip_index", static_cast<double>(n.clip_index));
        nj.set("speed", static_cast<double>(n.speed));
        nj.set("looping", n.looping);
        nj.set("param_x", n.param_x);
        nj.set("param_y", n.param_y);
        nj.set("event_weight_threshold", static_cast<double>(n.event_weight_threshold));

        scene::JsonValue s1 = scene::JsonValue::make_array();
        for (const AnimGraphSample1D& s : n.samples_1d) {
            scene::JsonValue sj = scene::JsonValue::make_object();
            sj.set("position", static_cast<double>(s.position));
            sj.set("clip_name", s.clip_name);
            sj.set("clip_index", static_cast<double>(s.clip_index));
            sj.set("speed", static_cast<double>(s.speed));
            s1.push_back(std::move(sj));
        }
        nj.set("samples_1d", std::move(s1));

        scene::JsonValue s2 = scene::JsonValue::make_array();
        for (const AnimGraphSample2D& s : n.samples_2d) {
            scene::JsonValue sj = scene::JsonValue::make_object();
            sj.set("position", to_json_f2(s.position));
            sj.set("clip_name", s.clip_name);
            sj.set("clip_index", static_cast<double>(s.clip_index));
            sj.set("speed", static_cast<double>(s.speed));
            s2.push_back(std::move(sj));
        }
        nj.set("samples_2d", std::move(s2));

        nj.set("weight", static_cast<double>(n.weight));
        nj.set("weight_param", n.weight_param);
        nj.set("mask_root_bone", n.mask_root_bone);
        nj.set("ref_clip_name", n.ref_clip_name);
        nj.set("ref_clip_index", static_cast<double>(n.ref_clip_index));
        nj.set("root_bone", n.root_bone);
        nj.set("mid_bone", n.mid_bone);
        nj.set("end_bone", n.end_bone);
        nj.set("target_pos", to_json_f3(n.target_pos));
        nj.set("pole_target", to_json_f3(n.pole_target));
        nj.set("use_pole_target", n.use_pole_target);
        nj.set("max_extension_ratio", static_cast<double>(n.max_extension_ratio));

        scene::JsonValue cb = scene::JsonValue::make_array();
        for (const std::string& b : n.chain_bones) cb.push_back(b);
        nj.set("chain_bones", std::move(cb));

        scene::JsonValue ca = scene::JsonValue::make_array();
        for (float a : n.max_cone_angles_deg) ca.push_back(static_cast<double>(a));
        nj.set("max_cone_angles_deg", std::move(ca));

        nj.set("default_max_cone_angle_deg", static_cast<double>(n.default_max_cone_angle_deg));
        nj.set("tolerance", static_cast<double>(n.tolerance));
        nj.set("max_iterations", static_cast<double>(n.max_iterations));

        scene::JsonValue evs = scene::JsonValue::make_array();
        for (const AnimGraphEventDef& ev : n.events) {
            scene::JsonValue ej = scene::JsonValue::make_object();
            ej.set("clip_name", ev.clip_name);
            ej.set("clip_index", static_cast<double>(ev.clip_index));
            ej.set("time", static_cast<double>(ev.time));
            ej.set("normalized", ev.normalized);
            ej.set("name", ev.name);
            ej.set("param", static_cast<double>(ev.param));
            evs.push_back(std::move(ej));
        }
        nj.set("events", std::move(evs));

        nj.set("extract_xz", n.extract_xz);
        nj.set("extract_y", n.extract_y);
        nj.set("extract_yaw", n.extract_yaw);
        nj.set("zero_extracted_in_pose", n.zero_extracted_in_pose);

        if (n.kind == AnimGraphNodeKind::MotionMatch) {
            scene::JsonValue mcs = scene::JsonValue::make_array();
            for (const AnimGraphMotionClipDef& mc : n.motion_clips) {
                scene::JsonValue mj = scene::JsonValue::make_object();
                mj.set("clip_name", mc.clip_name);
                mj.set("clip_index", static_cast<double>(mc.clip_index));
                mj.set("tag_mask", static_cast<double>(mc.tag_mask));
                mj.set("looping", mc.looping);
                mj.set("synthetic_root_velocity", to_json_f3(mc.synthetic_root_velocity));
                mj.set("synthetic_yaw_rate_rad", static_cast<double>(mc.synthetic_yaw_rate_rad));
                mcs.push_back(std::move(mj));
            }
            nj.set("motion_clips", std::move(mcs));
            nj.set("sample_rate_hz", static_cast<double>(n.sample_rate_hz));
            nj.set("search_interval_sec", static_cast<double>(n.search_interval_sec));
            nj.set("continue_cost_bias", static_cast<double>(n.continue_cost_bias));
            scene::JsonValue mw = scene::JsonValue::make_array();
            mw.push_back(static_cast<double>(n.motion_weights.trajectory_pos_w));
            mw.push_back(static_cast<double>(n.motion_weights.trajectory_dir_w));
            mw.push_back(static_cast<double>(n.motion_weights.pose_pos_w));
            mw.push_back(static_cast<double>(n.motion_weights.pose_vel_w));
            mw.push_back(static_cast<double>(n.motion_weights.hip_vel_w));
            nj.set("motion_weights", std::move(mw));
            nj.set("foot_lock_enabled", n.foot_lock_enabled);
            nj.set("foot_unlock_blend_sec", static_cast<double>(n.foot_unlock_blend_sec));
            nj.set("hips_bone", n.hips_bone);
            nj.set("left_foot_bone", n.left_foot_bone);
            nj.set("right_foot_bone", n.right_foot_bone);
        } else if (n.kind == AnimGraphNodeKind::Inertialize) {
            nj.set("half_life_sec", static_cast<double>(n.half_life_sec));
            nj.set("inertialize_quintic", n.inertialize_quintic);
        } else if (n.kind == AnimGraphNodeKind::FootPlacementIK) {
            nj.set("pelvis_bone", n.pelvis_bone);
            nj.set("left_hip_bone", n.left_hip_bone);
            nj.set("left_knee_bone", n.left_knee_bone);
            nj.set("left_foot_bone", n.left_foot_bone);
            nj.set("right_hip_bone", n.right_hip_bone);
            nj.set("right_knee_bone", n.right_knee_bone);
            nj.set("right_foot_bone", n.right_foot_bone);
            nj.set("foot_height_offset", static_cast<double>(n.foot_height_offset));
            nj.set("max_step_up", static_cast<double>(n.max_step_up));
            nj.set("max_step_down", static_cast<double>(n.max_step_down));
            nj.set("half_life_sec", static_cast<double>(n.half_life_sec));
            nj.set("max_ankle_pitch_deg", static_cast<double>(n.max_ankle_pitch_deg));
            nj.set("max_ankle_roll_deg", static_cast<double>(n.max_ankle_roll_deg));
        } else if (n.kind == AnimGraphNodeKind::AimIK) {
            scene::JsonValue bwa = scene::JsonValue::make_array();
            for (float bw : n.bone_weights) bwa.push_back(static_cast<double>(bw));
            nj.set("bone_weights", std::move(bwa));
            nj.set("aim_axis", to_json_f3(n.aim_axis));
            nj.set("up_axis", to_json_f3(n.up_axis));
            nj.set("max_yaw_deg", static_cast<double>(n.max_yaw_deg));
            nj.set("max_pitch_deg", static_cast<double>(n.max_pitch_deg));
            nj.set("deadzone_deg", static_cast<double>(n.deadzone_deg));
            nj.set("half_life_sec", static_cast<double>(n.half_life_sec));
        } else if (n.kind == AnimGraphNodeKind::HandIK) {
            nj.set("clavicle_bone", n.clavicle_bone);
            nj.set("target_rot", to_json_quat(n.target_rot));
            nj.set("align_wrist_rotation", n.align_wrist_rotation);
            nj.set("engage_blend_sec", static_cast<double>(n.engage_blend_sec));
            nj.set("release_blend_sec", static_cast<double>(n.release_blend_sec));
        }
        nodes_arr.push_back(std::move(nj));
    }
    root.set("nodes", std::move(nodes_arr));

    scene::JsonValue links_arr = scene::JsonValue::make_array();
    for (const AnimGraphLink& lk : graph.links) {
        scene::JsonValue lj = scene::JsonValue::make_object();
        lj.set("from_node", static_cast<double>(lk.from_node));
        lj.set("from_pin", lk.from_pin);
        lj.set("to_node", static_cast<double>(lk.to_node));
        lj.set("to_pin", lk.to_pin);
        links_arr.push_back(std::move(lj));
    }
    root.set("links", std::move(links_arr));

    scene::JsonValue trs_arr = scene::JsonValue::make_array();
    for (const AnimGraphTransition& tr : graph.transitions) {
        scene::JsonValue tj = scene::JsonValue::make_object();
        tj.set("from_state_node", static_cast<double>(tr.from_state_node));
        tj.set("to_state_node", static_cast<double>(tr.to_state_node));
        tj.set("crossfade_sec", static_cast<double>(tr.crossfade_sec));
        tj.set("has_exit_time", tr.has_exit_time);
        tj.set("exit_time_norm", static_cast<double>(tr.exit_time_norm));

        scene::JsonValue conds = scene::JsonValue::make_array();
        for (const AnimGraphCondition& c : tr.conditions) {
            scene::JsonValue cj = scene::JsonValue::make_object();
            cj.set("param_name", c.param_name);
            cj.set("op", std::string(anim_compare_op_name(c.op)));
            cj.set("float_val", static_cast<double>(c.float_val));
            cj.set("int_val", static_cast<double>(c.int_val));
            cj.set("bool_val", c.bool_val);
            conds.push_back(std::move(cj));
        }
        tj.set("conditions", std::move(conds));
        trs_arr.push_back(std::move(tj));
    }
    root.set("transitions", std::move(trs_arr));
    return root;
}

Result<AnimGraph> anim_graph_from_json(const scene::JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "AnimGraph JSON must be an object"));
    }
    AnimGraph g{};
    if (const auto* v = json.find("version"); v && !try_json_u32(v, g.version)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid AnimGraph JSON version"));
    }
    if (const auto* nm = json.find("name"); nm && nm->is_string()) {
        g.name = nm->string_val;
    } else {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing AnimGraph JSON name"));
    }

    if (const auto* pj = json.find("params")) {
        if (!pj->is_array() || pj->array_val.size() > kMaxAnimGraphParams) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid AnimGraph JSON params"));
        }
        g.params.reserve(pj->array_val.size());
        for (const scene::JsonValue& entry : pj->array_val) {
            if (!entry.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Param must be object"));
            AnimGraphParam p{};
            const auto* pn = entry.find("name");
            const auto* pt = entry.find("type");
            if (!pn || !pn->is_string() || !pt || !pt->is_string() || !parse_anim_param_type(pt->string_val, p.type)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid AnimGraphParam JSON"));
            }
            p.name = pn->string_val;
            if (const auto* f = entry.find("float_val"); f && !try_json_f32(f, p.float_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid param float_val"));
            if (const auto* b = entry.find("bool_val"); b && b->is_bool()) p.bool_val = b->bool_val;
            if (const auto* iv = entry.find("int_val"); iv && !try_json_i32(iv, p.int_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid param int_val"));
            g.params.push_back(std::move(p));
        }
    }

    const auto* nodes_j = json.find("nodes");
    if (!nodes_j || !nodes_j->is_array() || nodes_j->array_val.size() > kMaxAnimGraphNodes) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid AnimGraph JSON nodes"));
    }
    g.nodes.reserve(nodes_j->array_val.size());
    for (const scene::JsonValue& nj : nodes_j->array_val) {
        if (!nj.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Node must be object"));
        AnimGraphNode n{};
        if (!try_json_u32(nj.find("id"), n.id)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid node id"));
        const auto* kj = nj.find("kind");
        const auto* nnj = nj.find("name");
        if (!kj || !kj->is_string() || !parse_anim_node_kind(kj->string_val, n.kind) || !nnj || !nnj->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid node kind or name"));
        }
        n.name = nnj->string_val;
        if (const auto* p = nj.find("pos"); p && !try_json_f2(p, n.pos)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid node pos"));
        if (const auto* b = nj.find("entry_state"); b && b->is_bool()) n.entry_state = b->bool_val;
        if (const auto* s = nj.find("clip_name"); s && s->is_string()) n.clip_name = s->string_val;
        if (const auto* u = nj.find("clip_index"); u && !try_json_u32(u, n.clip_index)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid clip_index"));
        if (const auto* f = nj.find("speed"); f && !try_json_f32(f, n.speed)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid speed"));
        if (const auto* b = nj.find("looping"); b && b->is_bool()) n.looping = b->bool_val;
        if (const auto* s = nj.find("param_x"); s && s->is_string()) n.param_x = s->string_val;
        if (const auto* s = nj.find("param_y"); s && s->is_string()) n.param_y = s->string_val;
        if (const auto* f = nj.find("event_weight_threshold"); f && !try_json_f32(f, n.event_weight_threshold)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid event_weight_threshold"));

        if (const auto* s1 = nj.find("samples_1d")) {
            if (!s1->is_array() || s1->array_val.size() > kMaxAnimGraphSamples) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid samples_1d"));
            for (const scene::JsonValue& sj : s1->array_val) {
                if (!sj.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample1d"));
                AnimGraphSample1D s{};
                if (!try_json_f32(sj.find("position"), s.position)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample1d pos"));
                if (const auto* cn = sj.find("clip_name"); cn && cn->is_string()) s.clip_name = cn->string_val;
                if (const auto* ci = sj.find("clip_index"); ci && !try_json_u32(ci, s.clip_index)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample1d clip_index"));
                if (const auto* sp = sj.find("speed"); sp && !try_json_f32(sp, s.speed)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample1d speed"));
                n.samples_1d.push_back(std::move(s));
            }
        }
        if (const auto* s2 = nj.find("samples_2d")) {
            if (!s2->is_array() || s2->array_val.size() > kMaxAnimGraphSamples) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid samples_2d"));
            for (const scene::JsonValue& sj : s2->array_val) {
                if (!sj.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample2d"));
                AnimGraphSample2D s{};
                if (!try_json_f2(sj.find("position"), s.position)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample2d pos"));
                if (const auto* cn = sj.find("clip_name"); cn && cn->is_string()) s.clip_name = cn->string_val;
                if (const auto* ci = sj.find("clip_index"); ci && !try_json_u32(ci, s.clip_index)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample2d clip_index"));
                if (const auto* sp = sj.find("speed"); sp && !try_json_f32(sp, s.speed)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample2d speed"));
                n.samples_2d.push_back(std::move(s));
            }
        }
        if (const auto* f = nj.find("weight"); f && !try_json_f32(f, n.weight)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid weight"));
        if (const auto* s = nj.find("weight_param"); s && s->is_string()) n.weight_param = s->string_val;
        if (const auto* s = nj.find("mask_root_bone"); s && s->is_string()) n.mask_root_bone = s->string_val;
        if (const auto* s = nj.find("ref_clip_name"); s && s->is_string()) n.ref_clip_name = s->string_val;
        if (const auto* u = nj.find("ref_clip_index"); u && !try_json_u32(u, n.ref_clip_index)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid ref_clip_index"));
        if (const auto* s = nj.find("root_bone"); s && s->is_string()) n.root_bone = s->string_val;
        if (const auto* s = nj.find("mid_bone"); s && s->is_string()) n.mid_bone = s->string_val;
        if (const auto* s = nj.find("end_bone"); s && s->is_string()) n.end_bone = s->string_val;
        if (const auto* v = nj.find("target_pos"); v && !try_json_f3(v, n.target_pos)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid target_pos"));
        if (const auto* v = nj.find("pole_target"); v && !try_json_f3(v, n.pole_target)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid pole_target"));
        if (const auto* b = nj.find("use_pole_target"); b && b->is_bool()) n.use_pole_target = b->bool_val;
        if (const auto* f = nj.find("max_extension_ratio"); f && !try_json_f32(f, n.max_extension_ratio)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_extension_ratio"));

        if (const auto* cb = nj.find("chain_bones")) {
            if (!cb->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid chain_bones"));
            for (const scene::JsonValue& item : cb->array_val) {
                if (!item.is_string()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid chain bone name"));
                n.chain_bones.push_back(item.string_val);
            }
        }
        if (const auto* ca = nj.find("max_cone_angles_deg")) {
            if (!ca->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_cone_angles_deg"));
            for (const scene::JsonValue& item : ca->array_val) {
                float ang = 0.0f;
                if (!try_json_f32(&item, ang)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid cone angle"));
                n.max_cone_angles_deg.push_back(ang);
            }
        }
        if (const auto* f = nj.find("default_max_cone_angle_deg"); f && !try_json_f32(f, n.default_max_cone_angle_deg)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid default_max_cone_angle_deg"));
        if (const auto* f = nj.find("tolerance"); f && !try_json_f32(f, n.tolerance)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid tolerance"));
        if (const auto* u = nj.find("max_iterations"); u && !try_json_u32(u, n.max_iterations)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_iterations"));

        if (const auto* evs = nj.find("events")) {
            if (!evs->is_array() || evs->array_val.size() > kMaxAnimGraphEventsPerNode) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid events"));
            for (const scene::JsonValue& ej : evs->array_val) {
                if (!ej.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid event entry"));
                AnimGraphEventDef ev{};
                if (const auto* cn = ej.find("clip_name"); cn && cn->is_string()) ev.clip_name = cn->string_val;
                if (const auto* ci = ej.find("clip_index"); ci && !try_json_u32(ci, ev.clip_index)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid event clip_index"));
                if (!try_json_f32(ej.find("time"), ev.time)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid event time"));
                if (const auto* nr = ej.find("normalized"); nr && nr->is_bool()) ev.normalized = nr->bool_val;
                const auto* en = ej.find("name");
                if (!en || !en->is_string()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid event name"));
                ev.name = en->string_val;
                if (const auto* ep = ej.find("param"); ep && !try_json_f32(ep, ev.param)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid event param"));
                n.events.push_back(std::move(ev));
            }
        }
        if (const auto* b = nj.find("extract_xz"); b && b->is_bool()) n.extract_xz = b->bool_val;
        if (const auto* b = nj.find("extract_y"); b && b->is_bool()) n.extract_y = b->bool_val;
        if (const auto* b = nj.find("extract_yaw"); b && b->is_bool()) n.extract_yaw = b->bool_val;
        if (const auto* b = nj.find("zero_extracted_in_pose"); b && b->is_bool()) n.zero_extracted_in_pose = b->bool_val;

        if (const auto* mcs = nj.find("motion_clips")) {
            if (!mcs->is_array() || mcs->array_val.size() > kMaxAnimGraphSamples) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid motion_clips"));
            }
            for (const scene::JsonValue& mj : mcs->array_val) {
                if (!mj.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid motion_clip entry"));
                AnimGraphMotionClipDef mc{};
                if (const auto* cn = mj.find("clip_name"); cn && cn->is_string()) mc.clip_name = cn->string_val;
                if (const auto* ci = mj.find("clip_index"); ci && !try_json_u32(ci, mc.clip_index)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid motion_clip clip_index"));
                if (const auto* tm = mj.find("tag_mask"); tm && !try_json_u32(tm, mc.tag_mask)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid motion_clip tag_mask"));
                if (const auto* lp = mj.find("looping"); lp && lp->is_bool()) mc.looping = lp->bool_val;
                if (const auto* sv = mj.find("synthetic_root_velocity"); sv && !try_json_f3(sv, mc.synthetic_root_velocity)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid synthetic_root_velocity"));
                if (const auto* yr = mj.find("synthetic_yaw_rate_rad"); yr && !try_json_f32(yr, mc.synthetic_yaw_rate_rad)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid synthetic_yaw_rate_rad"));
                n.motion_clips.push_back(std::move(mc));
            }
        }
        if (const auto* f = nj.find("sample_rate_hz"); f && !try_json_f32(f, n.sample_rate_hz)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sample_rate_hz"));
        if (const auto* f = nj.find("search_interval_sec"); f && !try_json_f32(f, n.search_interval_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid search_interval_sec"));
        if (const auto* f = nj.find("continue_cost_bias"); f && !try_json_f32(f, n.continue_cost_bias)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid continue_cost_bias"));
        if (const auto* mw = nj.find("motion_weights")) {
            if (!mw->is_array() || mw->array_val.size() != 5u) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid motion_weights"));
            if (!try_json_f32(&mw->array_val[0], n.motion_weights.trajectory_pos_w) ||
                !try_json_f32(&mw->array_val[1], n.motion_weights.trajectory_dir_w) ||
                !try_json_f32(&mw->array_val[2], n.motion_weights.pose_pos_w) ||
                !try_json_f32(&mw->array_val[3], n.motion_weights.pose_vel_w) ||
                !try_json_f32(&mw->array_val[4], n.motion_weights.hip_vel_w)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid motion_weights value"));
            }
        }
        if (const auto* b = nj.find("foot_lock_enabled"); b && b->is_bool()) n.foot_lock_enabled = b->bool_val;
        if (const auto* f = nj.find("foot_unlock_blend_sec"); f && !try_json_f32(f, n.foot_unlock_blend_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid foot_unlock_blend_sec"));
        if (const auto* s = nj.find("hips_bone"); s && s->is_string()) n.hips_bone = s->string_val;
        if (const auto* s = nj.find("left_foot_bone"); s && s->is_string()) n.left_foot_bone = s->string_val;
        if (const auto* s = nj.find("right_foot_bone"); s && s->is_string()) n.right_foot_bone = s->string_val;
        if (const auto* f = nj.find("half_life_sec"); f && !try_json_f32(f, n.half_life_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid half_life_sec"));
        if (const auto* b = nj.find("inertialize_quintic"); b && b->is_bool()) n.inertialize_quintic = b->bool_val;
        if (const auto* s = nj.find("pelvis_bone"); s && s->is_string()) n.pelvis_bone = s->string_val;
        if (const auto* s = nj.find("left_hip_bone"); s && s->is_string()) n.left_hip_bone = s->string_val;
        if (const auto* s = nj.find("left_knee_bone"); s && s->is_string()) n.left_knee_bone = s->string_val;
        if (const auto* s = nj.find("right_hip_bone"); s && s->is_string()) n.right_hip_bone = s->string_val;
        if (const auto* s = nj.find("right_knee_bone"); s && s->is_string()) n.right_knee_bone = s->string_val;
        if (const auto* f = nj.find("foot_height_offset"); f && !try_json_f32(f, n.foot_height_offset)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid foot_height_offset"));
        if (const auto* f = nj.find("max_step_up"); f && !try_json_f32(f, n.max_step_up)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_step_up"));
        if (const auto* f = nj.find("max_step_down"); f && !try_json_f32(f, n.max_step_down)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_step_down"));
        if (const auto* f = nj.find("max_ankle_pitch_deg"); f && !try_json_f32(f, n.max_ankle_pitch_deg)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_ankle_pitch_deg"));
        if (const auto* f = nj.find("max_ankle_roll_deg"); f && !try_json_f32(f, n.max_ankle_roll_deg)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_ankle_roll_deg"));
        if (const auto* bwa = nj.find("bone_weights")) {
            if (!bwa->is_array() || bwa->array_val.size() > kMaxSkeletonJoints) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid bone_weights"));
            }
            n.bone_weights.reserve(bwa->array_val.size());
            for (const scene::JsonValue& item : bwa->array_val) {
                float bw = 0.0f;
                if (!try_json_f32(&item, bw)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid bone_weight"));
                n.bone_weights.push_back(bw);
            }
        }
        if (const auto* v = nj.find("aim_axis"); v && !try_json_f3(v, n.aim_axis)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid aim_axis"));
        if (const auto* v = nj.find("up_axis"); v && !try_json_f3(v, n.up_axis)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid up_axis"));
        if (const auto* f = nj.find("max_yaw_deg"); f && !try_json_f32(f, n.max_yaw_deg)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_yaw_deg"));
        if (const auto* f = nj.find("max_pitch_deg"); f && !try_json_f32(f, n.max_pitch_deg)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid max_pitch_deg"));
        if (const auto* f = nj.find("deadzone_deg"); f && !try_json_f32(f, n.deadzone_deg)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid deadzone_deg"));
        if (const auto* s = nj.find("clavicle_bone"); s && s->is_string()) n.clavicle_bone = s->string_val;
        if (const auto* q = nj.find("target_rot"); q && !try_json_quat(q, n.target_rot)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid target_rot"));
        if (const auto* b = nj.find("align_wrist_rotation"); b && b->is_bool()) n.align_wrist_rotation = b->bool_val;
        if (const auto* f = nj.find("engage_blend_sec"); f && !try_json_f32(f, n.engage_blend_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid engage_blend_sec"));
        if (const auto* f = nj.find("release_blend_sec"); f && !try_json_f32(f, n.release_blend_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid release_blend_sec"));
        g.nodes.push_back(std::move(n));
    }

    if (const auto* lj = json.find("links")) {
        if (!lj->is_array() || lj->array_val.size() > kMaxAnimGraphLinks) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid AnimGraph JSON links"));
        }
        g.links.reserve(lj->array_val.size());
        for (const scene::JsonValue& entry : lj->array_val) {
            if (!entry.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Link must be object"));
            AnimGraphLink lk{};
            if (!try_json_u32(entry.find("from_node"), lk.from_node) ||
                !try_json_u32(entry.find("to_node"), lk.to_node)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid link node id"));
            }
            const auto* fp = entry.find("from_pin");
            const auto* tp = entry.find("to_pin");
            if (!fp || !fp->is_string() || !tp || !tp->is_string()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid link pin name"));
            }
            lk.from_pin = fp->string_val;
            lk.to_pin = tp->string_val;
            g.links.push_back(std::move(lk));
        }
    }

    if (const auto* tj = json.find("transitions")) {
        if (!tj->is_array() || tj->array_val.size() > kMaxAnimGraphTransitions) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid AnimGraph JSON transitions"));
        }
        g.transitions.reserve(tj->array_val.size());
        for (const scene::JsonValue& entry : tj->array_val) {
            if (!entry.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Transition must be object"));
            AnimGraphTransition tr{};
            if (!try_json_u32(entry.find("from_state_node"), tr.from_state_node) ||
                !try_json_u32(entry.find("to_state_node"), tr.to_state_node)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid transition state id"));
            }
            if (const auto* cf = entry.find("crossfade_sec"); cf && !try_json_f32(cf, tr.crossfade_sec)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid crossfade_sec"));
            if (const auto* he = entry.find("has_exit_time"); he && he->is_bool()) tr.has_exit_time = he->bool_val;
            if (const auto* et = entry.find("exit_time_norm"); et && !try_json_f32(et, tr.exit_time_norm)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid exit_time_norm"));
            if (const auto* cj = entry.find("conditions")) {
                if (!cj->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid transition conditions"));
                for (const scene::JsonValue& c_entry : cj->array_val) {
                    if (!c_entry.is_object()) return std::unexpected(make_error(ErrorCode::ParseError, "Condition must be object"));
                    AnimGraphCondition c{};
                    const auto* pn = c_entry.find("param_name");
                    const auto* op = c_entry.find("op");
                    if (!pn || !pn->is_string() || !op || !op->is_string() || !parse_anim_compare_op(op->string_val, c.op)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid condition"));
                    }
                    c.param_name = pn->string_val;
                    if (const auto* fv = c_entry.find("float_val"); fv && !try_json_f32(fv, c.float_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid cond float_val"));
                    if (const auto* iv = c_entry.find("int_val"); iv && !try_json_i32(iv, c.int_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid cond int_val"));
                    if (const auto* bv = c_entry.find("bool_val"); bv && bv->is_bool()) c.bool_val = bv->bool_val;
                    tr.conditions.push_back(std::move(c));
                }
            }
            g.transitions.push_back(std::move(tr));
        }
    }

    if (auto vst = validate_anim_graph(g); !vst) {
        return std::unexpected(vst.error());
    }
    return g;
}

// --- Validation, cycle detection, topological sort, canonical hash ---

Status validate_anim_graph(const AnimGraph& graph) {
    auto res = analyze_and_validate_anim(graph);
    if (!res) return std::unexpected(res.error());
    return {};
}

bool would_create_anim_cycle(const AnimGraph& graph,
                             uint32_t from_node,
                             uint32_t to_node) noexcept {
    if (from_node == 0u || to_node == 0u || from_node == to_node) {
        return true;
    }
    std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
    for (const AnimGraphLink& lk : graph.links) {
        adj[lk.from_node].push_back(lk.to_node);
    }
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> stack;
    stack.push_back(to_node);
    while (!stack.empty()) {
        const uint32_t cur = stack.back();
        stack.pop_back();
        if (cur == from_node) return true;
        if (!visited.insert(cur).second) continue;
        if (auto it = adj.find(cur); it != adj.end()) {
            for (uint32_t nxt : it->second) {
                if (!visited.contains(nxt)) {
                    stack.push_back(nxt);
                }
            }
        }
    }
    return false;
}

Result<std::vector<uint32_t>> topological_sort_anim_graph(const AnimGraph& graph) {
    auto res = analyze_and_validate_anim(graph);
    if (!res) return std::unexpected(res.error());
    return std::move(res->topo_order);
}

uint64_t compute_anim_graph_hash(const AnimGraph& graph) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, graph.version);
    h = hash_str(h, graph.name);

    std::vector<size_t> pidx(graph.params.size());
    for (size_t i = 0; i < pidx.size(); ++i) pidx[i] = i;
    std::sort(pidx.begin(), pidx.end(), [&](size_t a, size_t b) {
        return graph.params[a].name < graph.params[b].name;
    });
    for (size_t i : pidx) {
        const AnimGraphParam& p = graph.params[i];
        h = hash_str(h, p.name);
        h = hash_u64(h, static_cast<uint64_t>(p.type));
        h = hash_f32(h, p.float_val);
        h = hash_u64(h, p.bool_val ? 1u : 0u);
        h = hash_i32(h, p.int_val);
    }

    std::vector<size_t> nidx(graph.nodes.size());
    for (size_t i = 0; i < nidx.size(); ++i) nidx[i] = i;
    std::sort(nidx.begin(), nidx.end(), [&](size_t a, size_t b) {
        return graph.nodes[a].id < graph.nodes[b].id;
    });
    for (size_t i : nidx) {
        const AnimGraphNode& n = graph.nodes[i];
        h = hash_u64(h, n.id);
        h = hash_u64(h, static_cast<uint64_t>(n.kind));
        h = hash_str(h, n.name);
        h = hash_u64(h, n.entry_state ? 1u : 0u);
        h = hash_str(h, n.clip_name);
        h = hash_u64(h, n.clip_index);
        h = hash_f32(h, n.speed);
        h = hash_u64(h, n.looping ? 1u : 0u);
        h = hash_str(h, n.param_x);
        h = hash_str(h, n.param_y);
        h = hash_f32(h, n.event_weight_threshold);
        for (const AnimGraphSample1D& s : n.samples_1d) {
            h = hash_f32(h, s.position);
            h = hash_str(h, s.clip_name);
            h = hash_u64(h, s.clip_index);
            h = hash_f32(h, s.speed);
        }
        for (const AnimGraphSample2D& s : n.samples_2d) {
            h = hash_f32(h, s.position.x);
            h = hash_f32(h, s.position.y);
            h = hash_str(h, s.clip_name);
            h = hash_u64(h, s.clip_index);
            h = hash_f32(h, s.speed);
        }
        h = hash_f32(h, n.weight);
        h = hash_str(h, n.weight_param);
        h = hash_str(h, n.mask_root_bone);
        h = hash_str(h, n.ref_clip_name);
        h = hash_u64(h, n.ref_clip_index);
        h = hash_str(h, n.root_bone);
        h = hash_str(h, n.mid_bone);
        h = hash_str(h, n.end_bone);
        h = hash_f32(h, n.target_pos.x);
        h = hash_f32(h, n.target_pos.y);
        h = hash_f32(h, n.target_pos.z);
        h = hash_f32(h, n.pole_target.x);
        h = hash_f32(h, n.pole_target.y);
        h = hash_f32(h, n.pole_target.z);
        h = hash_u64(h, n.use_pole_target ? 1u : 0u);
        h = hash_f32(h, n.max_extension_ratio);
        for (const std::string& b : n.chain_bones) h = hash_str(h, b);
        for (float a : n.max_cone_angles_deg) h = hash_f32(h, a);
        h = hash_f32(h, n.default_max_cone_angle_deg);
        h = hash_f32(h, n.tolerance);
        h = hash_u64(h, n.max_iterations);
        for (const AnimGraphEventDef& ev : n.events) {
            h = hash_str(h, ev.clip_name);
            h = hash_u64(h, ev.clip_index);
            h = hash_f32(h, ev.time);
            h = hash_u64(h, ev.normalized ? 1u : 0u);
            h = hash_str(h, ev.name);
            h = hash_f32(h, ev.param);
        }
        h = hash_u64(h, n.extract_xz ? 1u : 0u);
        h = hash_u64(h, n.extract_y ? 1u : 0u);
        h = hash_u64(h, n.extract_yaw ? 1u : 0u);
        h = hash_u64(h, n.zero_extracted_in_pose ? 1u : 0u);
        if (n.kind == AnimGraphNodeKind::MotionMatch) {
            h = hash_f32(h, n.sample_rate_hz);
            h = hash_f32(h, n.search_interval_sec);
            h = hash_f32(h, n.continue_cost_bias);
            h = hash_f32(h, n.motion_weights.trajectory_pos_w);
            h = hash_f32(h, n.motion_weights.trajectory_dir_w);
            h = hash_f32(h, n.motion_weights.pose_pos_w);
            h = hash_f32(h, n.motion_weights.pose_vel_w);
            h = hash_f32(h, n.motion_weights.hip_vel_w);
            h = hash_u64(h, n.foot_lock_enabled ? 1u : 0u);
            h = hash_f32(h, n.foot_unlock_blend_sec);
            h = hash_str(h, n.hips_bone);
            h = hash_str(h, n.left_foot_bone);
            h = hash_str(h, n.right_foot_bone);
            for (const AnimGraphMotionClipDef& mc : n.motion_clips) {
                h = hash_str(h, mc.clip_name);
                h = hash_u64(h, mc.clip_index);
                h = hash_u64(h, mc.tag_mask);
                h = hash_u64(h, mc.looping ? 1u : 0u);
                h = hash_f32(h, mc.synthetic_root_velocity.x);
                h = hash_f32(h, mc.synthetic_root_velocity.y);
                h = hash_f32(h, mc.synthetic_root_velocity.z);
                h = hash_f32(h, mc.synthetic_yaw_rate_rad);
            }
        } else if (n.kind == AnimGraphNodeKind::Inertialize) {
            h = hash_f32(h, n.half_life_sec);
            h = hash_u64(h, n.inertialize_quintic ? 1u : 0u);
        } else if (n.kind == AnimGraphNodeKind::FootPlacementIK) {
            h = hash_str(h, n.pelvis_bone);
            h = hash_str(h, n.left_hip_bone);
            h = hash_str(h, n.left_knee_bone);
            h = hash_str(h, n.left_foot_bone);
            h = hash_str(h, n.right_hip_bone);
            h = hash_str(h, n.right_knee_bone);
            h = hash_str(h, n.right_foot_bone);
            h = hash_f32(h, n.foot_height_offset);
            h = hash_f32(h, n.max_step_up);
            h = hash_f32(h, n.max_step_down);
            h = hash_f32(h, n.half_life_sec);
            h = hash_f32(h, n.max_ankle_pitch_deg);
            h = hash_f32(h, n.max_ankle_roll_deg);
        } else if (n.kind == AnimGraphNodeKind::AimIK) {
            for (float bw : n.bone_weights) h = hash_f32(h, bw);
            h = hash_f32(h, n.aim_axis.x);
            h = hash_f32(h, n.aim_axis.y);
            h = hash_f32(h, n.aim_axis.z);
            h = hash_f32(h, n.up_axis.x);
            h = hash_f32(h, n.up_axis.y);
            h = hash_f32(h, n.up_axis.z);
            h = hash_f32(h, n.max_yaw_deg);
            h = hash_f32(h, n.max_pitch_deg);
            h = hash_f32(h, n.deadzone_deg);
            h = hash_f32(h, n.half_life_sec);
        } else if (n.kind == AnimGraphNodeKind::HandIK) {
            h = hash_str(h, n.clavicle_bone);
            h = hash_f32(h, n.target_rot.x);
            h = hash_f32(h, n.target_rot.y);
            h = hash_f32(h, n.target_rot.z);
            h = hash_f32(h, n.target_rot.w);
            h = hash_u64(h, n.align_wrist_rotation ? 1u : 0u);
            h = hash_f32(h, n.engage_blend_sec);
            h = hash_f32(h, n.release_blend_sec);
        }
    }

    std::vector<size_t> lidx(graph.links.size());
    for (size_t i = 0; i < lidx.size(); ++i) lidx[i] = i;
    std::sort(lidx.begin(), lidx.end(), [&](size_t a, size_t b) {
        const AnimGraphLink& la = graph.links[a];
        const AnimGraphLink& lb = graph.links[b];
        if (la.to_node != lb.to_node) return la.to_node < lb.to_node;
        if (la.to_pin != lb.to_pin) return la.to_pin < lb.to_pin;
        if (la.from_node != lb.from_node) return la.from_node < lb.from_node;
        return la.from_pin < lb.from_pin;
    });
    for (size_t i : lidx) {
        const AnimGraphLink& lk = graph.links[i];
        h = hash_u64(h, lk.from_node);
        h = hash_str(h, lk.from_pin);
        h = hash_u64(h, lk.to_node);
        h = hash_str(h, lk.to_pin);
    }

    for (const AnimGraphTransition& tr : graph.transitions) {
        h = hash_u64(h, tr.from_state_node);
        h = hash_u64(h, tr.to_state_node);
        h = hash_f32(h, tr.crossfade_sec);
        h = hash_u64(h, tr.has_exit_time ? 1u : 0u);
        h = hash_f32(h, tr.exit_time_norm);
        for (const AnimGraphCondition& c : tr.conditions) {
            h = hash_str(h, c.param_name);
            h = hash_u64(h, static_cast<uint64_t>(c.op));
            h = hash_f32(h, c.float_val);
            h = hash_i32(h, c.int_val);
            h = hash_u64(h, c.bool_val ? 1u : 0u);
        }
    }
    return (h == 0u) ? 1u : h;
}

// --- Pure-CPU Compiler -> Rank 12 AnimationStateMachine, BlendSpaces, IK, Layers, RootMotion, Events ---

Result<CompiledAnimGraph> compile_anim_graph(const AnimGraph& graph,
                                             const Skeleton& skeleton,
                                             std::span<const AnimationClip> clips) {
    if (skeleton.joints.empty() || !skeleton.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Cannot compile AnimGraph against invalid skeleton"));
    }
    auto analyzed_res = analyze_and_validate_anim(graph);
    if (!analyzed_res) {
        return std::unexpected(analyzed_res.error());
    }
    const AnalyzedAnimGraph& ag = *analyzed_res;

    auto resolve_clip = [&](std::string_view cname, uint32_t cidx, std::string_view ctx) -> Result<uint32_t> {
        if (!cname.empty()) {
            for (size_t i = 0; i < clips.size(); ++i) {
                if (clips[i].name == cname) {
                    return static_cast<uint32_t>(i);
                }
            }
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                std::format("AnimGraph '{}' references unknown clip '{}'", ctx, cname)));
        }
        if (cidx != UINT32_MAX) {
            if (cidx >= clips.size()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("AnimGraph '{}' clip_index {} out of range (clips={})", ctx, cidx, clips.size())));
            }
            return cidx;
        }
        if (clips.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("AnimGraph '{}' requires at least 1 animation clip", ctx)));
        }
        return 0u;
    };

    auto resolve_bone = [&](std::string_view bname, std::string_view ctx) -> Result<uint32_t> {
        const int32_t idx = skeleton.find_joint(bname);
        if (idx < 0) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                std::format("AnimGraph '{}' references unknown skeleton bone '{}'", ctx, bname)));
        }
        return static_cast<uint32_t>(idx);
    };

    auto lookup_in = [&](uint32_t nid, std::string_view pin) -> const AnimGraphNode* {
        auto it = ag.incoming.find(nid);
        if (it == ag.incoming.end()) return nullptr;
        auto pit = it->second.find(std::string(pin));
        if (pit == it->second.end()) return nullptr;
        return ag.node_by_id.at(pit->second->from_node);
    };

    auto lookup_param_idx = [&](std::string_view pname) -> int32_t {
        if (pname.empty()) return -1;
        auto it = ag.param_index.find(std::string(pname));
        return (it != ag.param_index.end()) ? static_cast<int32_t>(it->second) : -1;
    };

    CompiledAnimGraph out{};
    out.graph_hash = compute_anim_graph_hash(graph);
    out.name = graph.name;
    out.param_defs = graph.params;
    out.param_lookup = ag.param_index;
    out.node_count = static_cast<uint32_t>(graph.nodes.size());
    out.link_count = static_cast<uint32_t>(graph.links.size());
    out.transition_count = static_cast<uint32_t>(graph.transitions.size());

    // Mirror typed parameters into Rank 12 AnimationStateMachine
    for (const AnimGraphParam& p : graph.params) {
        switch (p.type) {
            case AnimGraphParamType::Float:
                out.state_machine_template.define_param(p.name, AnimParamType::Float);
                out.state_machine_template.set_float(p.name, p.float_val);
                break;
            case AnimGraphParamType::Int:
                out.state_machine_template.define_param(p.name, AnimParamType::Float);
                out.state_machine_template.set_float(p.name, static_cast<float>(p.int_val));
                break;
            case AnimGraphParamType::Bool:
                out.state_machine_template.define_param(p.name, AnimParamType::Bool);
                out.state_machine_template.set_bool(p.name, p.bool_val);
                break;
            case AnimGraphParamType::Trigger:
                out.state_machine_template.define_param(p.name, AnimParamType::Trigger);
                break;
        }
    }

    auto compile_source_into = [&](const AnimGraphNode& src_node,
                                   bool allow_state_direct,
                                   CompiledStateSourceKind& out_kind,
                                   uint32_t& out_clip,
                                   float& out_speed,
                                   bool& out_looping,
                                   int32_t& out_px,
                                   int32_t& out_py,
                                   float& out_ev_thresh,
                                   BlendSpace1D& out_bs1,
                                   BlendSpace2D& out_bs2) -> Status {
        out_speed = src_node.speed;
        out_looping = src_node.looping;
        out_ev_thresh = std::clamp(src_node.event_weight_threshold, 0.0f, 1.0f);
        if (src_node.kind == AnimGraphNodeKind::ClipSample ||
            (allow_state_direct && src_node.kind == AnimGraphNodeKind::State)) {
            auto ci = resolve_clip(src_node.clip_name, src_node.clip_index, src_node.name);
            if (!ci) return std::unexpected(ci.error());
            out_kind = CompiledStateSourceKind::Clip;
            out_clip = *ci;
            return {};
        }
        if (src_node.kind == AnimGraphNodeKind::BlendSpace1D) {
            out_kind = CompiledStateSourceKind::BlendSpace1D;
            out_px = lookup_param_idx(src_node.param_x);
            out_bs1.clear();
            for (const AnimGraphSample1D& s : src_node.samples_1d) {
                auto ci = resolve_clip(s.clip_name, s.clip_index, src_node.name);
                if (!ci) return std::unexpected(ci.error());
                out_bs1.add_sample(BlendSample1D{s.position, *ci, s.speed});
                out_clip = *ci;
            }
            out_bs1.sort_samples();
            return {};
        }
        if (src_node.kind == AnimGraphNodeKind::BlendSpace2D) {
            out_kind = CompiledStateSourceKind::BlendSpace2D;
            out_px = lookup_param_idx(src_node.param_x);
            out_py = lookup_param_idx(src_node.param_y);
            out_bs2.clear();
            for (const AnimGraphSample2D& s : src_node.samples_2d) {
                auto ci = resolve_clip(s.clip_name, s.clip_index, src_node.name);
                if (!ci) return std::unexpected(ci.error());
                out_bs2.add_sample(BlendSample2D{s.position, *ci, s.speed});
                out_clip = *ci;
            }
            out_bs2.rebuild_triangulation();
            return {};
        }
        if (src_node.kind == AnimGraphNodeKind::MotionMatch) {
            out_kind = CompiledStateSourceKind::MotionMatch;
            if (!src_node.motion_clips.empty()) {
                auto ci = resolve_clip(src_node.motion_clips[0].clip_name, src_node.motion_clips[0].clip_index, src_node.name);
                if (!ci) return std::unexpected(ci.error());
                out_clip = *ci;
            }
            return {};
        }
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Node '{}' cannot serve as a pose source (kind {})",
                        src_node.name, anim_node_kind_name(src_node.kind))));
    };

    auto compile_motion_match_state = [&](const AnimGraphNode& mm_node, CompiledAnimState& cs) -> Status {
        MotionFeatureSchema schema{};
        schema.sample_rate_hz = mm_node.sample_rate_hz;
        if (!mm_node.root_bone.empty()) schema.root_joint_name = mm_node.root_bone;
        if (!mm_node.hips_bone.empty()) schema.hips_joint_name = mm_node.hips_bone;
        if (!mm_node.left_foot_bone.empty()) schema.left_foot_joint_name = mm_node.left_foot_bone;
        if (!mm_node.right_foot_bone.empty()) schema.right_foot_joint_name = mm_node.right_foot_bone;
        schema.default_weights = mm_node.motion_weights;

        std::vector<MotionClipEntry> entries;
        entries.reserve(mm_node.motion_clips.size());
        for (const AnimGraphMotionClipDef& mc : mm_node.motion_clips) {
            auto ci = resolve_clip(mc.clip_name, mc.clip_index, mm_node.name);
            if (!ci) return std::unexpected(ci.error());
            MotionClipEntry e{};
            e.clip_index = *ci;
            e.tag_mask = mc.tag_mask;
            e.looping = mc.looping;
            e.synthetic_root_velocity = mc.synthetic_root_velocity;
            e.synthetic_yaw_rate_rad = mc.synthetic_yaw_rate_rad;
            entries.push_back(e);
        }
        auto db = std::make_shared<MotionDatabase>();
        if (auto bst = db->bake(skeleton, clips, entries, schema); !bst) {
            return std::unexpected(bst.error());
        }
        cs.motion_db = std::move(db);
        cs.search_interval_sec = mm_node.search_interval_sec;
        cs.continue_cost_bias = mm_node.continue_cost_bias;
        cs.motion_weights = mm_node.motion_weights;
        cs.foot_lock_cfg.enabled = mm_node.foot_lock_enabled;
        cs.foot_lock_cfg.unlock_blend_sec = mm_node.foot_unlock_blend_sec;
        if (const int32_t j = skeleton.find_joint("HipL"); j >= 0) cs.foot_lock_cfg.left_hip_joint = static_cast<uint32_t>(j);
        if (const int32_t j = skeleton.find_joint("KneeL"); j >= 0) cs.foot_lock_cfg.left_knee_joint = static_cast<uint32_t>(j);
        if (cs.motion_db->left_foot_joint() >= 0) cs.foot_lock_cfg.left_ankle_joint = static_cast<uint32_t>(cs.motion_db->left_foot_joint());
        if (const int32_t j = skeleton.find_joint("HipR"); j >= 0) cs.foot_lock_cfg.right_hip_joint = static_cast<uint32_t>(j);
        if (const int32_t j = skeleton.find_joint("KneeR"); j >= 0) cs.foot_lock_cfg.right_knee_joint = static_cast<uint32_t>(j);
        if (cs.motion_db->right_foot_joint() >= 0) cs.foot_lock_cfg.right_ankle_joint = static_cast<uint32_t>(cs.motion_db->right_foot_joint());
        return {};
    };

    // Walk main pose spine from OutputPose backwards along pose/base pins
    std::vector<const AnimGraphNode*> spine_rev;
    std::unordered_set<uint32_t> spine_seen;
    const AnimGraphNode* cur = lookup_in(ag.output_node_id, "pose");
    while (cur != nullptr && spine_seen.insert(cur->id).second) {
        spine_rev.push_back(cur);
        if (cur->kind == AnimGraphNodeKind::LayeredMask || cur->kind == AnimGraphNodeKind::AdditiveBlend) {
            cur = lookup_in(cur->id, "base");
        } else if (cur->kind == AnimGraphNodeKind::TwoBoneIK ||
                   cur->kind == AnimGraphNodeKind::FabrikIK ||
                   cur->kind == AnimGraphNodeKind::EventEmit ||
                   cur->kind == AnimGraphNodeKind::RootMotion ||
                   cur->kind == AnimGraphNodeKind::Inertialize ||
                   cur->kind == AnimGraphNodeKind::FootPlacementIK ||
                   cur->kind == AnimGraphNodeKind::AimIK ||
                   cur->kind == AnimGraphNodeKind::HandIK) {
            cur = lookup_in(cur->id, "pose");
        } else {
            break;
        }
    }
    if (spine_rev.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "OutputPose node must have an incoming 'pose' link"));
    }
    std::reverse(spine_rev.begin(), spine_rev.end());

    const AnimGraphNode* spine_root = spine_rev.front();
    if (spine_root->kind == AnimGraphNodeKind::LayeredMask ||
        spine_root->kind == AnimGraphNodeKind::AdditiveBlend) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Layer node '{}' missing required 'base' pose input", spine_root->name)));
    }
    if (spine_root->kind != AnimGraphNodeKind::State &&
        spine_root->kind != AnimGraphNodeKind::ClipSample &&
        spine_root->kind != AnimGraphNodeKind::BlendSpace1D &&
        spine_root->kind != AnimGraphNodeKind::BlendSpace2D &&
        spine_root->kind != AnimGraphNodeKind::MotionMatch) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Node '{}' missing required 'pose' input", spine_root->name)));
    }

    // 1. Compile state machine ONLY when the pose spine starts at a State node;
    //    otherwise compile the single pose source so floating draft State nodes cannot hijack a non-state graph.
    std::unordered_map<uint32_t, uint32_t> state_node_to_idx;
    if (spine_root->kind == AnimGraphNodeKind::State) {
        std::vector<const AnimGraphNode*> state_nodes;
        for (uint32_t nid : ag.topo_order) {
            const AnimGraphNode* n = ag.node_by_id.at(nid);
            if (n->kind == AnimGraphNodeKind::State) {
                state_nodes.push_back(n);
            }
        }
        std::sort(state_nodes.begin(), state_nodes.end(),
                  [](const AnimGraphNode* a, const AnimGraphNode* b) { return a->id < b->id; });

        bool found_entry = false;
        for (const AnimGraphNode* sn : state_nodes) {
            CompiledAnimState cs{};
            cs.node_id = sn->id;
            cs.name = sn->name;
            const AnimGraphNode* pose_src = lookup_in(sn->id, "pose");
            const AnimGraphNode& effective_src = pose_src ? *pose_src : *sn;
            if (auto st = compile_source_into(
                    effective_src, pose_src == nullptr, cs.source_kind, cs.clip_index, cs.speed, cs.looping,
                    cs.param_x_index, cs.param_y_index, cs.event_weight_threshold,
                    cs.blend_space_1d, cs.blend_space_2d); !st) {
                return std::unexpected(st.error());
            }
            if (cs.source_kind == CompiledStateSourceKind::MotionMatch) {
                if (auto mst = compile_motion_match_state(effective_src, cs); !mst) {
                    return std::unexpected(mst.error());
                }
            }
            if (pose_src != nullptr) {
                cs.speed *= sn->speed;
                cs.looping = cs.looping && sn->looping;
            }
            const uint32_t sidx = static_cast<uint32_t>(out.states.size());
            state_node_to_idx[sn->id] = sidx;
            if (sn->entry_state || (!found_entry && sn == spine_root)) {
                out.entry_state = sidx;
                if (sn->entry_state) found_entry = true;
            }
            out.state_machine_template.add_state(AnimState{cs.name, cs.clip_index, cs.speed, cs.looping});
            out.states.push_back(std::move(cs));
        }
        (void)out.state_machine_template.set_current_state(out.entry_state);

        // Compile transitions
        for (const AnimGraphTransition& tr : graph.transitions) {
            CompiledAnimTransition ctr{};
            ctr.from_state = state_node_to_idx.at(tr.from_state_node);
            ctr.to_state = state_node_to_idx.at(tr.to_state_node);
            ctr.crossfade_sec = std::max(0.0f, tr.crossfade_sec);
            ctr.has_exit_time = tr.has_exit_time;
            ctr.exit_time_norm = std::clamp(tr.exit_time_norm, 0.0f, 1.0f);

            AnimTransition sm_tr{};
            sm_tr.from_state = ctr.from_state;
            sm_tr.to_state = ctr.to_state;
            sm_tr.crossfade_sec = ctr.crossfade_sec;
            sm_tr.has_exit_time = ctr.has_exit_time;
            sm_tr.exit_time_normalized = ctr.exit_time_norm;

            for (const AnimGraphCondition& c : tr.conditions) {
                const uint32_t pidx = ag.param_index.at(c.param_name);
                const AnimGraphParamType pt = graph.params[pidx].type;
                ctr.conditions.push_back(CompiledAnimCondition{
                    pidx, pt, c.op, c.float_val, c.int_val, c.bool_val
                });

                TransitionCondition sm_c{};
                sm_c.param_name = c.param_name;
                switch (c.op) {
                    case AnimGraphCompareOp::Equal:        sm_c.op = CompareOp::Equal; break;
                    case AnimGraphCompareOp::NotEqual:     sm_c.op = CompareOp::NotEqual; break;
                    case AnimGraphCompareOp::Less:         sm_c.op = CompareOp::Less; break;
                    case AnimGraphCompareOp::LessEqual:    sm_c.op = CompareOp::LessEqual; break;
                    case AnimGraphCompareOp::Greater:      sm_c.op = CompareOp::Greater; break;
                    case AnimGraphCompareOp::GreaterEqual: sm_c.op = CompareOp::GreaterEqual; break;
                    case AnimGraphCompareOp::Trigger:      sm_c.op = CompareOp::Equal; break;
                }
                sm_c.float_threshold = (pt == AnimGraphParamType::Int) ? static_cast<float>(c.int_val) : c.float_val;
                sm_c.bool_value = (pt == AnimGraphParamType::Trigger) ? true : c.bool_val;
                sm_tr.conditions.push_back(std::move(sm_c));
            }
            out.state_machine_template.add_transition(std::move(sm_tr));
            out.transitions.push_back(std::move(ctr));
        }
    } else {
        // Single-source pose graph (ClipSample / BlendSpace1D / BlendSpace2D / MotionMatch)
        CompiledAnimState cs{};
        cs.node_id = spine_root->id;
        cs.name = spine_root->name;
        if (auto st = compile_source_into(
                *spine_root, false, cs.source_kind, cs.clip_index, cs.speed, cs.looping,
                cs.param_x_index, cs.param_y_index, cs.event_weight_threshold,
                cs.blend_space_1d, cs.blend_space_2d); !st) {
            return std::unexpected(st.error());
        }
        if (cs.source_kind == CompiledStateSourceKind::MotionMatch) {
            if (auto mst = compile_motion_match_state(*spine_root, cs); !mst) {
                return std::unexpected(mst.error());
            }
        }
        out.state_machine_template.add_state(AnimState{cs.name, cs.clip_index, cs.speed, cs.looping});
        out.states.push_back(std::move(cs));
        out.entry_state = 0u;
    }

    // 2. Compile downstream spine operations in topological order (Layers, Events, RootMotion, IK)
    for (const AnimGraphNode* n : spine_rev) {
        switch (n->kind) {
            case AnimGraphNodeKind::LayeredMask:
            case AnimGraphNodeKind::AdditiveBlend: {
                const bool is_add = (n->kind == AnimGraphNodeKind::AdditiveBlend);
                const AnimGraphNode* over_src = lookup_in(n->id, is_add ? "additive" : "overlay");
                if (!over_src) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("Layer node '{}' missing '{}' pose input",
                                    n->name, is_add ? "additive" : "overlay")));
                }
                CompiledAnimLayerOp lop{};
                lop.node_id = n->id;
                lop.name = n->name;
                lop.additive = is_add;
                lop.default_weight = std::clamp(n->weight, 0.0f, 1.0f);
                lop.weight_param_index = lookup_param_idx(n->weight_param);

                if (!n->mask_root_bone.empty()) {
                    auto jres = resolve_bone(n->mask_root_bone, n->name);
                    if (!jres) return std::unexpected(jres.error());
                    lop.mask = BoneMask::from_subtree(skeleton, *jres, 1.0f);
                } else {
                    lop.mask = BoneMask::all(1.0f);
                }
                if (is_add && (!n->ref_clip_name.empty() || n->ref_clip_index != UINT32_MAX)) {
                    auto rci = resolve_clip(n->ref_clip_name, n->ref_clip_index, n->name);
                    if (!rci) return std::unexpected(rci.error());
                    lop.additive_ref_clip_index = *rci;
                }
                if (auto st = compile_source_into(
                        *over_src, false, lop.source_kind, lop.clip_index, lop.speed, lop.looping,
                        lop.param_x_index, lop.param_y_index, lop.event_weight_threshold,
                        lop.blend_space_1d, lop.blend_space_2d); !st) {
                    return std::unexpected(st.error());
                }

                // Mirror into Rank 12 AnimLayer template
                AnimLayer lyr{};
                lyr.name = lop.name;
                lyr.additive = lop.additive;
                lyr.weight = lop.default_weight;
                lyr.mask = lop.mask;
                lyr.additive_ref_clip_index = lop.additive_ref_clip_index;
                lyr.clip_index = lop.clip_index;
                lyr.speed = lop.speed;
                lyr.looping = lop.looping;
                lyr.event_weight_threshold = lop.event_weight_threshold;
                if (lop.source_kind == CompiledStateSourceKind::BlendSpace1D) {
                    lyr.source = AnimLayerSource::BlendSpace1D;
                    lyr.blend_space_1d = lop.blend_space_1d;
                } else if (lop.source_kind == CompiledStateSourceKind::BlendSpace2D) {
                    lyr.source = AnimLayerSource::BlendSpace2D;
                    lyr.blend_space_2d = lop.blend_space_2d;
                } else {
                    lyr.source = AnimLayerSource::Clip;
                }
                out.compiled_layer_templates.push_back(std::move(lyr));
                out.overlay_layers.push_back(std::move(lop));
                break;
            }
            case AnimGraphNodeKind::EventEmit: {
                for (const AnimGraphEventDef& ev : n->events) {
                    if (ev.clip_name.empty() && ev.clip_index == UINT32_MAX) {
                        for (size_t ci = 0; ci < clips.size(); ++ci) {
                            const float dur = clips[ci].duration_sec;
                            const float t_sec = ev.normalized ? (ev.time * dur) : std::clamp(ev.time, 0.0f, std::max(dur, 0.0f));
                            out.clip_events.push_back(CompiledClipEventEntry{
                                static_cast<uint32_t>(ci), AnimEvent{t_sec, ev.name, ev.param}
                            });
                        }
                    } else {
                        auto ci = resolve_clip(ev.clip_name, ev.clip_index, n->name);
                        if (!ci) return std::unexpected(ci.error());
                        const float dur = clips[*ci].duration_sec;
                        const float t_sec = ev.normalized ? (ev.time * dur) : std::clamp(ev.time, 0.0f, std::max(dur, 0.0f));
                        out.clip_events.push_back(CompiledClipEventEntry{
                            *ci, AnimEvent{t_sec, ev.name, ev.param}
                        });
                    }
                }
                break;
            }
            case AnimGraphNodeKind::RootMotion: {
                uint32_t root_j = 0u;
                if (!n->root_bone.empty()) {
                    auto jres = resolve_bone(n->root_bone, n->name);
                    if (!jres) return std::unexpected(jres.error());
                    root_j = *jres;
                }
                out.root_motion_cfg.enabled = true;
                out.root_motion_cfg.root_joint_index = root_j;
                out.root_motion_cfg.extract_xz = n->extract_xz;
                out.root_motion_cfg.extract_y = n->extract_y;
                out.root_motion_cfg.extract_yaw = n->extract_yaw;
                out.root_motion_cfg.zero_extracted_in_pose = n->zero_extracted_in_pose;
                break;
            }
            case AnimGraphNodeKind::TwoBoneIK: {
                auto rj = resolve_bone(n->root_bone, n->name);
                if (!rj) return std::unexpected(rj.error());
                auto mj = resolve_bone(n->mid_bone, n->name);
                if (!mj) return std::unexpected(mj.error());
                auto ej = resolve_bone(n->end_bone, n->name);
                if (!ej) return std::unexpected(ej.error());

                CompiledTwoBoneIkOp op{};
                op.node_id = n->id;
                op.name = n->name;
                op.weight_param_index = lookup_param_idx(n->weight_param);
                op.params.root_joint = *rj;
                op.params.mid_joint = *mj;
                op.params.end_joint = *ej;
                op.params.target_pos = Vec3(n->target_pos);
                op.params.pole_target = Vec3(n->pole_target);
                op.params.use_pole_target = n->use_pole_target;
                op.params.weight = std::clamp(n->weight, 0.0f, 1.0f);
                op.params.max_extension_ratio = std::clamp(n->max_extension_ratio, 0.1f, 1.0f);
                out.two_bone_iks.push_back(std::move(op));
                break;
            }
            case AnimGraphNodeKind::FabrikIK: {
                CompiledFabrikIkOp op{};
                op.node_id = n->id;
                op.name = n->name;
                op.weight_param_index = lookup_param_idx(n->weight_param);
                op.params.chain_joints.reserve(n->chain_bones.size());
                for (const std::string& bn : n->chain_bones) {
                    auto jres = resolve_bone(bn, n->name);
                    if (!jres) return std::unexpected(jres.error());
                    op.params.chain_joints.push_back(*jres);
                }
                op.params.target_pos = Vec3(n->target_pos);
                op.params.tolerance = n->tolerance;
                op.params.max_iterations = n->max_iterations;
                op.params.weight = std::clamp(n->weight, 0.0f, 1.0f);
                op.params.max_cone_angles_deg = n->max_cone_angles_deg;
                op.params.default_max_cone_angle_deg = n->default_max_cone_angle_deg;
                out.fabrik_iks.push_back(std::move(op));
                break;
            }
            case AnimGraphNodeKind::Inertialize: {
                out.inertialize_enabled = true;
                out.inertialize_mode = n->inertialize_quintic
                    ? InertializeMode::QuinticPolynomial
                    : InertializeMode::CriticallyDampedSpring;
                out.inertialize_half_life_sec = n->half_life_sec;
                break;
            }
            case AnimGraphNodeKind::FootPlacementIK: {
                CompiledFootPlacementIkOp op{};
                op.node_id = n->id;
                op.name = n->name;
                op.weight_param_index = lookup_param_idx(n->weight_param);
                op.config.enabled = true;
                if (!n->pelvis_bone.empty()) {
                    auto j = resolve_bone(n->pelvis_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.pelvis_joint = *j;
                }
                if (!n->left_hip_bone.empty()) {
                    auto j = resolve_bone(n->left_hip_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.left_hip_joint = *j;
                }
                if (!n->left_knee_bone.empty()) {
                    auto j = resolve_bone(n->left_knee_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.left_knee_joint = *j;
                }
                if (!n->left_foot_bone.empty()) {
                    auto j = resolve_bone(n->left_foot_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.left_ankle_joint = *j;
                }
                if (!n->right_hip_bone.empty()) {
                    auto j = resolve_bone(n->right_hip_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.right_hip_joint = *j;
                }
                if (!n->right_knee_bone.empty()) {
                    auto j = resolve_bone(n->right_knee_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.right_knee_joint = *j;
                }
                if (!n->right_foot_bone.empty()) {
                    auto j = resolve_bone(n->right_foot_bone, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.right_ankle_joint = *j;
                }
                op.config.foot_height_offset = n->foot_height_offset;
                op.config.max_step_up = n->max_step_up;
                op.config.max_step_down = n->max_step_down;
                op.config.pelvis_half_life_sec = n->half_life_sec;
                op.config.max_ankle_pitch_deg = n->max_ankle_pitch_deg;
                op.config.max_ankle_roll_deg = n->max_ankle_roll_deg;
                op.config.weight = std::clamp(n->weight, 0.0f, 1.0f);
                out.foot_placement_ik = std::move(op);
                break;
            }
            case AnimGraphNodeKind::AimIK: {
                CompiledAimIkOp op{};
                op.node_id = n->id;
                op.name = n->name;
                op.weight_param_index = lookup_param_idx(n->weight_param);
                op.config.enabled = true;
                op.config.chain_joints.reserve(n->chain_bones.size());
                for (const std::string& bn : n->chain_bones) {
                    auto j = resolve_bone(bn, n->name);
                    if (!j) return std::unexpected(j.error());
                    op.config.chain_joints.push_back(*j);
                }
                op.config.bone_weights = n->bone_weights;
                op.config.local_aim_axis = n->aim_axis;
                op.config.local_up_axis = n->up_axis;
                op.config.target_world_pos = n->target_pos;
                op.config.max_yaw_deg = n->max_yaw_deg;
                op.config.max_pitch_deg = n->max_pitch_deg;
                op.config.deadzone_deg = n->deadzone_deg;
                op.config.half_life_sec = n->half_life_sec;
                op.config.weight = std::clamp(n->weight, 0.0f, 1.0f);
                out.aim_iks.push_back(std::move(op));
                break;
            }
            case AnimGraphNodeKind::HandIK: {
                auto sj = resolve_bone(n->root_bone, n->name);
                if (!sj) return std::unexpected(sj.error());
                auto ej = resolve_bone(n->mid_bone, n->name);
                if (!ej) return std::unexpected(ej.error());
                auto wj = resolve_bone(n->end_bone, n->name);
                if (!wj) return std::unexpected(wj.error());
                CompiledHandIkOp op{};
                op.node_id = n->id;
                op.name = n->name;
                op.weight_param_index = lookup_param_idx(n->weight_param);
                op.config.enabled = true;
                op.config.shoulder_joint = *sj;
                op.config.elbow_joint = *ej;
                op.config.wrist_joint = *wj;
                if (!n->clavicle_bone.empty()) {
                    auto cj = resolve_bone(n->clavicle_bone, n->name);
                    if (!cj) return std::unexpected(cj.error());
                    op.config.clavicle_joint = *cj;
                }
                op.config.target_world_pos = n->target_pos;
                op.config.target_world_rot = n->target_rot.normalized();
                op.config.elbow_pole_local = n->pole_target;
                op.config.align_wrist_rotation = n->align_wrist_rotation;
                op.config.engage_blend_sec = n->engage_blend_sec;
                op.config.release_blend_sec = n->release_blend_sec;
                op.config.engage = (n->weight > 0.0f);
                op.config.weight = std::clamp(n->weight, 0.0f, 1.0f);
                out.hand_iks.push_back(std::move(op));
                break;
            }
            default:
                break;
        }
    }

    return out;
}

// --- AnimGraphInstance pure-CPU runtime evaluator ---

AnimGraphInstance::AnimGraphInstance(CompiledAnimGraph compiled) {
    reset(std::move(compiled));
}

void AnimGraphInstance::reset(CompiledAnimGraph compiled) {
    compiled_ = std::move(compiled);
    valid_ = !compiled_.states.empty();

    params_.clear();
    params_.reserve(compiled_.param_defs.size());
    for (const AnimGraphParam& p : compiled_.param_defs) {
        LiveParam lp{};
        lp.type = p.type;
        lp.float_val = p.float_val;
        lp.int_val = p.int_val;
        lp.bool_val = p.bool_val;
        lp.trigger_pending = false;
        params_.push_back(lp);
    }

    current_state_ = (compiled_.entry_state < compiled_.states.size()) ? compiled_.entry_state : 0u;
    current_time_ = 0.0;
    current_phase_ = 0.0;
    in_transition_ = false;
    next_state_ = 0u;
    next_time_ = 0.0;
    next_phase_ = 0.0;
    transition_elapsed_ = 0.0;
    transition_duration_ = 0.0;

    layer_states_.clear();
    layer_states_.reserve(compiled_.overlay_layers.size());
    for (const CompiledAnimLayerOp& lop : compiled_.overlay_layers) {
        layer_states_.push_back(LiveLayerState{0.0, 0.0, lop.default_weight});
    }

    two_bone_iks_.clear();
    two_bone_iks_.reserve(compiled_.two_bone_iks.size());
    for (const CompiledTwoBoneIkOp& op : compiled_.two_bone_iks) {
        two_bone_iks_.push_back(op.params);
    }
    two_bone_results_.assign(two_bone_iks_.size(), TwoBoneIkResult{});

    fabrik_iks_.clear();
    fabrik_iks_.reserve(compiled_.fabrik_iks.size());
    for (const CompiledFabrikIkOp& op : compiled_.fabrik_iks) {
        fabrik_iks_.push_back(op.params);
    }
    fabrik_results_.assign(fabrik_iks_.size(), FabrikIkResult{});

    // Rank 8 Motion Matching / Inertializer / Procedural IK init
    motion_matcher_.reset();
    for (const CompiledAnimState& st : compiled_.states) {
        if (st.source_kind == CompiledStateSourceKind::MotionMatch && st.motion_db && st.motion_db->is_valid()) {
            MotionMatcherInstance mm(st.motion_db);
            mm.set_search_interval(st.search_interval_sec);
            mm.set_continue_cost_bias(st.continue_cost_bias);
            mm.set_weights(st.motion_weights);
            mm.foot_lock().config = st.foot_lock_cfg;
            mm.set_inertialization(compiled_.inertialize_enabled, compiled_.inertialize_half_life_sec);
            motion_matcher_.emplace(std::move(mm));
            break;
        }
    }

    inertializer_.reset(0u);
    inertializer_.enabled = compiled_.inertialize_enabled;
    inertializer_.mode = compiled_.inertialize_mode;
    inertializer_.half_life_sec = compiled_.inertialize_half_life_sec;
    inertializer_.duration_sec = std::max(compiled_.inertialize_half_life_sec * 2.5f, 0.05f);

    foot_placement_cfg_.reset();
    foot_placement_state_.reset();
    foot_placement_result_ = FootPlacementResult{};
    if (compiled_.foot_placement_ik.has_value()) {
        foot_placement_cfg_ = compiled_.foot_placement_ik->config;
    }

    aim_iks_.clear();
    aim_iks_.reserve(compiled_.aim_iks.size());
    for (const CompiledAimIkOp& op : compiled_.aim_iks) {
        aim_iks_.push_back(op.config);
    }
    aim_ik_states_.assign(aim_iks_.size(), AimIkState{});
    aim_ik_results_.assign(aim_iks_.size(), AimIkResult{});

    hand_iks_.clear();
    hand_iks_.reserve(compiled_.hand_iks.size());
    for (const CompiledHandIkOp& op : compiled_.hand_iks) {
        hand_iks_.push_back(op.config);
    }
    hand_ik_states_.assign(hand_iks_.size(), HandIkState{});
    hand_ik_results_.assign(hand_iks_.size(), HandIkResult{});
}

bool AnimGraphInstance::has_param(std::string_view name) const noexcept {
    return compiled_.param_lookup.contains(std::string(name));
}

bool AnimGraphInstance::set_float(std::string_view name, float value) noexcept {
    if (!std::isfinite(value)) return false;
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return false;
    LiveParam& p = params_[it->second];
    if (p.type != AnimGraphParamType::Float) return false;
    p.float_val = value;
    return true;
}

bool AnimGraphInstance::set_bool(std::string_view name, bool value) noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return false;
    LiveParam& p = params_[it->second];
    if (p.type != AnimGraphParamType::Bool) return false;
    p.bool_val = value;
    return true;
}

bool AnimGraphInstance::set_int(std::string_view name, int32_t value) noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return false;
    LiveParam& p = params_[it->second];
    if (p.type != AnimGraphParamType::Int) return false;
    p.int_val = value;
    return true;
}

bool AnimGraphInstance::set_trigger(std::string_view name) noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return false;
    LiveParam& p = params_[it->second];
    if (p.type != AnimGraphParamType::Trigger) return false;
    p.trigger_pending = true;
    return true;
}

bool AnimGraphInstance::reset_trigger(std::string_view name) noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return false;
    LiveParam& p = params_[it->second];
    if (p.type != AnimGraphParamType::Trigger) return false;
    p.trigger_pending = false;
    return true;
}

float AnimGraphInstance::get_float(std::string_view name, float fallback) const noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return fallback;
    const LiveParam& p = params_[it->second];
    if (p.type == AnimGraphParamType::Float) return p.float_val;
    if (p.type == AnimGraphParamType::Int) return static_cast<float>(p.int_val);
    return fallback;
}

bool AnimGraphInstance::get_bool(std::string_view name, bool fallback) const noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return fallback;
    const LiveParam& p = params_[it->second];
    if (p.type == AnimGraphParamType::Bool) return p.bool_val;
    if (p.type == AnimGraphParamType::Trigger) return p.trigger_pending;
    return fallback;
}

int32_t AnimGraphInstance::get_int(std::string_view name, int32_t fallback) const noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return fallback;
    const LiveParam& p = params_[it->second];
    return (p.type == AnimGraphParamType::Int) ? p.int_val : fallback;
}

bool AnimGraphInstance::is_trigger_pending(std::string_view name) const noexcept {
    auto it = compiled_.param_lookup.find(std::string(name));
    if (it == compiled_.param_lookup.end()) return false;
    const LiveParam& p = params_[it->second];
    return (p.type == AnimGraphParamType::Trigger) && p.trigger_pending;
}

uint32_t AnimGraphInstance::active_state_node_id() const noexcept {
    return (current_state_ < compiled_.states.size()) ? compiled_.states[current_state_].node_id : 0u;
}

std::string_view AnimGraphInstance::active_state_name() const noexcept {
    return (current_state_ < compiled_.states.size()) ? std::string_view(compiled_.states[current_state_].name) : std::string_view{};
}

uint32_t AnimGraphInstance::next_state_node_id() const noexcept {
    return (in_transition_ && next_state_ < compiled_.states.size()) ? compiled_.states[next_state_].node_id : 0u;
}

std::string_view AnimGraphInstance::next_state_name() const noexcept {
    return (in_transition_ && next_state_ < compiled_.states.size()) ? std::string_view(compiled_.states[next_state_].name) : std::string_view{};
}

float AnimGraphInstance::transition_alpha() const noexcept {
    if (!in_transition_) return 0.0f;
    if (transition_duration_ <= 1e-6) return 1.0f;
    return static_cast<float>(std::clamp(transition_elapsed_ / transition_duration_, 0.0, 1.0));
}

float AnimGraphInstance::eval_state_duration(uint32_t state_idx,
                                             std::span<const AnimationClip> clips) const noexcept {
    if (state_idx >= compiled_.states.size()) return 1.0f;
    const CompiledAnimState& st = compiled_.states[state_idx];
    if (st.source_kind == CompiledStateSourceKind::Clip) {
        return (st.clip_index < clips.size() && clips[st.clip_index].duration_sec > 1e-6f)
            ? clips[st.clip_index].duration_sec
            : 1.0f;
    }
    std::vector<BlendWeight> bw;
    if (st.source_kind == CompiledStateSourceKind::BlendSpace1D) {
        const float px = (st.param_x_index >= 0) ? params_[static_cast<size_t>(st.param_x_index)].float_val : 0.0f;
        st.blend_space_1d.evaluate_weights(px, bw);
        const float d = st.blend_space_1d.compute_effective_duration(bw, clips);
        return (d > 1e-6f) ? d : 1.0f;
    }
    const float px = (st.param_x_index >= 0) ? params_[static_cast<size_t>(st.param_x_index)].float_val : 0.0f;
    const float py = (st.param_y_index >= 0) ? params_[static_cast<size_t>(st.param_y_index)].float_val : 0.0f;
    st.blend_space_2d.evaluate_weights(Float2{px, py}, bw);
    const float d = st.blend_space_2d.compute_effective_duration(bw, clips);
    return (d > 1e-6f) ? d : 1.0f;
}

float AnimGraphInstance::state_duration_sec(std::span<const AnimationClip> clips) const noexcept {
    return eval_state_duration(current_state_, clips);
}

float AnimGraphInstance::state_normalized_time(std::span<const AnimationClip> clips) const noexcept {
    if (current_state_ >= compiled_.states.size()) return 0.0f;
    const CompiledAnimState& st = compiled_.states[current_state_];
    if (st.source_kind != CompiledStateSourceKind::Clip) {
        return static_cast<float>(current_phase_);
    }
    const float dur = eval_state_duration(current_state_, clips);
    return (dur > 1e-6f) ? static_cast<float>(std::fmod(std::max(0.0, current_time_), static_cast<double>(dur)) / static_cast<double>(dur)) : 0.0f;
}

bool AnimGraphInstance::set_active_state(std::string_view state_name) noexcept {
    for (uint32_t i = 0; i < static_cast<uint32_t>(compiled_.states.size()); ++i) {
        if (compiled_.states[i].name == state_name) {
            current_state_ = i;
            current_time_ = 0.0;
            current_phase_ = 0.0;
            in_transition_ = false;
            transition_elapsed_ = 0.0;
            transition_duration_ = 0.0;
            return true;
        }
    }
    return false;
}

bool AnimGraphInstance::set_two_bone_ik_target(size_t idx,
                                               Vec3 target_pos,
                                               std::optional<Vec3> pole_target,
                                               std::optional<float> weight) noexcept {
    if (idx >= two_bone_iks_.size()) return false;
    if (!std::isfinite(target_pos.x) || !std::isfinite(target_pos.y) || !std::isfinite(target_pos.z)) {
        return false;
    }
    if (pole_target && (!std::isfinite(pole_target->x) || !std::isfinite(pole_target->y) || !std::isfinite(pole_target->z))) {
        return false;
    }
    if (weight && !std::isfinite(*weight)) {
        return false;
    }
    two_bone_iks_[idx].target_pos = target_pos;
    if (pole_target) two_bone_iks_[idx].pole_target = *pole_target;
    if (weight) two_bone_iks_[idx].weight = std::clamp(*weight, 0.0f, 1.0f);
    return true;
}

bool AnimGraphInstance::set_fabrik_ik_target(size_t idx,
                                             Vec3 target_pos,
                                             std::optional<float> weight) noexcept {
    if (idx >= fabrik_iks_.size()) return false;
    if (!std::isfinite(target_pos.x) || !std::isfinite(target_pos.y) || !std::isfinite(target_pos.z)) {
        return false;
    }
    if (weight && !std::isfinite(*weight)) {
        return false;
    }
    fabrik_iks_[idx].target_pos = target_pos;
    if (weight) fabrik_iks_[idx].weight = std::clamp(*weight, 0.0f, 1.0f);
    return true;
}

TwoBoneIkResult AnimGraphInstance::last_two_bone_ik_result(size_t idx) const noexcept {
    return (idx < two_bone_results_.size()) ? two_bone_results_[idx] : TwoBoneIkResult{};
}

FabrikIkResult AnimGraphInstance::last_fabrik_ik_result(size_t idx) const noexcept {
    return (idx < fabrik_results_.size()) ? fabrik_results_[idx] : FabrikIkResult{};
}

bool AnimGraphInstance::set_aim_ik_target(size_t idx, Vec3 world_target, std::optional<float> weight) noexcept {
    if (idx >= aim_iks_.size()) return false;
    if (!std::isfinite(world_target.x) || !std::isfinite(world_target.y) || !std::isfinite(world_target.z)) {
        return false;
    }
    if (weight && !std::isfinite(*weight)) return false;
    aim_iks_[idx].target_world_pos = world_target.to_float3();
    if (weight) aim_iks_[idx].weight = std::clamp(*weight, 0.0f, 1.0f);
    return true;
}

AimIkResult AnimGraphInstance::last_aim_ik_result(size_t idx) const noexcept {
    return (idx < aim_ik_results_.size()) ? aim_ik_results_[idx] : AimIkResult{};
}

bool AnimGraphInstance::set_hand_ik_target(size_t idx,
                                           Vec3 world_target,
                                           std::optional<Quat> world_rot,
                                           std::optional<bool> engage,
                                           std::optional<float> weight) noexcept {
    if (idx >= hand_iks_.size()) return false;
    if (!std::isfinite(world_target.x) || !std::isfinite(world_target.y) || !std::isfinite(world_target.z)) {
        return false;
    }
    if (weight && !std::isfinite(*weight)) return false;
    hand_iks_[idx].target_world_pos = world_target.to_float3();
    if (world_rot) hand_iks_[idx].target_world_rot = world_rot->normalized();
    if (engage) hand_iks_[idx].engage = *engage;
    if (weight) hand_iks_[idx].weight = std::clamp(*weight, 0.0f, 1.0f);
    return true;
}

HandIkResult AnimGraphInstance::last_hand_ik_result(size_t idx) const noexcept {
    return (idx < hand_ik_results_.size()) ? hand_ik_results_[idx] : HandIkResult{};
}

bool AnimGraphInstance::evaluate_condition(const CompiledAnimCondition& c) const noexcept {
    if (c.param_index >= params_.size()) return false;
    const LiveParam& p = params_[c.param_index];
    switch (c.param_type) {
        case AnimGraphParamType::Trigger:
            return p.trigger_pending;
        case AnimGraphParamType::Bool:
            return (c.op == AnimGraphCompareOp::Equal) ? (p.bool_val == c.bool_val) : (p.bool_val != c.bool_val);
        case AnimGraphParamType::Int:
            switch (c.op) {
                case AnimGraphCompareOp::Equal:        return p.int_val == c.int_val;
                case AnimGraphCompareOp::NotEqual:     return p.int_val != c.int_val;
                case AnimGraphCompareOp::Less:         return p.int_val < c.int_val;
                case AnimGraphCompareOp::LessEqual:    return p.int_val <= c.int_val;
                case AnimGraphCompareOp::Greater:      return p.int_val > c.int_val;
                case AnimGraphCompareOp::GreaterEqual: return p.int_val >= c.int_val;
                case AnimGraphCompareOp::Trigger:      return false;
            }
            return false;
        case AnimGraphParamType::Float:
            switch (c.op) {
                case AnimGraphCompareOp::Equal:        return std::abs(p.float_val - c.float_val) <= 1e-5f;
                case AnimGraphCompareOp::NotEqual:     return std::abs(p.float_val - c.float_val) > 1e-5f;
                case AnimGraphCompareOp::Less:         return p.float_val < c.float_val;
                case AnimGraphCompareOp::LessEqual:    return p.float_val <= c.float_val;
                case AnimGraphCompareOp::Greater:      return p.float_val > c.float_val;
                case AnimGraphCompareOp::GreaterEqual: return p.float_val >= c.float_val;
                case AnimGraphCompareOp::Trigger:      return false;
            }
            return false;
    }
    return false;
}

bool AnimGraphInstance::can_transition(const CompiledAnimTransition& tr,
                                       std::span<const AnimationClip> clips) const noexcept {
    if (tr.from_state != current_state_ || tr.to_state >= compiled_.states.size()) {
        return false;
    }
    if (tr.has_exit_time) {
        const float dur = eval_state_duration(current_state_, clips);
        const double norm_t = (dur > 1e-6f) ? (current_time_ / static_cast<double>(dur)) : 1.0;
        if (norm_t + 1e-6 < static_cast<double>(tr.exit_time_norm)) {
            return false;
        }
    }
    if (tr.conditions.empty()) {
        return tr.has_exit_time;
    }
    for (const CompiledAnimCondition& c : tr.conditions) {
        if (!evaluate_condition(c)) {
            return false;
        }
    }
    return true;
}

void AnimGraphInstance::consume_transition_triggers(const CompiledAnimTransition& tr) noexcept {
    for (const CompiledAnimCondition& c : tr.conditions) {
        if (c.param_type == AnimGraphParamType::Trigger && c.param_index < params_.size()) {
            params_[c.param_index].trigger_pending = false;
        }
    }
}

void AnimGraphInstance::collect_compiled_events(uint32_t clip_index,
                                                float prev_time,
                                                float curr_time,
                                                bool looping,
                                                uint32_t layer_index,
                                                ecs::Entity entity,
                                                std::span<const AnimationClip> clips,
                                                std::vector<FiredAnimEvent>& out_events) const {
    if (clip_index >= clips.size()) return;
    const AnimationClip& clip = clips[clip_index];
    const float dur = clip.duration_sec;

    // 1. Events authored directly on the clip
    if (!clip.events.empty()) {
        std::vector<const AnimEvent*> evs;
        clip.collect_events(prev_time, curr_time, looping, evs);
        for (const AnimEvent* ev : evs) {
            out_events.push_back(FiredAnimEvent{entity, clip_index, layer_index, ev->time_sec, ev->param, ev->name});
        }
    }

    // 2. Events compiled from .stanim EventEmit nodes
    if (!compiled_.clip_events.empty() && curr_time > prev_time) {
        if (dur <= 1e-6f) {
            for (const CompiledClipEventEntry& ce : compiled_.clip_events) {
                if (ce.clip_index == clip_index && prev_time < ce.event.time_sec && ce.event.time_sec <= curr_time) {
                    out_events.push_back(FiredAnimEvent{entity, clip_index, layer_index, ce.event.time_sec, ce.event.param, ce.event.name});
                }
            }
            return;
        }
        if (!looping) {
            const float a = std::clamp(prev_time, 0.0f, dur);
            const float b = std::clamp(curr_time, 0.0f, dur);
            for (const CompiledClipEventEntry& ce : compiled_.clip_events) {
                if (ce.clip_index == clip_index && a < ce.event.time_sec && ce.event.time_sec <= b) {
                    out_events.push_back(FiredAnimEvent{entity, clip_index, layer_index, ce.event.time_sec, ce.event.param, ce.event.name});
                }
            }
        } else {
            // Looping multi-cycle emission matching AnimationClip::collect_events
            double p = static_cast<double>(prev_time);
            double c = static_cast<double>(curr_time);
            const double d = static_cast<double>(dur);
            if (c < p) {
                c += d;
            }
            if (c <= p) {
                return;
            }
            const int64_t k_base = static_cast<int64_t>(std::floor(p / d));
            const double p_rel = p - static_cast<double>(k_base) * d;
            const double c_rel = c - static_cast<double>(k_base) * d;
            const int64_t max_cycles = std::min<int64_t>(
                static_cast<int64_t>(std::floor((c_rel + 1e-7) / d)), 64);

            for (int64_t k = 0; k <= max_cycles; ++k) {
                const double base_t = static_cast<double>(k) * d;
                for (const CompiledClipEventEntry& ce : compiled_.clip_events) {
                    if (ce.clip_index != clip_index) continue;
                    const double et = std::clamp(static_cast<double>(ce.event.time_sec), 0.0, d);
                    const double t_abs = base_t + et;
                    if (t_abs > p_rel + 1e-7 && t_abs <= c_rel + 1e-7) {
                        out_events.push_back(FiredAnimEvent{entity, clip_index, layer_index, ce.event.time_sec, ce.event.param, ce.event.name});
                    }
                }
            }
        }
    }
}

void AnimGraphInstance::evaluate_state(uint32_t state_idx,
                                       float dt,
                                       double& io_time,
                                       double& io_phase,
                                       const Skeleton& skel,
                                       std::span<const AnimationClip> clips,
                                       std::span<PoseTrs> out_pose,
                                       std::span<float> out_morphs,
                                       RootMotionDelta* out_rm,
                                       std::vector<FiredAnimEvent>* out_events,
                                       ecs::Entity entity,
                                       uint32_t layer_index) const {
    skel.fill_rest_pose(out_pose);
    if (out_rm) *out_rm = RootMotionDelta::identity();
    if (state_idx >= compiled_.states.size()) return;

    const CompiledAnimState& st = compiled_.states[state_idx];
    const double eff_dt = static_cast<double>(std::max(dt, 0.0f)) * static_cast<double>(st.speed);

    if (st.source_kind == CompiledStateSourceKind::Clip) {
        const double prev_t = io_time;
        io_time += eff_dt;
        if (st.clip_index < clips.size()) {
            const AnimationClip& clip = clips[st.clip_index];
            clip.sample_pose(static_cast<float>(io_time), st.looping, out_pose);
            if (!out_morphs.empty()) {
                clip.sample_morph_weights(static_cast<float>(io_time), st.looping, out_morphs);
            }
            if (out_events && eff_dt > 0.0) {
                collect_compiled_events(st.clip_index, static_cast<float>(prev_t), static_cast<float>(io_time),
                                        st.looping, layer_index, entity, clips, *out_events);
            }
            if (out_rm && compiled_.root_motion_cfg.enabled && eff_dt > 0.0) {
                *out_rm = extract_clip_root_motion(
                    clip, skel, static_cast<float>(prev_t), static_cast<float>(io_time),
                    st.looping, compiled_.root_motion_cfg);
            }
        }
        return;
    }

    std::vector<BlendWeight> bw;
    float eff_dur = 1.0f;
    const float px = (st.param_x_index >= 0) ? params_[static_cast<size_t>(st.param_x_index)].float_val : 0.0f;
    const float py = (st.param_y_index >= 0) ? params_[static_cast<size_t>(st.param_y_index)].float_val : 0.0f;
    if (st.source_kind == CompiledStateSourceKind::BlendSpace1D) {
        st.blend_space_1d.evaluate_weights(px, bw);
        eff_dur = st.blend_space_1d.compute_effective_duration(bw, clips);
    } else {
        st.blend_space_2d.evaluate_weights(Float2{px, py}, bw);
        eff_dur = st.blend_space_2d.compute_effective_duration(bw, clips);
    }

    const double prev_phase = io_phase;
    const double dphase = (eff_dur > 1e-6f) ? (eff_dt / static_cast<double>(eff_dur)) : 0.0;
    const double next_phase_raw = prev_phase + dphase;
    io_time += eff_dt;
    if (st.looping) {
        io_phase = std::fmod(next_phase_raw, 1.0);
        if (io_phase < 0.0) io_phase += 1.0;
    } else {
        io_phase = std::clamp(next_phase_raw, 0.0, 1.0);
    }

    if (st.source_kind == CompiledStateSourceKind::BlendSpace1D) {
        st.blend_space_1d.sample(px, static_cast<float>(io_phase), st.looping, skel, clips, out_pose, out_morphs);
    } else {
        st.blend_space_2d.sample(Float2{px, py}, static_cast<float>(io_phase), st.looping, skel, clips, out_pose, out_morphs);
    }

    if (out_events && eff_dt > 0.0) {
        for (const BlendWeight& w : bw) {
            if (w.weight < st.event_weight_threshold || w.clip_index >= clips.size()) {
                continue;
            }
            const float dur = clips[w.clip_index].duration_sec;
            if (dur <= 1e-6f) continue;
            collect_compiled_events(w.clip_index,
                                    static_cast<float>(prev_phase * static_cast<double>(dur)),
                                    static_cast<float>(next_phase_raw * static_cast<double>(dur)),
                                    st.looping, layer_index, entity, clips, *out_events);
        }
    }

    if (out_rm && compiled_.root_motion_cfg.enabled && eff_dt > 0.0) {
        *out_rm = extract_blendspace_root_motion_local(
            bw, static_cast<float>(prev_phase), static_cast<float>(next_phase_raw),
            st.looping, skel, clips, compiled_.root_motion_cfg);
    }
}

void AnimGraphInstance::sample_state_at(uint32_t state_idx,
                                        double time_sec,
                                        double phase,
                                        const Skeleton& skel,
                                        std::span<const AnimationClip> clips,
                                        std::span<PoseTrs> out_pose,
                                        std::span<float> out_morphs) const {
    skel.fill_rest_pose(out_pose);
    if (state_idx >= compiled_.states.size()) return;
    const CompiledAnimState& st = compiled_.states[state_idx];
    if (st.source_kind == CompiledStateSourceKind::Clip) {
        if (st.clip_index < clips.size()) {
            clips[st.clip_index].sample_pose(static_cast<float>(time_sec), st.looping, out_pose);
            if (!out_morphs.empty()) {
                clips[st.clip_index].sample_morph_weights(static_cast<float>(time_sec), st.looping, out_morphs);
            }
        }
        return;
    }
    const float px = (st.param_x_index >= 0) ? params_[static_cast<size_t>(st.param_x_index)].float_val : 0.0f;
    const float py = (st.param_y_index >= 0) ? params_[static_cast<size_t>(st.param_y_index)].float_val : 0.0f;
    if (st.source_kind == CompiledStateSourceKind::BlendSpace1D) {
        st.blend_space_1d.sample(px, static_cast<float>(phase), st.looping, skel, clips, out_pose, out_morphs);
    } else {
        st.blend_space_2d.sample(Float2{px, py}, static_cast<float>(phase), st.looping, skel, clips, out_pose, out_morphs);
    }
}

void AnimGraphInstance::apply_overlay_layers(float dt,
                                             bool emit_events,
                                             const Skeleton& skel,
                                             std::span<const AnimationClip> clips,
                                             std::span<PoseTrs> io_pose,
                                             std::span<float> io_morphs,
                                             std::vector<FiredAnimEvent>* out_events,
                                             ecs::Entity entity) {
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>(skel.joint_count(), io_pose.size()));
    const size_t mcount = io_morphs.size();
    scratch_a_.resize(jcount);
    scratch_ref_.resize(jcount);
    scratch_morph_a_.resize(mcount);
    scratch_morph_ref_.resize(mcount);

    for (size_t li = 0; li < compiled_.overlay_layers.size(); ++li) {
        const CompiledAnimLayerOp& lop = compiled_.overlay_layers[li];
        LiveLayerState& lstate = layer_states_[li];

        float w = lop.default_weight;
        if (lop.weight_param_index >= 0 && static_cast<size_t>(lop.weight_param_index) < params_.size()) {
            w = params_[static_cast<size_t>(lop.weight_param_index)].float_val;
        }
        w = std::clamp(std::isfinite(w) ? w : 0.0f, 0.0f, 1.0f);
        lstate.weight = w;

        const double eff_dt = static_cast<double>(std::max(dt, 0.0f)) * static_cast<double>(lop.speed);
        skel.fill_rest_pose(scratch_a_);
        std::fill(scratch_morph_a_.begin(), scratch_morph_a_.end(), 0.0f);

        const bool want_ev = emit_events && out_events != nullptr && w > 1e-4f && eff_dt > 0.0;
        const uint32_t layer_idx = static_cast<uint32_t>(li + 1u);

        if (lop.source_kind == CompiledStateSourceKind::Clip) {
            const double prev_t = lstate.time_sec;
            lstate.time_sec += eff_dt;
            if (lop.clip_index < clips.size()) {
                clips[lop.clip_index].sample_pose(static_cast<float>(lstate.time_sec), lop.looping, scratch_a_);
                if (mcount > 0u) {
                    clips[lop.clip_index].sample_morph_weights(static_cast<float>(lstate.time_sec), lop.looping, scratch_morph_a_);
                }
                if (want_ev) {
                    collect_compiled_events(lop.clip_index, static_cast<float>(prev_t), static_cast<float>(lstate.time_sec),
                                            lop.looping, layer_idx, entity, clips, *out_events);
                }
            }
        } else {
            std::vector<BlendWeight> bw;
            float eff_dur = 1.0f;
            const float px = (lop.param_x_index >= 0) ? params_[static_cast<size_t>(lop.param_x_index)].float_val : 0.0f;
            const float py = (lop.param_y_index >= 0) ? params_[static_cast<size_t>(lop.param_y_index)].float_val : 0.0f;
            if (lop.source_kind == CompiledStateSourceKind::BlendSpace1D) {
                lop.blend_space_1d.evaluate_weights(px, bw);
                eff_dur = lop.blend_space_1d.compute_effective_duration(bw, clips);
            } else {
                lop.blend_space_2d.evaluate_weights(Float2{px, py}, bw);
                eff_dur = lop.blend_space_2d.compute_effective_duration(bw, clips);
            }
            const double prev_p = lstate.phase;
            const double next_raw = prev_p + ((eff_dur > 1e-6f) ? (eff_dt / static_cast<double>(eff_dur)) : 0.0);
            lstate.time_sec += eff_dt;
            if (lop.looping) {
                lstate.phase = std::fmod(next_raw, 1.0);
                if (lstate.phase < 0.0) lstate.phase += 1.0;
            } else {
                lstate.phase = std::clamp(next_raw, 0.0, 1.0);
            }
            if (lop.source_kind == CompiledStateSourceKind::BlendSpace1D) {
                lop.blend_space_1d.sample(px, static_cast<float>(lstate.phase), lop.looping, skel, clips, scratch_a_, scratch_morph_a_);
            } else {
                lop.blend_space_2d.sample(Float2{px, py}, static_cast<float>(lstate.phase), lop.looping, skel, clips, scratch_a_, scratch_morph_a_);
            }
            if (want_ev) {
                for (const BlendWeight& b : bw) {
                    if (b.weight < lop.event_weight_threshold || b.clip_index >= clips.size()) continue;
                    const float dur = clips[b.clip_index].duration_sec;
                    if (dur <= 1e-6f) continue;
                    collect_compiled_events(b.clip_index,
                                            static_cast<float>(prev_p * static_cast<double>(dur)),
                                            static_cast<float>(next_raw * static_cast<double>(dur)),
                                            lop.looping, layer_idx, entity, clips, *out_events);
                }
            }
        }

        if (w <= 1e-5f) {
            continue;
        }
        if (lop.additive) {
            skel.fill_rest_pose(scratch_ref_);
            std::fill(scratch_morph_ref_.begin(), scratch_morph_ref_.end(), 0.0f);
            if (lop.additive_ref_clip_index < clips.size()) {
                clips[lop.additive_ref_clip_index].sample_pose(0.0f, false, scratch_ref_);
                if (mcount > 0u) {
                    clips[lop.additive_ref_clip_index].sample_morph_weights(0.0f, false, scratch_morph_ref_);
                }
            }
            blend_additive_masked(io_pose, scratch_a_, scratch_ref_, w, lop.mask, io_pose);
            if (mcount > 0u) {
                blend_morph_weights_additive(io_morphs, scratch_morph_a_, scratch_morph_ref_, w, io_morphs);
            }
        } else {
            blend_poses_masked(io_pose, scratch_a_, w, lop.mask, io_pose);
            if (mcount > 0u) {
                blend_morph_weights(io_morphs, scratch_morph_a_, w, io_morphs);
            }
        }
    }
}

void AnimGraphInstance::solve_ik_only(const Skeleton& skel,
                                      std::span<const PoseTrs> base_pose,
                                      std::span<PoseTrs> out_pose,
                                      const Mat4& entity_world_matrix,
                                      const IkRaycastFn* raycast,
                                      float proc_ik_dt,
                                      const ecs::World* world) {
    if (base_pose.data() != out_pose.data()) {
        const size_t n = std::min(base_pose.size(), out_pose.size());
        std::copy_n(base_pose.begin(), n, out_pose.begin());
    }

    for (size_t i = 0; i < two_bone_iks_.size(); ++i) {
        TwoBoneIkParams p = two_bone_iks_[i];
        const int32_t wp = compiled_.two_bone_iks[i].weight_param_index;
        if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
            p.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
        }
        two_bone_results_[i] = solve_two_bone_ik(skel, out_pose, p);
    }
    for (size_t i = 0; i < fabrik_iks_.size(); ++i) {
        FabrikIkParams p = fabrik_iks_[i];
        const int32_t wp = compiled_.fabrik_iks[i].weight_param_index;
        if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
            p.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
        }
        fabrik_results_[i] = solve_fabrik_ik(skel, out_pose, p);
    }
    if (foot_placement_cfg_.has_value() && foot_placement_cfg_->enabled) {
        FootPlacementConfig cfg = *foot_placement_cfg_;
        if (compiled_.foot_placement_ik.has_value()) {
            const int32_t wp = compiled_.foot_placement_ik->weight_param_index;
            if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
                cfg.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
            }
        }
        const FootLockSolver* fl = motion_matcher_.has_value() ? &motion_matcher_->foot_lock() : nullptr;
        static const IkRaycastFn kEmptyRaycast{};
        foot_placement_result_ = FootPlacementSolver::solve(
            skel, out_pose, entity_world_matrix, cfg, foot_placement_state_,
            raycast ? *raycast : kEmptyRaycast, proc_ik_dt, fl);
    }
    for (size_t i = 0; i < aim_iks_.size(); ++i) {
        AimIkConfig cfg = aim_iks_[i];
        const int32_t wp = compiled_.aim_iks[i].weight_param_index;
        if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
            cfg.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
        }
        aim_ik_results_[i] = AimLookAtSolver::solve(
            skel, out_pose, entity_world_matrix, cfg, aim_ik_states_[i], proc_ik_dt);
    }
    for (size_t i = 0; i < hand_iks_.size(); ++i) {
        HandIkConfig cfg = hand_iks_[i];
        const int32_t wp = compiled_.hand_iks[i].weight_param_index;
        if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
            cfg.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
        }
        hand_ik_results_[i] = HandContactSolver::solve(
            skel, out_pose, entity_world_matrix, cfg, hand_ik_states_[i], proc_ik_dt, world);
    }
}

void AnimGraphInstance::step(float dt,
                             const Skeleton& skel,
                             std::span<const AnimationClip> clips,
                             const MorphTargetData* morph_targets,
                             std::span<PoseTrs> out_pose,
                             std::vector<float>& out_morph_weights,
                             RootMotionDelta& out_root_motion,
                             std::vector<FiredAnimEvent>* out_events,
                             ecs::Entity entity,
                             std::span<PoseTrs> out_base_pose,
                             const Mat4& entity_world_matrix,
                             const IkRaycastFn* raycast,
                             const ecs::World* world,
                             bool solve_procedural_ik) {
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>(skel.joint_count(), out_pose.size()));
    skel.fill_rest_pose(out_pose);

    const uint32_t mcount = (morph_targets && morph_targets->target_count > 0u) ? morph_targets->target_count : 0u;
    out_morph_weights.assign(mcount, 0.0f);
    if (mcount > 0u) {
        const size_t def_n = std::min<size_t>(mcount, morph_targets->default_weights.size());
        for (size_t i = 0; i < def_n; ++i) {
            out_morph_weights[i] = morph_targets->default_weights[i];
        }
    }
    out_root_motion = RootMotionDelta::identity();

    if (!valid_ || jcount == 0u) {
        if (!out_base_pose.empty()) {
            std::copy_n(out_pose.begin(), std::min(out_pose.size(), out_base_pose.size()), out_base_pose.begin());
        }
        return;
    }

    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    bool triggered_inertial_state_cut = false;

    // 1. Trigger eligible state transition when not already transitioning
    if (!in_transition_) {
        for (const CompiledAnimTransition& tr : compiled_.transitions) {
            if (can_transition(tr, clips)) {
                consume_transition_triggers(tr);
                if (compiled_.inertialize_enabled || tr.crossfade_sec <= 1e-6f) {
                    current_state_ = tr.to_state;
                    current_time_ = 0.0;
                    current_phase_ = 0.0;
                    triggered_inertial_state_cut = compiled_.inertialize_enabled;
                } else {
                    in_transition_ = true;
                    next_state_ = tr.to_state;
                    next_time_ = 0.0;
                    next_phase_ = 0.0;
                    transition_elapsed_ = 0.0;
                    transition_duration_ = static_cast<double>(tr.crossfade_sec);
                }
                break;
            }
        }
    }

    // 2. Evaluate active state (MotionMatch OR standard Clip/BlendSpace state + optional crossfade)
    const bool active_is_mm =
        !in_transition_ &&
        current_state_ < compiled_.states.size() &&
        compiled_.states[current_state_].source_kind == CompiledStateSourceKind::MotionMatch &&
        motion_matcher_.has_value() && motion_matcher_->is_valid();

    if (active_is_mm) {
        motion_matcher_->step(
            safe_dt, skel, clips, entity_world_matrix, out_pose,
            compiled_.inertialize_enabled ? &inertializer_ : nullptr,
            !foot_placement_cfg_.has_value(),
            triggered_inertial_state_cut);
        current_time_ = static_cast<double>(motion_matcher_->current_time_sec());
    } else if (!in_transition_) {
        evaluate_state(current_state_, safe_dt, current_time_, current_phase_,
                       skel, clips, out_pose, out_morph_weights,
                       &out_root_motion, out_events, entity, 0u);
        if (compiled_.inertialize_enabled) {
            if (triggered_inertial_state_cut && inertializer_.has_prev_pose) {
                scratch_a_.resize(jcount);
                sample_state_at(current_state_, std::max(0.0, current_time_ - static_cast<double>(safe_dt)),
                                current_phase_, skel, clips, scratch_a_, {});
                estimate_pose_velocities(scratch_a_, out_pose, (safe_dt > 1e-6f) ? safe_dt : (1.0f / 60.0f), scratch_vel_new_);
                inertializer_.inertialize_cut_from_history(out_pose, scratch_vel_new_, compiled_.inertialize_half_life_sec);
            }
            inertializer_.update_and_apply(safe_dt, out_pose);
        }
    } else {
        scratch_a_.resize(jcount);
        scratch_b_.resize(jcount);
        scratch_morph_a_ = out_morph_weights;
        scratch_morph_b_ = out_morph_weights;
        RootMotionDelta rm_a = RootMotionDelta::identity();
        RootMotionDelta rm_b = RootMotionDelta::identity();

        transition_elapsed_ += static_cast<double>(safe_dt);
        const float alpha = transition_alpha();

        evaluate_state(current_state_, safe_dt, current_time_, current_phase_,
                       skel, clips, scratch_a_, scratch_morph_a_,
                       &rm_a, (alpha < 0.5f) ? out_events : nullptr, entity, 0u);
        evaluate_state(next_state_, safe_dt, next_time_, next_phase_,
                       skel, clips, scratch_b_, scratch_morph_b_,
                       &rm_b, (alpha >= 0.5f) ? out_events : nullptr, entity, 0u);

        blend_poses(scratch_a_, scratch_b_, alpha, out_pose);
        if (mcount > 0u) {
            blend_morph_weights(scratch_morph_a_, scratch_morph_b_, alpha, out_morph_weights);
        }
        out_root_motion = blend_root_motion(rm_a, rm_b, alpha);

        if (transition_elapsed_ >= transition_duration_) {
            current_state_ = next_state_;
            current_time_ = next_time_;
            current_phase_ = next_phase_;
            in_transition_ = false;
            transition_elapsed_ = 0.0;
            transition_duration_ = 0.0;
        }
        if (compiled_.inertialize_enabled) {
            inertializer_.update_and_apply(safe_dt, out_pose);
        }
    }

    // 3. Apply downstream LayeredMask & AdditiveBlend layers in topological order
    apply_overlay_layers(safe_dt, true, skel, clips, out_pose, out_morph_weights, out_events, entity);

    // 4. Strip extracted root motion from pose so mesh doesn't double-move
    if (compiled_.root_motion_cfg.enabled && compiled_.root_motion_cfg.zero_extracted_in_pose) {
        strip_root_motion_from_pose(out_pose, skel, compiled_.root_motion_cfg);
    }

    // Save pre-IK base pose for post-physics IK refresh
    if (!out_base_pose.empty()) {
        std::copy_n(out_pose.begin(), std::min(out_pose.size(), out_base_pose.size()), out_base_pose.begin());
    }

    // 5. Solve compiled TwoBoneIK & FabrikIK (and Procedural IK unless deferred to PostPhysics)
    if (solve_procedural_ik) {
        solve_ik_only(skel, out_pose, out_pose, entity_world_matrix, raycast, safe_dt, world);
    } else {
        for (size_t i = 0; i < two_bone_iks_.size(); ++i) {
            TwoBoneIkParams p = two_bone_iks_[i];
            const int32_t wp = compiled_.two_bone_iks[i].weight_param_index;
            if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
                p.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
            }
            two_bone_results_[i] = solve_two_bone_ik(skel, out_pose, p);
        }
        for (size_t i = 0; i < fabrik_iks_.size(); ++i) {
            FabrikIkParams p = fabrik_iks_[i];
            const int32_t wp = compiled_.fabrik_iks[i].weight_param_index;
            if (wp >= 0 && static_cast<size_t>(wp) < params_.size()) {
                p.weight = std::clamp(params_[static_cast<size_t>(wp)].float_val, 0.0f, 1.0f);
            }
            fabrik_results_[i] = solve_fabrik_ik(skel, out_pose, p);
        }
    }
}

void AnimGraphInstance::evaluate_current_pose(const Skeleton& skel,
                                              std::span<const AnimationClip> clips,
                                              const MorphTargetData* morph_targets,
                                              std::span<PoseTrs> out_pose,
                                              std::vector<float>& out_morph_weights,
                                              std::span<PoseTrs> out_base_pose,
                                              const Mat4& entity_world_matrix,
                                              const IkRaycastFn* raycast,
                                              const ecs::World* world) {
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>(skel.joint_count(), out_pose.size()));
    skel.fill_rest_pose(out_pose);

    const uint32_t mcount = (morph_targets && morph_targets->target_count > 0u) ? morph_targets->target_count : 0u;
    out_morph_weights.assign(mcount, 0.0f);
    if (mcount > 0u) {
        const size_t def_n = std::min<size_t>(mcount, morph_targets->default_weights.size());
        for (size_t i = 0; i < def_n; ++i) {
            out_morph_weights[i] = morph_targets->default_weights[i];
        }
    }
    if (!valid_ || jcount == 0u) {
        if (!out_base_pose.empty()) {
            std::copy_n(out_pose.begin(), std::min(out_pose.size(), out_base_pose.size()), out_base_pose.begin());
        }
        return;
    }

    const bool active_is_mm =
        !in_transition_ &&
        current_state_ < compiled_.states.size() &&
        compiled_.states[current_state_].source_kind == CompiledStateSourceKind::MotionMatch &&
        motion_matcher_.has_value() && motion_matcher_->is_valid();

    if (active_is_mm) {
        motion_matcher_->evaluate_current_pose(skel, clips, out_pose, entity_world_matrix, false);
    } else if (!in_transition_) {
        sample_state_at(current_state_, current_time_, current_phase_, skel, clips, out_pose, out_morph_weights);
    } else {
        scratch_a_.resize(jcount);
        scratch_b_.resize(jcount);
        scratch_morph_a_ = out_morph_weights;
        scratch_morph_b_ = out_morph_weights;

        sample_state_at(current_state_, current_time_, current_phase_, skel, clips, scratch_a_, scratch_morph_a_);
        sample_state_at(next_state_, next_time_, next_phase_, skel, clips, scratch_b_, scratch_morph_b_);

        const float alpha = transition_alpha();
        blend_poses(scratch_a_, scratch_b_, alpha, out_pose);
        if (mcount > 0u) {
            blend_morph_weights(scratch_morph_a_, scratch_morph_b_, alpha, out_morph_weights);
        }
    }

    if (compiled_.inertialize_enabled && inertializer_.active) {
        inertializer_.apply_offsets(out_pose);
    }

    // Apply MotionMatcher FootLock IK after inertializer (exact same order as step()) when FootPlacementIK is absent
    if (active_is_mm && !foot_placement_cfg_.has_value() && motion_matcher_->foot_lock().config.enabled) {
        FootLockSolver fl_copy = motion_matcher_->foot_lock();
        fl_copy.update_and_solve(
            0.0f, motion_matcher_->left_foot_planted(), motion_matcher_->right_foot_planted(),
            entity_world_matrix, skel, out_pose, true);
    }

    apply_overlay_layers(0.0f, false, skel, clips, out_pose, out_morph_weights, nullptr, ecs::Entity::null());

    if (compiled_.root_motion_cfg.enabled && compiled_.root_motion_cfg.zero_extracted_in_pose) {
        strip_root_motion_from_pose(out_pose, skel, compiled_.root_motion_cfg);
    }
    if (!out_base_pose.empty()) {
        std::copy_n(out_pose.begin(), std::min(out_pose.size(), out_base_pose.size()), out_base_pose.begin());
    }
    solve_ik_only(skel, out_pose, out_pose, entity_world_matrix, raycast, 0.0f, world);
}

void AnimGraphInstance::scrub_to(float time_sec,
                                 const Skeleton& skel,
                                 std::span<const AnimationClip> clips,
                                 const MorphTargetData* morph_targets,
                                 std::span<PoseTrs> out_pose,
                                 std::vector<float>& out_morph_weights,
                                 std::span<PoseTrs> out_base_pose) {
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>(skel.joint_count(), out_pose.size()));
    skel.fill_rest_pose(out_pose);

    const uint32_t mcount = (morph_targets && morph_targets->target_count > 0u) ? morph_targets->target_count : 0u;
    out_morph_weights.assign(mcount, 0.0f);
    if (mcount > 0u) {
        const size_t def_n = std::min<size_t>(mcount, morph_targets->default_weights.size());
        for (size_t i = 0; i < def_n; ++i) {
            out_morph_weights[i] = morph_targets->default_weights[i];
        }
    }
    if (!valid_ || jcount == 0u) {
        return;
    }

    const double safe_t = std::isfinite(time_sec) ? std::max(0.0, static_cast<double>(time_sec)) : 0.0;
    const float dur = eval_state_duration(current_state_, clips);
    const bool st_loop = (current_state_ < compiled_.states.size()) ? compiled_.states[current_state_].looping : true;
    current_time_ = safe_t;
    if (dur > 1e-6f) {
        const double raw_p = safe_t / static_cast<double>(dur);
        current_phase_ = st_loop ? std::fmod(raw_p, 1.0) : std::clamp(raw_p, 0.0, 1.0);
    } else {
        current_phase_ = 0.0;
    }
    in_transition_ = false;
    transition_elapsed_ = 0.0;
    transition_duration_ = 0.0;

    sample_state_at(current_state_, current_time_, current_phase_, skel, clips, out_pose, out_morph_weights);

    for (size_t li = 0; li < layer_states_.size(); ++li) {
        layer_states_[li].time_sec = safe_t;
        const CompiledAnimLayerOp& lop = compiled_.overlay_layers[li];
        float ldur = 1.0f;
        if (lop.source_kind == CompiledStateSourceKind::Clip) {
            if (lop.clip_index < clips.size() && clips[lop.clip_index].duration_sec > 1e-6f) {
                ldur = clips[lop.clip_index].duration_sec;
            }
        } else {
            std::vector<BlendWeight> bw;
            const float px = (lop.param_x_index >= 0) ? params_[static_cast<size_t>(lop.param_x_index)].float_val : 0.0f;
            const float py = (lop.param_y_index >= 0) ? params_[static_cast<size_t>(lop.param_y_index)].float_val : 0.0f;
            if (lop.source_kind == CompiledStateSourceKind::BlendSpace1D) {
                lop.blend_space_1d.evaluate_weights(px, bw);
                ldur = lop.blend_space_1d.compute_effective_duration(bw, clips);
            } else {
                lop.blend_space_2d.evaluate_weights(Float2{px, py}, bw);
                ldur = lop.blend_space_2d.compute_effective_duration(bw, clips);
            }
            if (ldur <= 1e-6f) ldur = 1.0f;
        }
        const double raw_lp = safe_t / static_cast<double>(ldur);
        layer_states_[li].phase = lop.looping ? std::fmod(raw_lp, 1.0) : std::clamp(raw_lp, 0.0, 1.0);
    }
    apply_overlay_layers(0.0f, false, skel, clips, out_pose, out_morph_weights, nullptr, ecs::Entity::null());

    if (compiled_.root_motion_cfg.enabled && compiled_.root_motion_cfg.zero_extracted_in_pose) {
        strip_root_motion_from_pose(out_pose, skel, compiled_.root_motion_cfg);
    }
    if (!out_base_pose.empty()) {
        std::copy_n(out_pose.begin(), std::min(out_pose.size(), out_base_pose.size()), out_base_pose.begin());
    }
    solve_ik_only(skel, out_pose, out_pose);
}

AnimGraphRuntimeSnapshot AnimGraphInstance::capture_snapshot() const {
    AnimGraphRuntimeSnapshot snap{};
    snap.current_state = current_state_;
    snap.next_state = next_state_;
    snap.in_transition = in_transition_;
    snap.current_time_sec = current_time_;
    snap.current_phase = current_phase_;
    snap.next_time_sec = next_time_;
    snap.next_phase = next_phase_;
    snap.transition_elapsed = transition_elapsed_;
    snap.transition_duration = transition_duration_;

    snap.layers.reserve(layer_states_.size());
    for (const LiveLayerState& ls : layer_states_) {
        snap.layers.push_back(AnimGraphRuntimeSnapshot::LayerSnap{
            ls.time_sec,
            ls.phase,
            ls.weight
        });
    }
    snap.params.reserve(params_.size());
    for (const LiveParam& lp : params_) {
        snap.params.push_back(AnimGraphRuntimeSnapshot::ParamSnap{
            lp.float_val, lp.int_val, lp.bool_val, lp.trigger_pending
        });
    }
    snap.two_bone_iks.reserve(two_bone_iks_.size());
    for (const TwoBoneIkParams& ik : two_bone_iks_) {
        snap.two_bone_iks.push_back(AnimGraphRuntimeSnapshot::TwoBoneIkSnap{
            ik.target_pos.to_float3(),
            ik.pole_target.to_float3(),
            ik.use_pole_target,
            ik.weight
        });
    }
    snap.fabrik_iks.reserve(fabrik_iks_.size());
    for (const FabrikIkParams& ik : fabrik_iks_) {
        snap.fabrik_iks.push_back(AnimGraphRuntimeSnapshot::FabrikIkSnap{
            ik.target_pos.to_float3(),
            ik.weight
        });
    }
    if (motion_matcher_.has_value()) {
        snap.motion_matcher = motion_matcher_->capture_snapshot();
    }
    if (compiled_.inertialize_enabled) {
        snap.inertializer = inertializer_;
    }
    if (foot_placement_cfg_.has_value()) {
        snap.foot_placement_state = foot_placement_state_;
    }
    snap.aim_ik_targets.reserve(aim_iks_.size());
    for (const AimIkConfig& cfg : aim_iks_) {
        snap.aim_ik_targets.push_back(AnimGraphRuntimeSnapshot::AimIkTargetSnap{
            cfg.target_world_pos,
            cfg.weight
        });
    }
    snap.aim_ik_states = aim_ik_states_;
    snap.hand_ik_targets.reserve(hand_iks_.size());
    for (const HandIkConfig& cfg : hand_iks_) {
        snap.hand_ik_targets.push_back(AnimGraphRuntimeSnapshot::HandIkTargetSnap{
            cfg.target_world_pos,
            cfg.target_world_rot,
            cfg.engage,
            cfg.weight
        });
    }
    snap.hand_ik_states = hand_ik_states_;
    return snap;
}

void AnimGraphInstance::restore_snapshot(const AnimGraphRuntimeSnapshot& snap) noexcept {
    if (!valid_) return;
    current_state_ = (snap.current_state < compiled_.states.size()) ? snap.current_state : 0u;
    next_state_ = (snap.next_state < compiled_.states.size()) ? snap.next_state : 0u;
    in_transition_ = snap.in_transition && (snap.next_state < compiled_.states.size());
    current_time_ = std::isfinite(snap.current_time_sec) ? snap.current_time_sec : 0.0;
    current_phase_ = std::isfinite(snap.current_phase) ? snap.current_phase : 0.0;
    next_time_ = std::isfinite(snap.next_time_sec) ? snap.next_time_sec : 0.0;
    next_phase_ = std::isfinite(snap.next_phase) ? snap.next_phase : 0.0;
    transition_elapsed_ = std::isfinite(snap.transition_elapsed) ? snap.transition_elapsed : 0.0;
    transition_duration_ = std::isfinite(snap.transition_duration) ? snap.transition_duration : 0.0;

    const size_t ln = std::min(layer_states_.size(), snap.layers.size());
    for (size_t i = 0; i < ln; ++i) {
        layer_states_[i].time_sec = std::isfinite(snap.layers[i].time_sec) ? snap.layers[i].time_sec : 0.0;
        layer_states_[i].phase = std::isfinite(snap.layers[i].phase) ? snap.layers[i].phase : 0.0;
        layer_states_[i].weight = std::isfinite(snap.layers[i].weight) ? std::clamp(snap.layers[i].weight, 0.0f, 1.0f) : 1.0f;
    }
    const size_t pn = std::min(params_.size(), snap.params.size());
    for (size_t i = 0; i < pn; ++i) {
        params_[i].float_val = std::isfinite(snap.params[i].float_val) ? snap.params[i].float_val : 0.0f;
        params_[i].int_val = snap.params[i].int_val;
        params_[i].bool_val = snap.params[i].bool_val;
        params_[i].trigger_pending = snap.params[i].trigger_pending;
    }
    const size_t tbn = std::min(two_bone_iks_.size(), snap.two_bone_iks.size());
    for (size_t i = 0; i < tbn; ++i) {
        const auto& src = snap.two_bone_iks[i];
        two_bone_iks_[i].target_pos = Vec3(src.target_pos);
        two_bone_iks_[i].pole_target = Vec3(src.pole_target);
        two_bone_iks_[i].use_pole_target = src.has_pole_target;
        two_bone_iks_[i].weight = std::isfinite(src.weight) ? std::clamp(src.weight, 0.0f, 1.0f) : 1.0f;
    }
    const size_t fbn = std::min(fabrik_iks_.size(), snap.fabrik_iks.size());
    for (size_t i = 0; i < fbn; ++i) {
        const auto& src = snap.fabrik_iks[i];
        fabrik_iks_[i].target_pos = Vec3(src.target_pos);
        fabrik_iks_[i].weight = std::isfinite(src.weight) ? std::clamp(src.weight, 0.0f, 1.0f) : 1.0f;
    }
    if (motion_matcher_.has_value()) {
        if (snap.motion_matcher.has_value()) {
            motion_matcher_->restore_snapshot(*snap.motion_matcher);
        } else {
            // Reset to clean compiled default so stale MotionMatch state never survives older saves
            motion_matcher_.reset();
            for (const CompiledAnimState& st : compiled_.states) {
                if (st.source_kind == CompiledStateSourceKind::MotionMatch && st.motion_db && st.motion_db->is_valid()) {
                    MotionMatcherInstance mm(st.motion_db);
                    mm.set_search_interval(st.search_interval_sec);
                    mm.set_continue_cost_bias(st.continue_cost_bias);
                    mm.set_weights(st.motion_weights);
                    mm.foot_lock().config = st.foot_lock_cfg;
                    mm.set_inertialization(compiled_.inertialize_enabled, compiled_.inertialize_half_life_sec);
                    motion_matcher_.emplace(std::move(mm));
                    break;
                }
            }
        }
    }
    if (compiled_.inertialize_enabled) {
        if (snap.inertializer.has_value()) {
            inertializer_ = *snap.inertializer;
        } else {
            inertializer_.reset(0u);
            inertializer_.enabled = compiled_.inertialize_enabled;
            inertializer_.mode = compiled_.inertialize_mode;
            inertializer_.half_life_sec = compiled_.inertialize_half_life_sec;
            inertializer_.duration_sec = std::max(compiled_.inertialize_half_life_sec * 2.5f, 0.05f);
        }
    }
    if (foot_placement_cfg_.has_value()) {
        if (snap.foot_placement_state.has_value()) {
            foot_placement_state_ = *snap.foot_placement_state;
        } else {
            foot_placement_state_.reset();
        }
        foot_placement_result_ = FootPlacementResult{};
    }
    for (size_t i = 0; i < aim_iks_.size(); ++i) {
        if (i < snap.aim_ik_targets.size()) {
            const auto& src = snap.aim_ik_targets[i];
            if (std::isfinite(src.target_world_pos.x) && std::isfinite(src.target_world_pos.y) && std::isfinite(src.target_world_pos.z)) {
                aim_iks_[i].target_world_pos = src.target_world_pos;
            }
            aim_iks_[i].weight = std::isfinite(src.weight) ? std::clamp(src.weight, 0.0f, 1.0f) : compiled_.aim_iks[i].config.weight;
        } else if (i < compiled_.aim_iks.size()) {
            aim_iks_[i] = compiled_.aim_iks[i].config;
        }
        if (i < snap.aim_ik_states.size()) {
            aim_ik_states_[i] = snap.aim_ik_states[i];
        } else {
            aim_ik_states_[i].reset();
        }
        if (i < aim_ik_results_.size()) {
            aim_ik_results_[i] = AimIkResult{};
        }
    }
    for (size_t i = 0; i < hand_iks_.size(); ++i) {
        if (i < snap.hand_ik_targets.size()) {
            const auto& src = snap.hand_ik_targets[i];
            if (std::isfinite(src.target_world_pos.x) && std::isfinite(src.target_world_pos.y) && std::isfinite(src.target_world_pos.z)) {
                hand_iks_[i].target_world_pos = src.target_world_pos;
            }
            if (std::isfinite(src.target_world_rot.x) && std::isfinite(src.target_world_rot.y) &&
                std::isfinite(src.target_world_rot.z) && std::isfinite(src.target_world_rot.w)) {
                hand_iks_[i].target_world_rot = src.target_world_rot.normalized();
            }
            hand_iks_[i].engage = src.engage;
            hand_iks_[i].weight = std::isfinite(src.weight) ? std::clamp(src.weight, 0.0f, 1.0f) : compiled_.hand_iks[i].config.weight;
        } else if (i < compiled_.hand_iks.size()) {
            hand_iks_[i] = compiled_.hand_iks[i].config;
        }
        if (i < snap.hand_ik_states.size()) {
            hand_ik_states_[i] = snap.hand_ik_states[i];
        } else {
            hand_ik_states_[i].reset();
        }
        if (i < hand_ik_results_.size()) {
            hand_ik_results_[i] = HandIkResult{};
        }
    }
}

uint64_t AnimGraphInstance::compute_state_hash() const noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    auto mix_u8 = [](uint64_t& h, uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint64_t& h, uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t& h, uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](uint64_t& h, float v) noexcept {
        if (v == 0.0f) {
            v = 0.0f;
        }
        mix_u32(h, std::bit_cast<uint32_t>(v));
    };
    auto mix_f64 = [&](uint64_t& h, double v) noexcept {
        if (v == 0.0) {
            v = 0.0;
        }
        mix_u64(h, std::bit_cast<uint64_t>(v));
    };

    uint64_t h = kFnv1a64OffsetBasis;
    mix_u8(h, valid_ ? 1u : 0u);
    if (!valid_) {
        return h;
    }
    mix_u64(h, compiled_.graph_hash);
    mix_u32(h, current_state_);
    mix_f64(h, current_time_);
    mix_f64(h, current_phase_);
    mix_u8(h, in_transition_ ? 1u : 0u);
    mix_u32(h, next_state_);
    mix_f64(h, next_time_);
    mix_f64(h, next_phase_);
    mix_f64(h, transition_elapsed_);
    mix_f64(h, transition_duration_);

    mix_u64(h, static_cast<uint64_t>(params_.size()));
    for (const LiveParam& lp : params_) {
        mix_u8(h, static_cast<uint8_t>(lp.type));
        mix_f32(h, lp.float_val);
        mix_u32(h, static_cast<uint32_t>(lp.int_val));
        mix_u8(h, lp.bool_val ? 1u : 0u);
        mix_u8(h, lp.trigger_pending ? 1u : 0u);
    }

    mix_u64(h, static_cast<uint64_t>(layer_states_.size()));
    for (const LiveLayerState& ls : layer_states_) {
        mix_f64(h, ls.time_sec);
        mix_f64(h, ls.phase);
        mix_f32(h, ls.weight);
    }

    mix_u64(h, static_cast<uint64_t>(two_bone_iks_.size()));
    for (const TwoBoneIkParams& ik : two_bone_iks_) {
        mix_f32(h, ik.target_pos.x);
        mix_f32(h, ik.target_pos.y);
        mix_f32(h, ik.target_pos.z);
        mix_f32(h, ik.weight);
    }
    mix_u64(h, static_cast<uint64_t>(fabrik_iks_.size()));
    for (const FabrikIkParams& ik : fabrik_iks_) {
        mix_f32(h, ik.target_pos.x);
        mix_f32(h, ik.target_pos.y);
        mix_f32(h, ik.target_pos.z);
        mix_f32(h, ik.weight);
    }

    if (motion_matcher_.has_value()) {
        mix_u8(h, 1u);
        mix_u64(h, motion_matcher_->compute_state_hash());
    }
    if (compiled_.inertialize_enabled) {
        mix_u8(h, 2u);
        mix_u64(h, inertializer_.compute_state_hash());
    }
    if (foot_placement_cfg_.has_value()) {
        mix_u8(h, 3u);
        mix_u64(h, foot_placement_state_.compute_state_hash());
    }
    if (!aim_ik_states_.empty()) {
        mix_u8(h, 4u);
        mix_u64(h, static_cast<uint64_t>(aim_ik_states_.size()));
        for (size_t i = 0; i < aim_ik_states_.size(); ++i) {
            mix_f32(h, aim_iks_[i].target_world_pos.x);
            mix_f32(h, aim_iks_[i].target_world_pos.y);
            mix_f32(h, aim_iks_[i].target_world_pos.z);
            mix_f32(h, aim_iks_[i].weight);
            mix_u64(h, aim_ik_states_[i].compute_state_hash());
        }
    }
    if (!hand_ik_states_.empty()) {
        mix_u8(h, 5u);
        mix_u64(h, static_cast<uint64_t>(hand_ik_states_.size()));
        for (size_t i = 0; i < hand_ik_states_.size(); ++i) {
            mix_f32(h, hand_iks_[i].target_world_pos.x);
            mix_f32(h, hand_iks_[i].target_world_pos.y);
            mix_f32(h, hand_iks_[i].target_world_pos.z);
            mix_f32(h, hand_iks_[i].target_world_rot.x);
            mix_f32(h, hand_iks_[i].target_world_rot.y);
            mix_f32(h, hand_iks_[i].target_world_rot.z);
            mix_f32(h, hand_iks_[i].target_world_rot.w);
            mix_u8(h, hand_iks_[i].engage ? 1u : 0u);
            mix_f32(h, hand_iks_[i].weight);
            mix_u64(h, hand_ik_states_[i].compute_state_hash());
        }
    }

    return h;
}

} // namespace stratum::animation
