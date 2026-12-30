#include "stratum/scene/material_graph.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/shader_cache.hpp"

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
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::scene {

namespace {

bool is_finite_f2(Float2 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool is_finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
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
    if (!std::isfinite(v)) {
        return "0.0";
    }
    if (std::abs(v) < 1e-7f) {
        return "0.0";
    }
    std::string s = std::format("{:.6f}", v);
    while (s.size() > 3u && s.back() == '0' && s[s.size() - 2u] != '.') {
        s.pop_back();
    }
    return s;
}

std::string fmt_glsl_f(float v) {
    const std::string s = fmt_f(v);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        return s + ".0";
    }
    return s;
}

std::string_view alpha_mode_str(uint8_t mode) noexcept {
    switch (mode) {
        case 1u: return "mask";
        case 2u: return "blend";
        case 0u:
        default: return "opaque";
    }
}

bool parse_alpha_mode_str(std::string_view sv, uint8_t& out) noexcept {
    if (sv == "opaque") { out = 0u; return true; }
    if (sv == "mask")   { out = 1u; return true; }
    if (sv == "blend")  { out = 2u; return true; }
    return false;
}

uint64_t hash_u64(uint64_t seed, uint64_t v) noexcept {
    return hash_bytes(&v, sizeof(v), seed);
}

uint64_t hash_f32(uint64_t seed, float v) noexcept {
    const float norm = (v == 0.0f) ? 0.0f : v;
    uint32_t bits = 0;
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

// Pure-CPU procedural noise mirrors matching emitted GLSL helpers for deterministic CPU baking
float cpu_fract(float x) noexcept {
    return x - std::floor(x);
}

float cpu_hash21(Float2 p) noexcept {
    Float3 p3{cpu_fract(p.x * 0.1031f), cpu_fract(p.y * 0.1031f), cpu_fract(p.x * 0.1031f)};
    const float d = p3.x * (p3.y + 33.33f) + p3.y * (p3.z + 33.33f) + p3.z * (p3.x + 33.33f);
    p3.x += d;
    p3.y += d;
    p3.z += d;
    return cpu_fract((p3.x + p3.y) * p3.z);
}

Float2 cpu_hash22(Float2 p) noexcept {
    Float3 p3{cpu_fract(p.x * 0.1031f), cpu_fract(p.y * 0.1030f), cpu_fract(p.x * 0.0973f)};
    const float d = p3.x * (p3.y + 33.33f) + p3.y * (p3.z + 33.33f) + p3.z * (p3.x + 33.33f);
    p3.x += d;
    p3.y += d;
    p3.z += d;
    return Float2{cpu_fract((p3.x + p3.y) * p3.z), cpu_fract((p3.x + p3.z) * p3.y)};
}

float cpu_value_noise(Float2 p) noexcept {
    const float ix = std::floor(p.x);
    const float iy = std::floor(p.y);
    const float fx = p.x - ix;
    const float fy = p.y - iy;
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float a = cpu_hash21(Float2{ix, iy});
    const float b = cpu_hash21(Float2{ix + 1.0f, iy});
    const float c = cpu_hash21(Float2{ix, iy + 1.0f});
    const float d = cpu_hash21(Float2{ix + 1.0f, iy + 1.0f});
    const float ab = a + (b - a) * ux;
    const float cd = c + (d - c) * ux;
    return ab + (cd - ab) * uy;
}

float cpu_fbm_noise(Float2 p, uint32_t octaves, float lacunarity, float gain) noexcept {
    const uint32_t oct = std::clamp(octaves, 1u, 8u);
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    float freq = 1.0f;
    for (uint32_t i = 0u; i < oct; ++i) {
        sum += amp * cpu_value_noise(Float2{p.x * freq, p.y * freq});
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return (norm > 1e-5f) ? (sum / norm) : 0.0f;
}

Float3 cpu_voronoi_noise(Float2 p, float jitter) noexcept {
    const float nx = std::floor(p.x);
    const float ny = std::floor(p.y);
    const float fx = p.x - nx;
    const float fy = p.y - ny;
    const float jcl = std::clamp(jitter, 0.0f, 1.0f);
    float md1 = 8.0f;
    float md2 = 8.0f;
    float cid = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const float gx = static_cast<float>(i);
            const float gy = static_cast<float>(j);
            const Float2 o = cpu_hash22(Float2{nx + gx, ny + gy});
            const float rx = gx + o.x * jcl - fx;
            const float ry = gy + o.y * jcl - fy;
            const float d = rx * rx + ry * ry;
            if (d < md1) {
                md2 = md1;
                md1 = d;
                cid = cpu_hash21(Float2{nx + gx, ny + gy});
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    const float f1 = std::sqrt(std::max(md1, 0.0f));
    const float f2 = std::sqrt(std::max(md2, 0.0f));
    return Float3{f1, cid, std::max(f2 - f1, 0.0f)};
}

std::string_view canonical_input_pin_name(MaterialNodeKind kind, std::string_view pin_name) noexcept {
    if (kind == MaterialNodeKind::MasterPBR && pin_name == "Subsurface") {
        return "SubsurfaceWeight";
    }
    return pin_name;
}

bool is_parameter_node(const MaterialNode& n) noexcept {
    if (n.kind == MaterialNodeKind::ScalarParam ||
        n.kind == MaterialNodeKind::Vec3Param ||
        n.kind == MaterialNodeKind::ColorParam) {
        return true;
    }
    if ((n.kind == MaterialNodeKind::ConstantFloat ||
         n.kind == MaterialNodeKind::ConstantVec3 ||
         n.kind == MaterialNodeKind::ConstantColor) &&
        !n.param_name.empty()) {
        return true;
    }
    return false;
}

std::string resolved_param_name(const MaterialNode& n) {
    return !n.param_name.empty() ? n.param_name : n.name;
}

MaterialPinType parameter_node_pin_type(const MaterialNode& n) noexcept {
    if (n.kind == MaterialNodeKind::ScalarParam || n.kind == MaterialNodeKind::ConstantFloat) {
        return MaterialPinType::Float;
    }
    if (n.kind == MaterialNodeKind::Vec3Param || n.kind == MaterialNodeKind::ConstantVec3) {
        return MaterialPinType::Vec3;
    }
    return MaterialPinType::Vec4;
}

// Sanitizes arbitrary user text for single-line GLSL `//` comments so it can NEVER
// inject newlines, control bytes, or trailing backslashes (GLSL line-splicing).
std::string sanitize_glsl_comment(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        if (c < 0x20u || c >= 0x7Fu || c == '\\') {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

bool node_uses_texture_slot(MaterialNodeKind kind) noexcept {
    return kind == MaterialNodeKind::TextureSample ||
           kind == MaterialNodeKind::TriplanarSample ||
           kind == MaterialNodeKind::ParallaxBump;
}

// --- Minimal deterministic lexer for .stmat text DSL ---

struct StmatLexer {
    std::string_view src;
    size_t pos = 0;
    uint32_t line = 1;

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
            char c = src[pos++];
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
        uint32_t val = 0;
        const auto [ptr, ec] = std::from_chars(src.data() + start, src.data() + pos, val);
        if (ec != std::errc{} || ptr != src.data() + pos) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: invalid uint32 literal", line)));
        }
        return val;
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

    Result<Float4> read_float4() {
        if (!consume('[')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '['", line)));
        }
        auto x = read_float(); if (!x) return std::unexpected(x.error());
        (void)consume(',');
        auto y = read_float(); if (!y) return std::unexpected(y.error());
        (void)consume(',');
        auto z = read_float(); if (!z) return std::unexpected(z.error());
        float w = 1.0f;
        if (consume(',')) {
            auto wr = read_float(); if (!wr) return std::unexpected(wr.error());
            w = *wr;
        }
        if (!consume(']')) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ']'", line)));
        }
        return Float4{*x, *y, *z, w};
    }
};

bool find_pin(const std::vector<MaterialPinDesc>& pins,
              std::string_view pin_name,
              bool want_output,
              MaterialPinDesc& out,
              MaterialNodeKind kind = MaterialNodeKind::ConstantFloat) noexcept {
    const std::string_view lookup = want_output ? pin_name : canonical_input_pin_name(kind, pin_name);
    for (const MaterialPinDesc& p : pins) {
        if (p.is_output == want_output && p.name == lookup) {
            out = p;
            return true;
        }
    }
    return false;
}

bool is_vec_like(MaterialPinType t) noexcept {
    return t == MaterialPinType::Vec3 || t == MaterialPinType::Vec4;
}

bool is_poly_node(const MaterialNode& node) noexcept {
    if (node.kind == MaterialNodeKind::Lerp ||
        node.kind == MaterialNodeKind::Smoothstep ||
        node.kind == MaterialNodeKind::Remap ||
        node.kind == MaterialNodeKind::OneMinus ||
        node.kind == MaterialNodeKind::Saturate) {
        return true;
    }
    if (node.kind == MaterialNodeKind::Math) {
        return node.math_op != MaterialMathOp::Dot && node.math_op != MaterialMathOp::Normalize;
    }
    return false;
}

bool is_poly_input(const MaterialNode& node, std::string_view pin_name) noexcept {
    if (node.kind == MaterialNodeKind::Lerp) {
        return pin_name == "a" || pin_name == "b";
    }
    if (node.kind == MaterialNodeKind::Math) {
        if (node.math_op == MaterialMathOp::Dot || node.math_op == MaterialMathOp::Normalize) {
            return false;
        }
        return pin_name == "a" || pin_name == "b" || pin_name == "c";
    }
    if (node.kind == MaterialNodeKind::Smoothstep) {
        return pin_name == "x" || pin_name == "edge0" || pin_name == "edge1";
    }
    if (node.kind == MaterialNodeKind::Remap) {
        return pin_name == "x" || pin_name == "in_min" || pin_name == "in_max" ||
               pin_name == "out_min" || pin_name == "out_max";
    }
    if (node.kind == MaterialNodeKind::OneMinus || node.kind == MaterialNodeKind::Saturate) {
        return pin_name == "x";
    }
    return false;
}

struct AnalyzedGraph {
    std::unordered_map<uint32_t, const MaterialNode*> node_by_id;
    std::vector<uint32_t> topo_order;
    std::unordered_map<uint32_t, std::unordered_map<std::string, const MaterialLink*>> incoming;
    std::unordered_map<uint32_t, MaterialPinType> inferred_output_type; // for polymorphic 'out'
    uint32_t master_node_id = 0;
};

Result<AnalyzedGraph> analyze_and_validate(const MaterialGraph& graph) {
    if (graph.version == 0u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MaterialGraph version must be >= 1"));
    }
    if (graph.version > kCurrentMaterialGraphVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported MaterialGraph version {} (max {})",
                        graph.version, kCurrentMaterialGraphVersion)));
    }
    if (graph.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MaterialGraph name must not be empty"));
    }
    if (graph.alpha_mode > 2u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MaterialGraph alpha_mode must be 0..2"));
    }
    if (!std::isfinite(graph.alpha_cutoff) || graph.alpha_cutoff < 0.0f || graph.alpha_cutoff > 1.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MaterialGraph alpha_cutoff must be in [0, 1]"));
    }
    if (graph.nodes.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MaterialGraph must contain at least MasterPBR"));
    }
    if (graph.nodes.size() > kMaxMaterialNodes) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("MaterialGraph exceeds maximum node count ({})", kMaxMaterialNodes)));
    }
    if (graph.links.size() > kMaxMaterialLinks) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("MaterialGraph exceeds maximum link count ({})", kMaxMaterialLinks)));
    }

    AnalyzedGraph out{};
    out.node_by_id.reserve(graph.nodes.size());

    uint32_t master_count = 0u;
    std::unordered_map<std::string, MaterialPinType> param_types;
    for (const MaterialNode& n : graph.nodes) {
        if (n.id == 0u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "MaterialNode id must be non-zero"));
        }
        if (n.name.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("MaterialNode {} has empty name", n.id)));
        }
        if (!out.node_by_id.emplace(n.id, &n).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Duplicate MaterialNode id {}", n.id)));
        }
        if (!is_finite_f2(n.pos) ||
            !std::isfinite(n.float_val) || !std::isfinite(n.float_val2) || !std::isfinite(n.float_val3) ||
            !is_finite_f2(n.vec2_val) || !is_finite_f2(n.vec2_val2) ||
            !is_finite_f3(n.vec3_val) || !is_finite_f4(n.vec4_val) ||
            !is_finite_f3(n.master_base_color) ||
            !std::isfinite(n.master_metallic) || !std::isfinite(n.master_roughness) ||
            !std::isfinite(n.master_ao) || !is_finite_f3(n.master_emissive) ||
            !std::isfinite(n.master_clearcoat) || !std::isfinite(n.master_clearcoat_roughness) ||
            !std::isfinite(n.master_sheen) || !is_finite_f3(n.master_sheen_color) ||
            !std::isfinite(n.master_sheen_roughness) ||
            !std::isfinite(n.master_subsurface) || !is_finite_f3(n.master_subsurface_color) ||
            !std::isfinite(n.master_anisotropy) ||
            !std::isfinite(n.master_opacity)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("MaterialNode '{}' contains non-finite numeric parameter", n.name)));
        }
        if (n.kind == MaterialNodeKind::Custom && n.custom_type.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Custom MaterialNode '{}' requires non-empty custom_type", n.name)));
        }
        if (is_parameter_node(n)) {
            const std::string pname = resolved_param_name(n);
            const MaterialPinType ptype = parameter_node_pin_type(n);
            auto [pit, inserted] = param_types.emplace(pname, ptype);
            if (!inserted && pit->second != ptype) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Conflicting parameter types for shared parameter name '{}' ({} vs {})",
                                pname, material_pin_type_name(pit->second), material_pin_type_name(ptype))));
            }
        }
        if (n.kind == MaterialNodeKind::MasterPBR) {
            ++master_count;
            out.master_node_id = n.id;
        }
    }

    if (master_count != 1u) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("MaterialGraph must contain exactly 1 MasterPBR node (found {})", master_count)));
    }

    // Build adjacency and validate link endpoints & duplicate input slots
    std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
    std::unordered_map<uint32_t, uint32_t> in_degree;
    in_degree.reserve(graph.nodes.size());
    for (const MaterialNode& n : graph.nodes) {
        in_degree[n.id] = 0u;
    }

    for (const MaterialLink& lk : graph.links) {
        auto fit = out.node_by_id.find(lk.from_node);
        auto tit = out.node_by_id.find(lk.to_node);
        if (fit == out.node_by_id.end() || tit == out.node_by_id.end()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("MaterialLink references missing node ({} -> {})", lk.from_node, lk.to_node)));
        }
        if (lk.from_node == lk.to_node) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("MaterialLink self-loop on node {}", lk.from_node)));
        }

        const MaterialNode& fn = *fit->second;
        const MaterialNode& tn = *tit->second;
        const auto from_pins = describe_material_node_pins(fn.kind, fn.math_op);
        const auto to_pins = describe_material_node_pins(tn.kind, tn.math_op);

        MaterialPinDesc fp{};
        MaterialPinDesc tp{};
        if (!find_pin(from_pins, lk.from_pin, true, fp, fn.kind)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Unknown output pin '{}.{}'", fn.name, lk.from_pin)));
        }
        if (!find_pin(to_pins, lk.to_pin, false, tp, tn.kind)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Unknown input pin '{}.{}'", tn.name, lk.to_pin)));
        }

        const std::string canon_to = std::string(canonical_input_pin_name(tn.kind, lk.to_pin));
        auto& node_in = out.incoming[lk.to_node];
        if (!node_in.emplace(canon_to, &lk).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Duplicate link into input pin '{}.{}'", tn.name, lk.to_pin)));
        }

        adj[lk.from_node].push_back(lk.to_node);
        in_degree[lk.to_node] += 1u;
    }

    // Deterministic Kahn topological sort (min-heap by node id)
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (const MaterialNode& n : graph.nodes) {
        if (in_degree[n.id] == 0u) {
            ready.push(n.id);
        }
    }

    out.topo_order.reserve(graph.nodes.size());
    while (!ready.empty()) {
        const uint32_t cur = ready.top();
        ready.pop();
        out.topo_order.push_back(cur);
        auto ait = adj.find(cur);
        if (ait != adj.end()) {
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
            "MaterialGraph contains a cycle"));
    }

    // Type-check every link in topological order so polymorphic output types are exact
    auto effective_output_type = [&](const MaterialNode& fn, std::string_view pin_name) -> MaterialPinType {
        if (is_poly_node(fn) && pin_name == "out") {
            auto it = out.inferred_output_type.find(fn.id);
            if (it != out.inferred_output_type.end()) {
                return it->second;
            }
        }
        const auto pins = describe_material_node_pins(fn.kind, fn.math_op);
        MaterialPinDesc d{};
        (void)find_pin(pins, pin_name, true, d, fn.kind);
        return d.type;
    };

    for (uint32_t nid : out.topo_order) {
        const MaterialNode& tn = *out.node_by_id.at(nid);
        const auto to_pins = describe_material_node_pins(tn.kind, tn.math_op);

        bool poly_promoted_vec3 = false;
        auto in_it = out.incoming.find(nid);
        if (in_it != out.incoming.end()) {
            for (const auto& [pin_name, lk] : in_it->second) {
                const MaterialNode& fn = *out.node_by_id.at(lk->from_node);
                const MaterialPinType src_type = effective_output_type(fn, lk->from_pin);

                MaterialPinDesc dst_desc{};
                (void)find_pin(to_pins, pin_name, false, dst_desc, tn.kind);

                if (is_poly_input(tn, pin_name)) {
                    // Polymorphic inputs accept Float, Vec3, or Vec4 (rejecting Vec2 & Texture2D)
                    if (src_type != MaterialPinType::Float &&
                        src_type != MaterialPinType::Vec3 &&
                        src_type != MaterialPinType::Vec4) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            std::format("Incompatible pin types {} -> {} on link '{}.{}' -> '{}.{}'",
                                        material_pin_type_name(src_type),
                                        material_pin_type_name(dst_desc.type),
                                        fn.name, lk->from_pin, tn.name, pin_name)));
                    }
                    if (is_vec_like(src_type)) {
                        poly_promoted_vec3 = true;
                    }
                } else {
                    if (!is_pin_type_compatible(src_type, dst_desc.type)) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            std::format("Incompatible pin types {} -> {} on link '{}.{}' -> '{}.{}'",
                                        material_pin_type_name(src_type),
                                        material_pin_type_name(dst_desc.type),
                                        fn.name, lk->from_pin, tn.name, pin_name)));
                    }
                }
            }
        }

        if (is_poly_node(tn)) {
            out.inferred_output_type[nid] = poly_promoted_vec3
                ? MaterialPinType::Vec3
                : MaterialPinType::Float;
        }
    }

    return out;
}

// --- JSON helpers ---

bool try_json_f32(const JsonValue* v, float& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (v->number_val < -static_cast<double>(std::numeric_limits<float>::max()) ||
        v->number_val >  static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
    out = static_cast<float>(v->number_val);
    return true;
}

bool try_json_u32(const JsonValue* v, uint32_t& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    if (v->number_val < 0.0 || v->number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
        std::floor(v->number_val) != v->number_val) {
        return false;
    }
    out = static_cast<uint32_t>(v->number_val);
    return true;
}

bool try_json_f2(const JsonValue* v, Float2& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 2u) return false;
    return try_json_f32(&v->array_val[0], out.x) && try_json_f32(&v->array_val[1], out.y);
}

bool try_json_f3(const JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    return try_json_f32(&v->array_val[0], out.x) &&
           try_json_f32(&v->array_val[1], out.y) &&
           try_json_f32(&v->array_val[2], out.z);
}

bool try_json_f4(const JsonValue* v, Float4& out) noexcept {
    if (!v || !v->is_array() || (v->array_val.size() != 3u && v->array_val.size() != 4u)) return false;
    out.w = 1.0f;
    if (!try_json_f32(&v->array_val[0], out.x) ||
        !try_json_f32(&v->array_val[1], out.y) ||
        !try_json_f32(&v->array_val[2], out.z)) {
        return false;
    }
    if (v->array_val.size() == 4u && !try_json_f32(&v->array_val[3], out.w)) {
        return false;
    }
    return true;
}

JsonValue to_json_f2(Float2 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    return a;
}

JsonValue to_json_f3(Float3 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    a.push_back(v.z);
    return a;
}

JsonValue to_json_f4(Float4 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    a.push_back(v.z);
    a.push_back(v.w);
    return a;
}

// --- Line-tracked GLSL builder for exact provenance ---

struct GlslLineBuilder {
    std::string source;
    uint32_t current_line = 1u;
    std::vector<MaterialLineMapEntry> line_map;

    void append_block(std::string_view text,
                      uint32_t node_id,
                      std::string_view node_name,
                      std::string_view section) {
        if (text.empty()) {
            return;
        }
        const uint32_t start_line = current_line;
        source.append(text);
        uint32_t newlines = 0u;
        for (char c : text) {
            if (c == '\n') {
                ++newlines;
            }
        }
        if (text.back() != '\n') {
            source.push_back('\n');
            ++newlines;
        }
        const uint32_t end_line = start_line + (newlines > 0u ? (newlines - 1u) : 0u);
        current_line = end_line + 1u;
        line_map.push_back(MaterialLineMapEntry{
            start_line,
            end_line,
            node_id,
            std::string(node_name),
            std::string(section),
        });
    }
};

// --- GLSL 460 template preamble & lighting footer matching shaders/pbr_nextgen.frag ---

constexpr const char* kGlslPreambleBindless = R"GLSL(#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_world_tangent;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in uint in_material_id;
layout(location = 5) in vec4 in_instance_tint;
layout(location = 6) in vec4 in_curr_clip;
layout(location = 7) in vec4 in_prev_clip;

)GLSL";

constexpr const char* kGlslOutputsNextgen = R"GLSL(layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out vec2 out_velocity;
layout(location = 2) out vec4 out_normal_roughness;
layout(location = 3) out float out_reactive;

)GLSL";

constexpr const char* kGlslOutputsSingle = R"GLSL(layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out float out_reactive;
layout(location = 2) out float out_transparency;

)GLSL";

constexpr const char* kGlslBindingsAndBrdf = R"GLSL(const uint kMaxCascades = 4u;
const uint kMaxLocalShadowSlots = 16u;
const uint kMaterialParamStride = 16u;
const float PI = 3.14159265359;

struct GpuMaterialData {
    vec4 base_color;
    float metallic;
    float roughness;
    float emissive;
    uint flags;
    uint albedo_tex_idx;
    uint normal_tex_idx;
    uint orm_tex_idx;
    uint emissive_tex_idx;
    float clearcoat;
    float clearcoat_roughness;
    float sheen;
    float subsurface;
    vec4 sheen_color_cutoff;
    vec4 subsurface_color_mode;
};

struct GpuLightData {
    vec4 pos_range;
    vec4 dir_type;
    vec4 color_intensity;
    vec4 spot_area_params;
    vec4 area_right;
    vec4 area_up;
};

layout(std140, set = 0, binding = 0) uniform SceneUBO {
    mat4 view;
    mat4 proj;
    mat4 view_proj;
    mat4 light_view_proj;
    vec4 cam_frustum[6];
    vec4 light_frustum[6];
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 ambient_color;
    uint instance_count;
    uint width;
    uint height;
    uint shadow_res;
    mat4 inv_proj;
    mat4 inv_view_proj;
    mat4 prev_view_proj;
    mat4 jittered_view_proj;
    vec4 gi_origin;
    vec4 gi_extent;
    vec4 post_params;
    uint nextgen_flags;
    uint frame_index;
    float jitter_x;
    float jitter_y;
} ubo;

layout(std430, set = 0, binding = 3) readonly buffer MaterialBuffer {
    GpuMaterialData materials[];
};

layout(set = 0, binding = 4) uniform sampler2D shadow_map;
layout(set = 0, binding = 5) uniform sampler3D gi_probes;

layout(std140, set = 0, binding = 7) uniform LightingUBO {
    mat4 csm_view_proj[kMaxCascades];
    vec4 csm_splits;
    mat4 local_shadow_vp[kMaxLocalShadowSlots];
    vec4 local_shadow_uv[kMaxLocalShadowSlots];
    vec4 fog_params;
    vec4 fog_color;
    vec4 cluster_params;
    uint cluster_z;
    uint light_count;
    uint csm_enabled;
    uint ibl_enabled;
    uint local_shadow_count;
    uint csm_shadow_res;
    uint atlas_shadow_res;
    float tex_lod_bias;
} lgt;

layout(std430, set = 0, binding = 8) readonly buffer LightBuffer {
    GpuLightData lights[];
};

layout(std430, set = 0, binding = 9) readonly buffer ClusterHeaderBuffer {
    uvec4 cluster_headers[];
};

layout(std430, set = 0, binding = 10) readonly buffer ClusterIndexBuffer {
    uint cluster_indices[];
};

layout(set = 0, binding = 11) uniform sampler2DArray csm_shadow_map;
layout(set = 0, binding = 12) uniform sampler2D local_shadow_atlas;
layout(set = 0, binding = 13) uniform samplerCube ibl_irradiance;
layout(set = 0, binding = 14) uniform samplerCube ibl_prefilter;
layout(set = 0, binding = 15) uniform sampler2D ibl_brdf_lut;

layout(std430, set = 0, binding = 25) readonly buffer MaterialParamBuffer {
    vec4 mat_params[];
};

layout(set = 1, binding = 0) uniform sampler2D bindless_textures[1024];

float distribution_ggx(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float distribution_ggx_aniso(vec3 N, vec3 T, vec3 B, vec3 H, float roughness, float anisotropy) {
    float a = roughness * roughness;
    float at = max(a * (1.0 + anisotropy), 0.002);
    float ab = max(a * (1.0 - anisotropy), 0.002);
    float NdotH = max(dot(N, H), 0.0);
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float term = (TdotH * TdotH) / (at * at) + (BdotH * BdotH) / (ab * ab) + NdotH * NdotH;
    return 1.0 / max(PI * at * ab * term * term, 1e-5);
}

float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometry_schlick_ggx(max(dot(N, V), 0.0), roughness) *
           geometry_schlick_ggx(max(dot(N, L), 0.0), roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cos_theta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float distribution_charlie(float roughness, float NdotH) {
    float inv_r = 1.0 / max(roughness * roughness, 0.02);
    float sin2h = max(1.0 - NdotH * NdotH, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}

float visibility_ashikhmin(float NdotV, float NdotL) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 0.001);
}

vec3 eval_pbr_brdf(vec3 N, vec3 T, vec3 B, vec3 V, vec3 L, vec3 radiance,
                   vec3 albedo, float metallic, float roughness,
                   float clearcoat, float clearcoat_roughness,
                   float sheen, vec3 sheen_color, float sheen_roughness,
                   float subsurface, vec3 subsurface_color,
                   float anisotropy) {
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.0);
    vec3 H_raw = V + L;
    float H_len_sq = dot(H_raw, H_raw);
    vec3 H = (H_len_sq > 1e-8) ? (H_raw * inversesqrt(H_len_sq)) : N;
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 contrib = vec3(0.0);
    if (NdotL > 0.0) {
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        float NDF = (abs(anisotropy) > 0.001)
            ? distribution_ggx_aniso(N, T, B, H, roughness, clamp(anisotropy, -0.95, 0.95))
            : distribution_ggx(N, H, roughness);
        float G = geometry_smith(N, V, L, roughness);
        vec3 F = fresnel_schlick(VdotH, F0);
        vec3 base_spec = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        vec3 base_diff = kD * albedo / PI;

        vec3 sheen_lobe = vec3(0.0);
        if (sheen > 0.001) {
            float sr = (sheen_roughness >= 0.0) ? clamp(sheen_roughness, 0.04, 1.0) : max(roughness, 0.2);
            float Ds = distribution_charlie(sr, NdotH);
            float Vs = visibility_ashikhmin(NdotV, NdotL);
            sheen_lobe = sheen * sheen_color * Ds * Vs;
            base_diff *= (1.0 - 0.35 * sheen);
        }

        vec3 coat_lobe = vec3(0.0);
        float coat_atten = 1.0;
        if (clearcoat > 0.001) {
            float cr = clamp(clearcoat_roughness, 0.04, 1.0);
            float Dc = distribution_ggx(N, H, cr);
            float Gc = geometry_smith(N, V, L, cr);
            float Fc = 0.04 + 0.96 * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
            coat_lobe = vec3(clearcoat * (Dc * Gc * Fc) / max(4.0 * NdotV * NdotL, 0.001));
            coat_atten = 1.0 - clearcoat * Fc;
        }
        contrib += ((base_diff + base_spec + sheen_lobe) * coat_atten + coat_lobe) * radiance * NdotL;
    }

    if (subsurface > 0.001) {
        float wrap = max((dot(N, L) + 0.5) / 1.5, 0.0);
        vec3 back_dir = normalize(L + N * 0.45);
        float back_trans = pow(clamp(dot(V, -back_dir), 0.0, 1.0), 3.0);
        vec3 sss = subsurface * subsurface_color * albedo * ((wrap * 0.45 + back_trans * 0.75) / PI);
        contrib += sss * radiance * (1.0 - metallic);
    }
    return contrib;
}

float sample_shadow_pcf4_single(vec3 world_pos, vec3 N, vec3 L) {
    vec4 light_clip = ubo.light_view_proj * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) return 1.0;
    vec3 proj_coords = light_clip.xyz / light_clip.w;
    vec2 uv = proj_coords.xy * 0.5 + 0.5;
    float current_depth = proj_coords.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || current_depth < 0.0 || current_depth > 1.0) {
        return 1.0;
    }
    float base_bias = ubo.sun_color.w;
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);
    vec2 texel = vec2(1.0 / float(max(ubo.shadow_res, 1u)));
    const vec2 offsets[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(shadow_map, uv + offsets[i] * texel).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

float sample_csm_shadow(vec3 world_pos, float linear_depth, vec3 N, vec3 L) {
    if (lgt.csm_enabled == 2u) return 1.0;
    if (lgt.csm_enabled == 0u) return sample_shadow_pcf4_single(world_pos, N, L);
    uint cascade = 3u;
    if (linear_depth <= lgt.csm_splits.x) cascade = 0u;
    else if (linear_depth <= lgt.csm_splits.y) cascade = 1u;
    else if (linear_depth <= lgt.csm_splits.z) cascade = 2u;

    vec4 light_clip = lgt.csm_view_proj[cascade] * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) return 1.0;
    vec3 proj_coords = light_clip.xyz / light_clip.w;
    vec2 uv = proj_coords.xy * 0.5 + 0.5;
    float current_depth = proj_coords.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || current_depth < 0.0 || current_depth > 1.0) {
        return 1.0;
    }
    float base_bias = ubo.sun_color.w * (1.0 + float(cascade) * 0.45);
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);
    vec2 texel = vec2(1.0 / float(max(lgt.csm_shadow_res, 1u)));
    const vec2 offsets[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(csm_shadow_map, vec3(uv + offsets[i] * texel, float(cascade))).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

float sample_local_atlas_shadow(uint slot, vec3 world_pos, vec3 N, vec3 L, float base_bias) {
    if (slot >= kMaxLocalShadowSlots || slot >= lgt.local_shadow_count) return 1.0;
    vec4 clip = lgt.local_shadow_vp[slot] * vec4(world_pos, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    float depth = ndc.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0) return 1.0;
    vec4 rect = lgt.local_shadow_uv[slot];
    vec2 texel = vec2(1.0 / float(max(lgt.atlas_shadow_res, 1u)));
    vec2 min_uv = rect.xy + texel;
    vec2 max_uv = rect.xy + rect.zw - texel;
    vec2 atlas_uv = clamp(rect.xy + uv * rect.zw, min_uv, max_uv);
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);
    const vec2 offsets[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 suv = clamp(atlas_uv + offsets[i] * texel, min_uv, max_uv);
        float d = texture(local_shadow_atlas, suv).r;
        vis += (depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

uint select_point_shadow_face(vec3 light_to_frag) {
    vec3 a = abs(light_to_frag);
    if (a.x >= a.y && a.x >= a.z) return light_to_frag.x >= 0.0 ? 0u : 1u;
    if (a.y >= a.x && a.y >= a.z) return light_to_frag.y >= 0.0 ? 2u : 3u;
    return light_to_frag.z >= 0.0 ? 4u : 5u;
}

float smooth_dist_atten(float dist, float range) {
    if (range <= 1e-5 || dist >= range) return 0.0;
    float r = dist / range;
    float r2 = r * r;
    float w = max(1.0 - r2 * r2, 0.0);
    return (w * w) / (dist * dist + 1.0);
}

float eval_height_fog(vec3 cam_pos, vec3 world_pos) {
    float density = lgt.fog_params.x;
    if (density <= 0.0) return 0.0;
    vec3 delta = world_pos - cam_pos;
    float dist = length(delta);
    float start_d = max(lgt.fog_params.z, 0.0);
    if (dist <= start_d || dist <= 1e-5) return 0.0;
    float eff_dist = dist - start_d;
    float falloff = max(lgt.fog_params.y, 0.0);
    float ray_y = delta.y / dist;
    float start_y = cam_pos.y + ray_y * start_d;
    float optical_depth = 0.0;
    if (falloff <= 1e-5) {
        optical_depth = density * eff_dist;
    } else {
        float exp_start = exp(-clamp(falloff * start_y, -40.0, 40.0));
        float dy_scaled = falloff * (ray_y * eff_dist);
        if (abs(dy_scaled) < 1e-4) {
            optical_depth = density * exp_start * eff_dist;
        } else {
            float factor = (1.0 - exp(-clamp(dy_scaled, -40.0, 40.0))) / dy_scaled;
            optical_depth = density * exp_start * eff_dist * factor;
        }
    }
    return clamp(1.0 - exp(-max(optical_depth, 0.0)), 0.0, clamp(lgt.fog_color.w, 0.0, 1.0));
}

)GLSL";

constexpr const char* kGlslProceduralNoiseHelpers = R"GLSL(float mg_hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 mg_hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float mg_value_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = mg_hash21(i);
    float b = mg_hash21(i + vec2(1.0, 0.0));
    float c = mg_hash21(i + vec2(0.0, 1.0));
    float d = mg_hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float mg_fbm_noise(vec2 p, int octaves, float lacunarity, float gain) {
    float sum = 0.0;
    float amp = 0.5;
    float norm = 0.0;
    float freq = 1.0;
    for (int i = 0; i < 8; ++i) {
        if (i >= octaves) break;
        sum += amp * mg_value_noise(p * freq);
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return (norm > 1e-5) ? (sum / norm) : 0.0;
}

vec3 mg_voronoi_noise(vec2 p, float jitter) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float md1 = 8.0;
    float md2 = 8.0;
    float cid = 0.0;
    float jcl = clamp(jitter, 0.0, 1.0);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = mg_hash22(n + g) * jcl;
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
                cid = mg_hash21(n + g);
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    float f1 = sqrt(max(md1, 0.0));
    float f2 = sqrt(max(md2, 0.0));
    return vec3(f1, cid, max(f2 - f1, 0.0));
}

)GLSL";

constexpr const char* kGlslFalseColorHelper = R"GLSL(vec3 mg_false_color(float v) {
    float t = clamp(v, 0.0, 1.0);
    vec3 c0 = vec3(0.06, 0.22, 0.88);
    vec3 c1 = vec3(0.04, 0.78, 0.86);
    vec3 c2 = vec3(0.18, 0.86, 0.28);
    vec3 c3 = vec3(0.98, 0.88, 0.14);
    vec3 c4 = vec3(0.98, 0.24, 0.08);
    vec3 c5 = vec3(1.00, 0.96, 0.94);
    if (t < 0.20) return mix(c0, c1, t / 0.20);
    if (t < 0.42) return mix(c1, c2, (t - 0.20) / 0.22);
    if (t < 0.65) return mix(c2, c3, (t - 0.42) / 0.23);
    if (t < 0.86) return mix(c3, c4, (t - 0.65) / 0.21);
    return mix(c4, c5, (t - 0.86) / 0.14);
}

)GLSL";

constexpr const char* kGlslLightingFooter = R"GLSL(
    if (mg_alpha_mode == 1u && mg_opacity < mg_alpha_cutoff) {
        discard;
    }

    vec3 albedo = max(mg_base_color, vec3(0.0)) * in_instance_tint.rgb;
    float metallic = clamp(mg_metallic, 0.0, 1.0);
    float roughness = clamp(mg_roughness, 0.045, 1.0);
    float ao = clamp(mg_ao, 0.0, 1.0);
    float clearcoat = clamp(mg_clearcoat, 0.0, 1.0);
    float clearcoat_roughness = clamp(mg_clearcoat_roughness, 0.04, 1.0);
    float sheen = clamp(mg_sheen, 0.0, 1.0);
    float subsurface = clamp(mg_subsurface, 0.0, 1.0);
    float anisotropy = clamp(mg_anisotropy, -0.95, 0.95);

    vec3 N_raw = mg_has_normal ? (TBN * mg_normal_ts) : geom_N;
    float N_len = length(N_raw);
    vec3 N = (N_len > 1e-5) ? (N_raw / N_len) : geom_N;
    vec3 Ts_raw = T - N * dot(N, T);
    float Ts_len = length(Ts_raw);
    vec3 T_shade = (Ts_len > 1e-5)
        ? (Ts_raw / Ts_len)
        : normalize(cross((abs(N.y) < 0.99) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
    vec3 B_shade = cross(N, T_shade);
    vec3 R = reflect(-V, N);

    vec3 view_pos = (ubo.view * vec4(in_world_pos, 1.0)).xyz;
    float linear_depth = max(-view_pos.z, lgt.cluster_params.x);

    vec3 L_sun = normalize(-ubo.sun_dir.xyz);
    float sun_shadow = sample_csm_shadow(in_world_pos, linear_depth, N, L_sun);
    vec3 sun_radiance = ubo.sun_color.rgb * ubo.sun_dir.w * sun_shadow;
    vec3 direct = eval_pbr_brdf(
        N, T_shade, B_shade, V, L_sun, sun_radiance,
        albedo, metallic, roughness,
        clearcoat, clearcoat_roughness,
        sheen, mg_sheen_color, mg_sheen_roughness,
        subsurface, mg_subsurface_color,
        anisotropy);

    if (lgt.light_count > 0u) {
        uint gx = uint(max(lgt.cluster_params.z, 1.0));
        uint gy = uint(max(lgt.cluster_params.w, 1.0));
        uint gz = max(lgt.cluster_z, 1u);
        uint cx = clamp(uint(gl_FragCoord.x / float(max(ubo.width, 1u)) * float(gx)), 0u, gx - 1u);
        uint cy = clamp(uint(gl_FragCoord.y / float(max(ubo.height, 1u)) * float(gy)), 0u, gy - 1u);
        float near_z = max(lgt.cluster_params.x, 0.01);
        float far_z = max(lgt.cluster_params.y, near_z + 0.1);
        float z_norm = log(clamp(linear_depth, near_z, far_z) / near_z) / max(log(far_z / near_z), 1e-5);
        uint cz = clamp(uint(floor(z_norm * float(gz))), 0u, gz - 1u);
        uint cidx = cx + cy * gx + cz * (gx * gy);
        uvec4 hdr = cluster_headers[cidx];

        for (uint i = 0u; i < hdr.y; ++i) {
            uint li = cluster_indices[hdr.x + i];
            GpuLightData ld = lights[li];
            uint ltype = uint(ld.dir_type.w + 0.5);
            vec3 light_col = ld.color_intensity.rgb * ld.color_intensity.w;
            int shadow_slot = int(floor(ld.area_right.w + 0.5));

            if (ltype == 0u) {
                vec3 to_l = ld.pos_range.xyz - in_world_pos;
                float dist = length(to_l);
                float atten = smooth_dist_atten(dist, ld.pos_range.w);
                if (atten > 1e-5) {
                    vec3 L = to_l / max(dist, 1e-5);
                    float vis = 1.0;
                    if (shadow_slot >= 0) {
                        uint face = select_point_shadow_face(in_world_pos - ld.pos_range.xyz);
                        vis = sample_local_atlas_shadow(uint(shadow_slot) + face, in_world_pos, N, L, ld.area_up.w);
                    }
                    direct += eval_pbr_brdf(
                        N, T_shade, B_shade, V, L, light_col * atten * vis,
                        albedo, metallic, roughness,
                        clearcoat, clearcoat_roughness,
                        sheen, mg_sheen_color, mg_sheen_roughness,
                        subsurface, mg_subsurface_color,
                        anisotropy);
                }
            } else if (ltype == 1u) {
                vec3 to_l = ld.pos_range.xyz - in_world_pos;
                float dist = length(to_l);
                float atten = smooth_dist_atten(dist, ld.pos_range.w);
                if (atten > 1e-5) {
                    vec3 L = to_l / max(dist, 1e-5);
                    float cd = dot(-L, normalize(ld.dir_type.xyz));
                    float cos_outer = ld.spot_area_params.y;
                    float cos_inner = max(ld.spot_area_params.x, cos_outer + 1e-4);
                    float cone_t = clamp((cd - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
                    float cone = cone_t * cone_t * (3.0 - 2.0 * cone_t);
                    if (cone > 1e-5) {
                        float vis = 1.0;
                        if (shadow_slot >= 0) {
                            vis = sample_local_atlas_shadow(uint(shadow_slot), in_world_pos, N, L, ld.area_up.w);
                        }
                        direct += eval_pbr_brdf(
                            N, T_shade, B_shade, V, L, light_col * atten * cone * vis,
                            albedo, metallic, roughness,
                            clearcoat, clearcoat_roughness,
                            sheen, mg_sheen_color, mg_sheen_roughness,
                            subsurface, mg_subsurface_color,
                            anisotropy);
                    }
                }
            } else {
                vec3 ln = normalize(ld.dir_type.xyz);
                vec3 lr = normalize(ld.area_right.xyz);
                vec3 lu = normalize(ld.area_up.xyz);
                float hw = max(ld.spot_area_params.x * 0.5, 0.01);
                float hh = max(ld.spot_area_params.y * 0.5, 0.01);
                float denom = dot(R, ln);
                vec3 plane_pt;
                if (abs(denom) > 1e-4) {
                    float t = dot(ld.pos_range.xyz - in_world_pos, ln) / denom;
                    plane_pt = (t > 0.0) ? (in_world_pos + R * t) : (in_world_pos - ln * dot(in_world_pos - ld.pos_range.xyz, ln));
                } else {
                    plane_pt = in_world_pos - ln * dot(in_world_pos - ld.pos_range.xyz, ln);
                }
                vec3 local_pt = plane_pt - ld.pos_range.xyz;
                vec3 rep_pt = ld.pos_range.xyz +
                              lr * clamp(dot(local_pt, lr), -hw, hw) +
                              lu * clamp(dot(local_pt, lu), -hh, hh);
                vec3 to_rep = rep_pt - in_world_pos;
                float dist = length(to_rep);
                vec3 L = to_rep / max(dist, 1e-5);
                float emit_facing = max(dot(ln, -L), 0.15);
                float area_scale = clamp(ld.spot_area_params.x * ld.spot_area_params.y * 0.35, 0.25, 4.0);
                float atten = smooth_dist_atten(dist, ld.pos_range.w) * emit_facing * area_scale;
                if (atten > 1e-5) {
                    float rect_rad = 0.5 * length(ld.spot_area_params.xy);
                    float area_rough = clamp(roughness + rect_rad / (2.0 * max(dist, 0.25) + rect_rad), 0.045, 1.0);
                    direct += eval_pbr_brdf(
                        N, T_shade, B_shade, V, L, light_col * atten,
                        albedo, metallic, area_rough,
                        clearcoat, clearcoat_roughness,
                        sheen, mg_sheen_color, mg_sheen_roughness,
                        subsurface, mg_subsurface_color,
                        anisotropy);
                }
            }
        }
    }

    vec3 ambient = vec3(0.0);
    if (lgt.ibl_enabled != 0u && lgt.fog_params.w > 0.0) {
        float NdotV = max(dot(N, V), 0.001);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        vec3 F_ibl = fresnel_schlick_roughness(NdotV, F0, roughness);
        vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
        vec3 irradiance = texture(ibl_irradiance, N).rgb;
        if ((ubo.nextgen_flags & 4u) != 0u) {
            vec3 gi_uvw = clamp((in_world_pos - ubo.gi_origin.xyz) / max(ubo.gi_extent.xyz, vec3(1e-3)), vec3(0.0), vec3(1.0));
            irradiance = mix(irradiance, texture(gi_probes, gi_uvw).rgb, 0.45);
        }
        vec3 prefiltered = textureLod(ibl_prefilter, R, roughness * 4.0).rgb;
        vec2 brdf = texture(ibl_brdf_lut, vec2(NdotV, roughness)).rg;
        vec3 specular_ibl = prefiltered * (F_ibl * brdf.x + brdf.y);

        vec3 coat_ibl = vec3(0.0);
        float coat_atten = 1.0;
        if (clearcoat > 0.001) {
            vec3 coat_pref = textureLod(ibl_prefilter, R, clearcoat_roughness * 4.0).rgb;
            vec2 coat_brdf = texture(ibl_brdf_lut, vec2(NdotV, clearcoat_roughness)).rg;
            float Fc = 0.04 + 0.96 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
            coat_ibl = coat_pref * (Fc * coat_brdf.x + coat_brdf.y) * clearcoat;
            coat_atten = 1.0 - clearcoat * Fc;
        }
        vec3 sheen_ibl = sheen * mg_sheen_color * irradiance * pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.0) * 0.35;
        ambient = ((kD_ibl * irradiance * albedo + specular_ibl + sheen_ibl) * coat_atten + coat_ibl) * ao * lgt.fog_params.w;
    } else {
        float hemi = 0.5 * N.y + 0.5;
        vec3 ambient_light = mix(ubo.ambient_color.rgb * 0.45, ubo.ambient_color.rgb * 1.45, hemi);
        if ((ubo.nextgen_flags & 4u) != 0u) {
            vec3 gi_uvw = clamp((in_world_pos - ubo.gi_origin.xyz) / max(ubo.gi_extent.xyz, vec3(1e-3)), vec3(0.0), vec3(1.0));
            ambient_light = mix(ambient_light, texture(gi_probes, gi_uvw).rgb, 0.7);
        }
        ambient = ambient_light * albedo * ao * (1.0 - metallic * 0.5);
    }

    vec3 color = ambient + direct + max(mg_emissive, vec3(0.0));
    float fog_f = eval_height_fog(ubo.camera_pos.xyz, in_world_pos);
    color = mix(color, lgt.fog_color.rgb, fog_f);
)GLSL";

} // namespace

void MaterialParameterOverrides::set_scalar(std::string_view name, float value) {
    set_vec4(name, Float4{value, value, value, 1.0f});
}

void MaterialParameterOverrides::set_vec3(std::string_view name, Float3 value) {
    set_vec4(name, Float4{value.x, value.y, value.z, 1.0f});
}

void MaterialParameterOverrides::set_vec4(std::string_view name, Float4 value) {
    if (name.empty()) {
        return;
    }
    for (auto& [k, v] : values) {
        if (k == name) {
            v = value;
            return;
        }
    }
    values.emplace_back(std::string(name), value);
}

bool MaterialParameterOverrides::remove(std::string_view name) {
    const size_t before = values.size();
    std::erase_if(values, [&](const auto& kv) { return kv.first == name; });
    return values.size() != before;
}

std::optional<Float4> MaterialParameterOverrides::find(std::string_view name) const noexcept {
    for (const auto& [k, v] : values) {
        if (k == name) {
            return v;
        }
    }
    return std::nullopt;
}

std::string_view material_pin_type_name(MaterialPinType type) noexcept {
    switch (type) {
        case MaterialPinType::Float:     return "Float";
        case MaterialPinType::Vec2:      return "Vec2";
        case MaterialPinType::Vec3:      return "Vec3";
        case MaterialPinType::Vec4:      return "Vec4";
        case MaterialPinType::Texture2D: return "Texture2D";
    }
    return "Float";
}

std::string_view material_node_kind_name(MaterialNodeKind kind) noexcept {
    switch (kind) {
        case MaterialNodeKind::ConstantFloat:   return "ConstantFloat";
        case MaterialNodeKind::ConstantVec3:    return "ConstantVec3";
        case MaterialNodeKind::ConstantColor:   return "ConstantColor";
        case MaterialNodeKind::TextureSample:   return "TextureSample";
        case MaterialNodeKind::Time:            return "Time";
        case MaterialNodeKind::UVPan:           return "UVPan";
        case MaterialNodeKind::Math:            return "Math";
        case MaterialNodeKind::Lerp:            return "Lerp";
        case MaterialNodeKind::Fresnel:         return "Fresnel";
        case MaterialNodeKind::NormalMap:       return "NormalMap";
        case MaterialNodeKind::MasterPBR:       return "MasterPBR";
        case MaterialNodeKind::Custom:          return "Custom";
        case MaterialNodeKind::TriplanarSample: return "TriplanarSample";
        case MaterialNodeKind::ParallaxBump:    return "ParallaxBump";
        case MaterialNodeKind::ValueNoise:      return "ValueNoise";
        case MaterialNodeKind::FbmNoise:        return "FbmNoise";
        case MaterialNodeKind::VoronoiNoise:    return "VoronoiNoise";
        case MaterialNodeKind::UvPanner:        return "UvPanner";
        case MaterialNodeKind::UvRotator:       return "UvRotator";
        case MaterialNodeKind::VertexColor:     return "VertexColor";
        case MaterialNodeKind::WorldPos:        return "WorldPos";
        case MaterialNodeKind::WorldNormal:     return "WorldNormal";
        case MaterialNodeKind::ViewDir:         return "ViewDir";
        case MaterialNodeKind::DepthFade:       return "DepthFade";
        case MaterialNodeKind::Smoothstep:      return "Smoothstep";
        case MaterialNodeKind::Remap:           return "Remap";
        case MaterialNodeKind::OneMinus:        return "OneMinus";
        case MaterialNodeKind::Saturate:        return "Saturate";
        case MaterialNodeKind::ScalarParam:     return "ScalarParam";
        case MaterialNodeKind::Vec3Param:       return "Vec3Param";
        case MaterialNodeKind::ColorParam:      return "ColorParam";
    }
    return "ConstantFloat";
}

bool parse_material_node_kind(std::string_view sv, MaterialNodeKind& out) noexcept {
    if (sv == "ConstantFloat")   { out = MaterialNodeKind::ConstantFloat;   return true; }
    if (sv == "ConstantVec3")    { out = MaterialNodeKind::ConstantVec3;    return true; }
    if (sv == "ConstantColor")   { out = MaterialNodeKind::ConstantColor;   return true; }
    if (sv == "TextureSample")   { out = MaterialNodeKind::TextureSample;   return true; }
    if (sv == "Time")            { out = MaterialNodeKind::Time;            return true; }
    if (sv == "UVPan")           { out = MaterialNodeKind::UVPan;           return true; }
    if (sv == "Math")            { out = MaterialNodeKind::Math;            return true; }
    if (sv == "Lerp")            { out = MaterialNodeKind::Lerp;            return true; }
    if (sv == "Fresnel")         { out = MaterialNodeKind::Fresnel;         return true; }
    if (sv == "NormalMap")       { out = MaterialNodeKind::NormalMap;       return true; }
    if (sv == "MasterPBR")       { out = MaterialNodeKind::MasterPBR;       return true; }
    if (sv == "Custom")          { out = MaterialNodeKind::Custom;          return true; }
    if (sv == "TriplanarSample") { out = MaterialNodeKind::TriplanarSample; return true; }
    if (sv == "ParallaxBump")    { out = MaterialNodeKind::ParallaxBump;    return true; }
    if (sv == "ValueNoise")      { out = MaterialNodeKind::ValueNoise;      return true; }
    if (sv == "FbmNoise")        { out = MaterialNodeKind::FbmNoise;        return true; }
    if (sv == "VoronoiNoise")    { out = MaterialNodeKind::VoronoiNoise;    return true; }
    if (sv == "UvPanner")        { out = MaterialNodeKind::UvPanner;        return true; }
    if (sv == "UvRotator")       { out = MaterialNodeKind::UvRotator;       return true; }
    if (sv == "VertexColor")     { out = MaterialNodeKind::VertexColor;     return true; }
    if (sv == "WorldPos")        { out = MaterialNodeKind::WorldPos;        return true; }
    if (sv == "WorldNormal")     { out = MaterialNodeKind::WorldNormal;     return true; }
    if (sv == "ViewDir")         { out = MaterialNodeKind::ViewDir;         return true; }
    if (sv == "DepthFade")       { out = MaterialNodeKind::DepthFade;       return true; }
    if (sv == "Smoothstep")      { out = MaterialNodeKind::Smoothstep;      return true; }
    if (sv == "Remap")           { out = MaterialNodeKind::Remap;           return true; }
    if (sv == "OneMinus")        { out = MaterialNodeKind::OneMinus;        return true; }
    if (sv == "Saturate")        { out = MaterialNodeKind::Saturate;        return true; }
    if (sv == "ScalarParam")     { out = MaterialNodeKind::ScalarParam;     return true; }
    if (sv == "Vec3Param")       { out = MaterialNodeKind::Vec3Param;       return true; }
    if (sv == "ColorParam")      { out = MaterialNodeKind::ColorParam;      return true; }
    return false;
}

std::string_view material_math_op_name(MaterialMathOp op) noexcept {
    switch (op) {
        case MaterialMathOp::Add:       return "Add";
        case MaterialMathOp::Sub:       return "Sub";
        case MaterialMathOp::Mul:       return "Mul";
        case MaterialMathOp::Div:       return "Div";
        case MaterialMathOp::Pow:       return "Pow";
        case MaterialMathOp::Sin:       return "Sin";
        case MaterialMathOp::Clamp:     return "Clamp";
        case MaterialMathOp::Dot:       return "Dot";
        case MaterialMathOp::Normalize: return "Normalize";
    }
    return "Add";
}

bool parse_material_math_op(std::string_view sv, MaterialMathOp& out) noexcept {
    if (sv == "Add")       { out = MaterialMathOp::Add;       return true; }
    if (sv == "Sub")       { out = MaterialMathOp::Sub;       return true; }
    if (sv == "Mul")       { out = MaterialMathOp::Mul;       return true; }
    if (sv == "Div")       { out = MaterialMathOp::Div;       return true; }
    if (sv == "Pow")       { out = MaterialMathOp::Pow;       return true; }
    if (sv == "Sin")       { out = MaterialMathOp::Sin;       return true; }
    if (sv == "Clamp")     { out = MaterialMathOp::Clamp;     return true; }
    if (sv == "Dot")       { out = MaterialMathOp::Dot;       return true; }
    if (sv == "Normalize") { out = MaterialMathOp::Normalize; return true; }
    return false;
}

std::string_view material_diagnostic_severity_name(MaterialDiagnosticSeverity sev) noexcept {
    switch (sev) {
        case MaterialDiagnosticSeverity::Info:    return "info";
        case MaterialDiagnosticSeverity::Warning: return "warning";
        case MaterialDiagnosticSeverity::Error:   return "error";
    }
    return "error";
}

std::vector<MaterialPinDesc> describe_material_node_pins(MaterialNodeKind kind, MaterialMathOp math_op) {
    switch (kind) {
        case MaterialNodeKind::ConstantFloat:
        case MaterialNodeKind::ScalarParam:
            return {
                {"value", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::ConstantVec3:
        case MaterialNodeKind::Vec3Param:
            return {
                {"value", MaterialPinType::Vec3, true},
            };
        case MaterialNodeKind::ConstantColor:
        case MaterialNodeKind::ColorParam:
            return {
                {"rgba", MaterialPinType::Vec4, true},
                {"rgb",  MaterialPinType::Vec3, true},
                {"a",    MaterialPinType::Float, true},
            };
        case MaterialNodeKind::TextureSample:
            return {
                {"tex",     MaterialPinType::Texture2D, false},
                {"uv",      MaterialPinType::Vec2, false},
                {"rgba",    MaterialPinType::Vec4, true},
                {"rgb",     MaterialPinType::Vec3, true},
                {"r",       MaterialPinType::Float, true},
                {"g",       MaterialPinType::Float, true},
                {"b",       MaterialPinType::Float, true},
                {"a",       MaterialPinType::Float, true},
                {"texture", MaterialPinType::Texture2D, true},
            };
        case MaterialNodeKind::TriplanarSample:
            return {
                {"tex",          MaterialPinType::Texture2D, false},
                {"world_pos",    MaterialPinType::Vec3, false},
                {"world_normal", MaterialPinType::Vec3, false},
                {"scale",        MaterialPinType::Float, false},
                {"sharpness",    MaterialPinType::Float, false},
                {"rgba",         MaterialPinType::Vec4, true},
                {"rgb",          MaterialPinType::Vec3, true},
                {"r",            MaterialPinType::Float, true},
                {"g",            MaterialPinType::Float, true},
                {"b",            MaterialPinType::Float, true},
                {"a",            MaterialPinType::Float, true},
                {"texture",      MaterialPinType::Texture2D, true},
            };
        case MaterialNodeKind::ParallaxBump:
            return {
                {"tex",          MaterialPinType::Texture2D, false},
                {"uv",           MaterialPinType::Vec2, false},
                {"height",       MaterialPinType::Float, false},
                {"height_scale", MaterialPinType::Float, false},
                {"strength",     MaterialPinType::Float, false},
                {"uv",           MaterialPinType::Vec2, true},
                {"normal",       MaterialPinType::Vec3, true},
                {"height",       MaterialPinType::Float, true},
            };
        case MaterialNodeKind::Time:
            return {
                {"time",     MaterialPinType::Float, true},
                {"sin_time", MaterialPinType::Float, true},
                {"cos_time", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::UVPan:
        case MaterialNodeKind::UvPanner:
            return {
                {"uv",   MaterialPinType::Vec2, false},
                {"time", MaterialPinType::Float, false},
                {"uv",   MaterialPinType::Vec2, true},
            };
        case MaterialNodeKind::UvRotator:
            return {
                {"uv",    MaterialPinType::Vec2, false},
                {"angle", MaterialPinType::Float, false},
                {"time",  MaterialPinType::Float, false},
                {"uv",    MaterialPinType::Vec2, true},
            };
        case MaterialNodeKind::ValueNoise:
            return {
                {"uv",    MaterialPinType::Vec2, false},
                {"scale", MaterialPinType::Float, false},
                {"value", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::FbmNoise:
            return {
                {"uv",         MaterialPinType::Vec2, false},
                {"scale",      MaterialPinType::Float, false},
                {"lacunarity", MaterialPinType::Float, false},
                {"gain",       MaterialPinType::Float, false},
                {"value",      MaterialPinType::Float, true},
            };
        case MaterialNodeKind::VoronoiNoise:
            return {
                {"uv",       MaterialPinType::Vec2, false},
                {"scale",    MaterialPinType::Float, false},
                {"jitter",   MaterialPinType::Float, false},
                {"distance", MaterialPinType::Float, true},
                {"cell_id",  MaterialPinType::Float, true},
                {"edge",     MaterialPinType::Float, true},
            };
        case MaterialNodeKind::VertexColor:
            return {
                {"rgba", MaterialPinType::Vec4, true},
                {"rgb",  MaterialPinType::Vec3, true},
                {"a",    MaterialPinType::Float, true},
            };
        case MaterialNodeKind::WorldPos:
        case MaterialNodeKind::WorldNormal:
            return {
                {"xyz", MaterialPinType::Vec3, true},
                {"x",   MaterialPinType::Float, true},
                {"y",   MaterialPinType::Float, true},
                {"z",   MaterialPinType::Float, true},
            };
        case MaterialNodeKind::ViewDir:
            return {
                {"xyz",   MaterialPinType::Vec3, true},
                {"ndotv", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::DepthFade:
            return {
                {"fade_distance", MaterialPinType::Float, false},
                {"depth_offset",  MaterialPinType::Float, false},
                {"value",         MaterialPinType::Float, true},
                {"inv_value",     MaterialPinType::Float, true},
            };
        case MaterialNodeKind::Smoothstep:
            return {
                {"edge0", MaterialPinType::Float, false},
                {"edge1", MaterialPinType::Float, false},
                {"x",     MaterialPinType::Float, false},
                {"out",   MaterialPinType::Float, true},
            };
        case MaterialNodeKind::Remap:
            return {
                {"x",       MaterialPinType::Float, false},
                {"in_min",  MaterialPinType::Float, false},
                {"in_max",  MaterialPinType::Float, false},
                {"out_min", MaterialPinType::Float, false},
                {"out_max", MaterialPinType::Float, false},
                {"out",     MaterialPinType::Float, true},
            };
        case MaterialNodeKind::OneMinus:
        case MaterialNodeKind::Saturate:
            return {
                {"x",   MaterialPinType::Float, false},
                {"out", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::Math:
            if (math_op == MaterialMathOp::Dot) {
                return {
                    {"a",   MaterialPinType::Vec3, false},
                    {"b",   MaterialPinType::Vec3, false},
                    {"out", MaterialPinType::Float, true},
                };
            }
            if (math_op == MaterialMathOp::Normalize) {
                return {
                    {"a",   MaterialPinType::Vec3, false},
                    {"out", MaterialPinType::Vec3, true},
                };
            }
            if (math_op == MaterialMathOp::Sin) {
                return {
                    {"a",   MaterialPinType::Float, false},
                    {"out", MaterialPinType::Float, true},
                };
            }
            if (math_op == MaterialMathOp::Clamp) {
                return {
                    {"a",   MaterialPinType::Float, false},
                    {"b",   MaterialPinType::Float, false},
                    {"c",   MaterialPinType::Float, false},
                    {"out", MaterialPinType::Float, true},
                };
            }
            return {
                {"a",   MaterialPinType::Float, false},
                {"b",   MaterialPinType::Float, false},
                {"out", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::Lerp:
            return {
                {"a",   MaterialPinType::Vec3, false},
                {"b",   MaterialPinType::Vec3, false},
                {"t",   MaterialPinType::Float, false},
                {"out", MaterialPinType::Vec3, true},
            };
        case MaterialNodeKind::Fresnel:
            return {
                {"power", MaterialPinType::Float, false},
                {"bias",  MaterialPinType::Float, false},
                {"value", MaterialPinType::Float, true},
            };
        case MaterialNodeKind::NormalMap:
            return {
                {"color",    MaterialPinType::Vec3, false},
                {"strength", MaterialPinType::Float, false},
                {"normal",   MaterialPinType::Vec3, true},
            };
        case MaterialNodeKind::MasterPBR:
            return {
                {"BaseColor",          MaterialPinType::Vec3, false},
                {"Metallic",           MaterialPinType::Float, false},
                {"Roughness",          MaterialPinType::Float, false},
                {"Normal",             MaterialPinType::Vec3, false},
                {"AO",                 MaterialPinType::Float, false},
                {"Emissive",           MaterialPinType::Vec3, false},
                {"Clearcoat",          MaterialPinType::Float, false},
                {"ClearcoatRoughness", MaterialPinType::Float, false},
                {"Sheen",              MaterialPinType::Float, false},
                {"SheenColor",         MaterialPinType::Vec3, false},
                {"SheenRoughness",     MaterialPinType::Float, false},
                {"SubsurfaceWeight",   MaterialPinType::Float, false},
                {"SubsurfaceColor",    MaterialPinType::Vec3, false},
                {"Anisotropy",         MaterialPinType::Float, false},
                {"Opacity",            MaterialPinType::Float, false},
            };
        case MaterialNodeKind::Custom:
            return {
                {"a",     MaterialPinType::Vec3, false},
                {"b",     MaterialPinType::Vec3, false},
                {"t",     MaterialPinType::Float, false},
                {"out",   MaterialPinType::Vec3, true},
                {"value", MaterialPinType::Float, true},
            };
    }
    return {};
}

bool is_pin_type_compatible(MaterialPinType from, MaterialPinType to) noexcept {
    if (from == to) {
        return true;
    }
    if (from == MaterialPinType::Texture2D || to == MaterialPinType::Texture2D) {
        return false;
    }
    if (from == MaterialPinType::Vec2 || to == MaterialPinType::Vec2) {
        return false;
    }
    // Safe widening Float -> Vec3/Vec4 and color projection Vec4 -> Vec3
    if (from == MaterialPinType::Float && (to == MaterialPinType::Vec3 || to == MaterialPinType::Vec4)) {
        return true;
    }
    if (from == MaterialPinType::Vec4 && to == MaterialPinType::Vec3) {
        return true;
    }
    return false;
}

MaterialGraph make_default_material_graph(std::string_view name) {
    MaterialGraph g{};
    g.version = kCurrentMaterialGraphVersion;
    g.name = name.empty() ? std::string("DefaultMaterial") : std::string(name);
    g.alpha_mode = 0u;
    g.alpha_cutoff = 0.5f;

    MaterialNode base{};
    base.id = 1u;
    base.kind = MaterialNodeKind::ConstantColor;
    base.name = "BaseColor";
    base.pos = Float2{60.0f, 120.0f};
    base.vec4_val = Float4{0.80f, 0.82f, 0.86f, 1.0f};

    MaterialNode master{};
    master.id = 2u;
    master.kind = MaterialNodeKind::MasterPBR;
    master.name = "MasterPBR";
    master.pos = Float2{360.0f, 100.0f};
    master.master_roughness = 0.45f;

    g.nodes.push_back(std::move(base));
    g.nodes.push_back(std::move(master));
    g.links.push_back(MaterialLink{1u, "rgb", 2u, "BaseColor"});
    return g;
}

Result<MaterialGraph> parse_stmat(std::string_view src) {
    StmatLexer lex{src, 0u, 1u};
    auto kw = lex.read_ident();
    if (!kw || *kw != "material") {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected 'material' block header", lex.line)));
    }
    auto mat_name = lex.read_string();
    if (!mat_name) {
        return std::unexpected(mat_name.error());
    }
    if (!lex.consume('{')) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: expected '{{' after material name", lex.line)));
    }

    MaterialGraph graph{};
    graph.name = std::move(*mat_name);

    bool closed_material = false;
    while (!lex.eof()) {
        if (lex.consume('}')) {
            closed_material = true;
            break;
        }
        auto tok = lex.read_ident();
        if (!tok) {
            return std::unexpected(tok.error());
        }

        if (*tok == "version") {
            if (!lex.consume(':')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ':'", lex.line)));
            }
            auto v = lex.read_u32();
            if (!v) return std::unexpected(v.error());
            graph.version = *v;
            (void)lex.consume(',');
        } else if (*tok == "alpha_mode") {
            if (!lex.consume(':')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ':'", lex.line)));
            }
            std::string mode_str;
            if (lex.peek() == '"') {
                auto ms = lex.read_string();
                if (!ms) return std::unexpected(ms.error());
                mode_str = std::move(*ms);
            } else {
                auto mi = lex.read_ident();
                if (!mi) return std::unexpected(mi.error());
                mode_str = std::move(*mi);
            }
            if (!parse_alpha_mode_str(mode_str, graph.alpha_mode)) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Line {}: unknown alpha_mode '{}'", lex.line, mode_str)));
            }
            (void)lex.consume(',');
        } else if (*tok == "alpha_cutoff") {
            if (!lex.consume(':')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected ':'", lex.line)));
            }
            auto ac = lex.read_float();
            if (!ac) return std::unexpected(ac.error());
            graph.alpha_cutoff = *ac;
            (void)lex.consume(',');
        } else if (*tok == "node") {
            auto nid = lex.read_u32();
            if (!nid) return std::unexpected(nid.error());
            auto nname = lex.read_string();
            if (!nname) return std::unexpected(nname.error());
            if (!lex.consume('{')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '{{' for node", lex.line)));
            }

            MaterialNode node{};
            node.id = *nid;
            node.name = std::move(*nname);
            bool saw_kind = false;
            bool saw_float_val = false;
            bool saw_float_val2 = false;
            bool saw_vec2_val = false;
            bool saw_x_val = false;
            float x_val_tmp = 0.0f;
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
                    if (!parse_material_node_kind(ks, node.kind)) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: unknown node kind '{}'", lex.line, ks)));
                    }
                    saw_kind = true;
                } else if (*field == "op") {
                    std::string os;
                    if (lex.peek() == '"') {
                        auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                        os = std::move(*r);
                    } else {
                        auto r = lex.read_ident(); if (!r) return std::unexpected(r.error());
                        os = std::move(*r);
                    }
                    if (!parse_material_math_op(os, node.math_op)) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError,
                            std::format("Line {}: unknown Math op '{}'", lex.line, os)));
                    }
                } else if (*field == "pos") {
                    auto r = lex.read_float2(); if (!r) return std::unexpected(r.error());
                    node.pos = *r;
                } else if (*field == "value" || *field == "power" || *field == "strength" || *field == "a" ||
                           *field == "scale" || *field == "height_scale" || *field == "angle" ||
                           *field == "fade_distance" || *field == "edge0" || *field == "in_min") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.float_val = *r;
                    saw_float_val = true;
                } else if (*field == "bias" || *field == "b" || *field == "min" ||
                           *field == "sharpness" || *field == "bump_strength" || *field == "lacunarity" ||
                           *field == "jitter" || *field == "rot_speed" || *field == "depth_offset" ||
                           *field == "edge1" || *field == "in_max") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.float_val2 = *r;
                    saw_float_val2 = true;
                } else if (*field == "c" || *field == "max" || *field == "t" || *field == "gain") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.float_val3 = *r;
                } else if (*field == "x") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    x_val_tmp = *r;
                    saw_x_val = true;
                    node.float_val3 = *r;
                } else if (*field == "speed" || *field == "pivot") {
                    auto r = lex.read_float2(); if (!r) return std::unexpected(r.error());
                    node.vec2_val = *r;
                    saw_vec2_val = true;
                } else if (*field == "out_min") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.vec2_val.x = *r;
                } else if (*field == "out_max") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.vec2_val.y = *r;
                } else if (*field == "tiling") {
                    auto r = lex.read_float2(); if (!r) return std::unexpected(r.error());
                    node.vec2_val2 = *r;
                } else if (*field == "vec3") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.vec3_val = *r;
                } else if (*field == "color") {
                    auto r = lex.read_float4(); if (!r) return std::unexpected(r.error());
                    node.vec4_val = *r;
                } else if (*field == "texture") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.texture_uri = std::move(*r);
                } else if (*field == "srgb") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.texture_srgb = *r;
                } else if (*field == "octaves" || *field == "steps") {
                    auto r = lex.read_u32(); if (!r) return std::unexpected(r.error());
                    node.noise_octaves = *r;
                } else if (*field == "clamp") {
                    auto r = lex.read_bool(); if (!r) return std::unexpected(r.error());
                    node.clamp_output = *r;
                } else if (*field == "param_name") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.param_name = std::move(*r);
                } else if (*field == "custom_type") {
                    auto r = lex.read_string(); if (!r) return std::unexpected(r.error());
                    node.custom_type = std::move(*r);
                } else if (*field == "base_color") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.master_base_color = *r;
                } else if (*field == "metallic") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_metallic = *r;
                } else if (*field == "roughness") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_roughness = *r;
                } else if (*field == "ao") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_ao = *r;
                } else if (*field == "emissive") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.master_emissive = *r;
                } else if (*field == "clearcoat") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_clearcoat = *r;
                } else if (*field == "clearcoat_roughness") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_clearcoat_roughness = *r;
                } else if (*field == "sheen") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_sheen = *r;
                } else if (*field == "sheen_color") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.master_sheen_color = *r;
                } else if (*field == "sheen_roughness") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_sheen_roughness = *r;
                } else if (*field == "subsurface" || *field == "subsurface_weight") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_subsurface = *r;
                } else if (*field == "subsurface_color") {
                    auto r = lex.read_float3(); if (!r) return std::unexpected(r.error());
                    node.master_subsurface_color = *r;
                } else if (*field == "anisotropy") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_anisotropy = *r;
                } else if (*field == "opacity") {
                    auto r = lex.read_float(); if (!r) return std::unexpected(r.error());
                    node.master_opacity = *r;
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
                    std::format("Line {}: unterminated node '{}' block: expected '}}'", lex.line, node.name)));
            }
            if (!saw_kind) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    std::format("Node '{}' missing required 'kind' field", node.name)));
            }
            if (node.kind == MaterialNodeKind::NormalMap && !saw_float_val) {
                node.float_val = 1.0f;
            }
            if (node.kind == MaterialNodeKind::VoronoiNoise && !saw_float_val2) {
                node.float_val2 = 1.0f;
            }
            if (node.kind == MaterialNodeKind::UvRotator && !saw_vec2_val) {
                node.vec2_val = Float2{0.5f, 0.5f};
            }
            if ((node.kind == MaterialNodeKind::OneMinus || node.kind == MaterialNodeKind::Saturate) &&
                saw_x_val && !saw_float_val) {
                node.float_val = x_val_tmp;
            }
            if (graph.nodes.size() >= kMaxMaterialNodes) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("MaterialGraph exceeds maximum node count ({})", kMaxMaterialNodes)));
            }
            graph.nodes.push_back(std::move(node));
        } else if (*tok == "link") {
            auto from_id = lex.read_u32();
            if (!from_id) return std::unexpected(from_id.error());
            if (!lex.consume('.')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '.' in link source", lex.line)));
            }
            auto from_pin = lex.read_ident();
            if (!from_pin) return std::unexpected(from_pin.error());
            if (!lex.consume_arrow()) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '->' in link", lex.line)));
            }
            auto to_id = lex.read_u32();
            if (!to_id) return std::unexpected(to_id.error());
            if (!lex.consume('.')) {
                return std::unexpected(make_error(ErrorCode::ParseError, std::format("Line {}: expected '.' in link target", lex.line)));
            }
            auto to_pin = lex.read_ident();
            if (!to_pin) return std::unexpected(to_pin.error());
            (void)lex.consume(',');
            if (graph.links.size() >= kMaxMaterialLinks) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("MaterialGraph exceeds maximum link count ({})", kMaxMaterialLinks)));
            }
            graph.links.push_back(MaterialLink{*from_id, std::move(*from_pin), *to_id, std::move(*to_pin)});
        } else {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Line {}: unexpected token '{}' in material block", lex.line, *tok)));
        }
    }

    if (!closed_material) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unterminated material block: expected '}}'", lex.line)));
    }
    if (!lex.eof()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("Line {}: unexpected trailing tokens after material block", lex.line)));
    }

    if (auto vst = validate_material_graph(graph); !vst) {
        return std::unexpected(vst.error());
    }
    return graph;
}

Result<MaterialGraph> load_stmat(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Failed to open .stmat file: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();

    // Support both .stmat text DSL and JSON (.stmat.json or JSON-formatted .stmat)
    size_t first = 0;
    while (first < content.size() && std::isspace(static_cast<unsigned char>(content[first]))) {
        ++first;
    }
    if (first < content.size() && content[first] == '{') {
        auto jv = parse_json(content);
        if (!jv) return std::unexpected(jv.error());
        return material_graph_from_json(*jv);
    }
    return parse_stmat(content);
}

std::string format_stmat(const MaterialGraph& graph) {
    std::string out;
    out.reserve(512u + graph.nodes.size() * 144u + graph.links.size() * 32u);

    out += "material " + escape_quoted(graph.name) + " {\n";
    out += std::format("  version: {}\n", graph.version);
    out += std::format("  alpha_mode: \"{}\"\n", alpha_mode_str(graph.alpha_mode));
    out += "  alpha_cutoff: " + fmt_f(graph.alpha_cutoff) + "\n";

    for (const MaterialNode& n : graph.nodes) {
        out += std::format("\n  node {} {} {{\n", n.id, escape_quoted(n.name));
        out += std::format("    kind: {}\n", material_node_kind_name(n.kind));
        out += std::format("    pos: [{}, {}]\n", fmt_f(n.pos.x), fmt_f(n.pos.y));

        switch (n.kind) {
            case MaterialNodeKind::ConstantFloat:
                out += "    value: " + fmt_f(n.float_val) + "\n";
                if (!n.param_name.empty()) {
                    out += "    param_name: " + escape_quoted(n.param_name) + "\n";
                }
                break;
            case MaterialNodeKind::ScalarParam:
                out += "    value: " + fmt_f(n.float_val) + "\n";
                if (!n.param_name.empty()) {
                    out += "    param_name: " + escape_quoted(n.param_name) + "\n";
                }
                break;
            case MaterialNodeKind::ConstantVec3:
            case MaterialNodeKind::Vec3Param:
                out += std::format("    vec3: [{}, {}, {}]\n",
                                   fmt_f(n.vec3_val.x), fmt_f(n.vec3_val.y), fmt_f(n.vec3_val.z));
                if (!n.param_name.empty()) {
                    out += "    param_name: " + escape_quoted(n.param_name) + "\n";
                }
                break;
            case MaterialNodeKind::ConstantColor:
            case MaterialNodeKind::ColorParam:
                out += std::format("    color: [{}, {}, {}, {}]\n",
                                   fmt_f(n.vec4_val.x), fmt_f(n.vec4_val.y),
                                   fmt_f(n.vec4_val.z), fmt_f(n.vec4_val.w));
                if (!n.param_name.empty()) {
                    out += "    param_name: " + escape_quoted(n.param_name) + "\n";
                }
                break;
            case MaterialNodeKind::TextureSample:
                out += "    texture: " + escape_quoted(n.texture_uri) + "\n";
                out += std::format("    srgb: {}\n", n.texture_srgb ? "true" : "false");
                break;
            case MaterialNodeKind::TriplanarSample:
                out += "    texture: " + escape_quoted(n.texture_uri) + "\n";
                out += std::format("    srgb: {}\n", n.texture_srgb ? "true" : "false");
                out += "    scale: " + fmt_f(n.float_val) + "\n";
                out += "    sharpness: " + fmt_f(n.float_val2) + "\n";
                break;
            case MaterialNodeKind::ParallaxBump:
                if (!n.texture_uri.empty()) {
                    out += "    texture: " + escape_quoted(n.texture_uri) + "\n";
                }
                out += std::format("    srgb: {}\n", n.texture_srgb ? "true" : "false");
                out += "    height_scale: " + fmt_f(n.float_val) + "\n";
                out += "    bump_strength: " + fmt_f(n.float_val2) + "\n";
                out += std::format("    steps: {}\n", n.noise_octaves);
                break;
            case MaterialNodeKind::Time:
            case MaterialNodeKind::VertexColor:
            case MaterialNodeKind::WorldPos:
            case MaterialNodeKind::WorldNormal:
            case MaterialNodeKind::ViewDir:
                break;
            case MaterialNodeKind::UVPan:
            case MaterialNodeKind::UvPanner:
                out += std::format("    speed: [{}, {}]\n", fmt_f(n.vec2_val.x), fmt_f(n.vec2_val.y));
                out += std::format("    tiling: [{}, {}]\n", fmt_f(n.vec2_val2.x), fmt_f(n.vec2_val2.y));
                break;
            case MaterialNodeKind::UvRotator:
                out += "    angle: " + fmt_f(n.float_val) + "\n";
                out += "    rot_speed: " + fmt_f(n.float_val2) + "\n";
                out += std::format("    pivot: [{}, {}]\n", fmt_f(n.vec2_val.x), fmt_f(n.vec2_val.y));
                break;
            case MaterialNodeKind::ValueNoise:
                out += "    scale: " + fmt_f(n.float_val) + "\n";
                break;
            case MaterialNodeKind::FbmNoise:
                out += "    scale: " + fmt_f(n.float_val) + "\n";
                out += "    lacunarity: " + fmt_f(n.float_val2) + "\n";
                out += "    gain: " + fmt_f(n.float_val3) + "\n";
                out += std::format("    octaves: {}\n", n.noise_octaves);
                break;
            case MaterialNodeKind::VoronoiNoise:
                out += "    scale: " + fmt_f(n.float_val) + "\n";
                out += "    jitter: " + fmt_f(n.float_val2) + "\n";
                break;
            case MaterialNodeKind::DepthFade:
                out += "    fade_distance: " + fmt_f(n.float_val) + "\n";
                out += "    depth_offset: " + fmt_f(n.float_val2) + "\n";
                break;
            case MaterialNodeKind::Smoothstep:
                out += "    edge0: " + fmt_f(n.float_val) + "\n";
                out += "    edge1: " + fmt_f(n.float_val2) + "\n";
                out += "    x: " + fmt_f(n.float_val3) + "\n";
                break;
            case MaterialNodeKind::Remap:
                out += "    in_min: " + fmt_f(n.float_val) + "\n";
                out += "    in_max: " + fmt_f(n.float_val2) + "\n";
                out += "    out_min: " + fmt_f(n.vec2_val.x) + "\n";
                out += "    out_max: " + fmt_f(n.vec2_val.y) + "\n";
                out += "    x: " + fmt_f(n.float_val3) + "\n";
                out += std::format("    clamp: {}\n", n.clamp_output ? "true" : "false");
                break;
            case MaterialNodeKind::OneMinus:
            case MaterialNodeKind::Saturate:
                out += "    value: " + fmt_f(n.float_val) + "\n";
                break;
            case MaterialNodeKind::Math:
                out += std::format("    op: {}\n", material_math_op_name(n.math_op));
                out += "    a: " + fmt_f(n.float_val) + "\n";
                out += "    b: " + fmt_f(n.float_val2) + "\n";
                if (n.math_op == MaterialMathOp::Clamp) {
                    out += "    c: " + fmt_f(n.float_val3) + "\n";
                }
                break;
            case MaterialNodeKind::Lerp:
                out += "    t: " + fmt_f(n.float_val3) + "\n";
                break;
            case MaterialNodeKind::Fresnel:
                out += "    power: " + fmt_f(n.float_val) + "\n";
                out += "    bias: " + fmt_f(n.float_val2) + "\n";
                break;
            case MaterialNodeKind::NormalMap:
                out += "    strength: " + fmt_f(n.float_val) + "\n";
                break;
            case MaterialNodeKind::MasterPBR:
                out += std::format("    base_color: [{}, {}, {}]\n",
                                   fmt_f(n.master_base_color.x), fmt_f(n.master_base_color.y), fmt_f(n.master_base_color.z));
                out += "    metallic: " + fmt_f(n.master_metallic) + "\n";
                out += "    roughness: " + fmt_f(n.master_roughness) + "\n";
                out += "    ao: " + fmt_f(n.master_ao) + "\n";
                out += std::format("    emissive: [{}, {}, {}]\n",
                                   fmt_f(n.master_emissive.x), fmt_f(n.master_emissive.y), fmt_f(n.master_emissive.z));
                out += "    clearcoat: " + fmt_f(n.master_clearcoat) + "\n";
                out += "    clearcoat_roughness: " + fmt_f(n.master_clearcoat_roughness) + "\n";
                out += "    sheen: " + fmt_f(n.master_sheen) + "\n";
                out += std::format("    sheen_color: [{}, {}, {}]\n",
                                   fmt_f(n.master_sheen_color.x), fmt_f(n.master_sheen_color.y), fmt_f(n.master_sheen_color.z));
                if (n.master_sheen_roughness >= 0.0f) {
                    out += "    sheen_roughness: " + fmt_f(n.master_sheen_roughness) + "\n";
                }
                out += "    subsurface: " + fmt_f(n.master_subsurface) + "\n";
                out += std::format("    subsurface_color: [{}, {}, {}]\n",
                                   fmt_f(n.master_subsurface_color.x), fmt_f(n.master_subsurface_color.y), fmt_f(n.master_subsurface_color.z));
                if (std::abs(n.master_anisotropy) > 1e-6f) {
                    out += "    anisotropy: " + fmt_f(n.master_anisotropy) + "\n";
                }
                out += "    opacity: " + fmt_f(n.master_opacity) + "\n";
                break;
            case MaterialNodeKind::Custom:
                out += "    custom_type: " + escape_quoted(n.custom_type) + "\n";
                out += "    a: " + fmt_f(n.float_val) + "\n";
                out += "    b: " + fmt_f(n.float_val2) + "\n";
                out += "    t: " + fmt_f(n.float_val3) + "\n";
                break;
        }
        out += "  }\n";
    }

    if (!graph.links.empty()) {
        out += "\n";
        for (const MaterialLink& lk : graph.links) {
            out += std::format("  link {}.{} -> {}.{}\n",
                               lk.from_node, lk.from_pin, lk.to_node, lk.to_pin);
        }
    }

    out += "}\n";
    return out;
}

Status save_stmat(const std::filesystem::path& path, const MaterialGraph& graph) {
    if (auto vst = validate_material_graph(graph); !vst) {
        return vst;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating directory for .stmat: " + ec.message()));
        }
    }
    const std::string text = format_stmat(graph);
    static std::atomic<uint64_t> tmp_seq{0u};
    const uint64_t seq = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to create temp .stmat file"));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing temp .stmat file"));
        }
    }
    auto rst = core::os_atomic_replace_file(tmp_path, path);
    if (!rst) {
        std::filesystem::remove(tmp_path, ec);
    }
    return rst;
}

JsonValue material_graph_to_json(const MaterialGraph& graph) {
    JsonValue root = JsonValue::make_object();
    root.set("version", static_cast<double>(graph.version));
    root.set("name", graph.name);
    root.set("alpha_mode", std::string(alpha_mode_str(graph.alpha_mode)));
    root.set("alpha_cutoff", static_cast<double>(graph.alpha_cutoff));

    JsonValue nodes_arr = JsonValue::make_array();
    for (const MaterialNode& n : graph.nodes) {
        JsonValue nj = JsonValue::make_object();
        nj.set("id", static_cast<double>(n.id));
        nj.set("kind", std::string(material_node_kind_name(n.kind)));
        nj.set("name", n.name);
        nj.set("pos", to_json_f2(n.pos));
        nj.set("math_op", std::string(material_math_op_name(n.math_op)));
        nj.set("float_val", static_cast<double>(n.float_val));
        nj.set("float_val2", static_cast<double>(n.float_val2));
        nj.set("float_val3", static_cast<double>(n.float_val3));
        nj.set("vec2_val", to_json_f2(n.vec2_val));
        nj.set("vec2_val2", to_json_f2(n.vec2_val2));
        nj.set("vec3_val", to_json_f3(n.vec3_val));
        nj.set("vec4_val", to_json_f4(n.vec4_val));
        nj.set("texture_uri", n.texture_uri);
        nj.set("texture_srgb", n.texture_srgb);
        nj.set("noise_octaves", static_cast<double>(n.noise_octaves));
        nj.set("clamp_output", n.clamp_output);
        nj.set("param_name", n.param_name);
        nj.set("custom_type", n.custom_type);
        nj.set("master_base_color", to_json_f3(n.master_base_color));
        nj.set("master_metallic", static_cast<double>(n.master_metallic));
        nj.set("master_roughness", static_cast<double>(n.master_roughness));
        nj.set("master_ao", static_cast<double>(n.master_ao));
        nj.set("master_emissive", to_json_f3(n.master_emissive));
        nj.set("master_clearcoat", static_cast<double>(n.master_clearcoat));
        nj.set("master_clearcoat_roughness", static_cast<double>(n.master_clearcoat_roughness));
        nj.set("master_sheen", static_cast<double>(n.master_sheen));
        nj.set("master_sheen_color", to_json_f3(n.master_sheen_color));
        nj.set("master_sheen_roughness", static_cast<double>(n.master_sheen_roughness));
        nj.set("master_subsurface", static_cast<double>(n.master_subsurface));
        nj.set("master_subsurface_color", to_json_f3(n.master_subsurface_color));
        nj.set("master_anisotropy", static_cast<double>(n.master_anisotropy));
        nj.set("master_opacity", static_cast<double>(n.master_opacity));
        nodes_arr.push_back(std::move(nj));
    }
    root.set("nodes", std::move(nodes_arr));

    JsonValue links_arr = JsonValue::make_array();
    for (const MaterialLink& lk : graph.links) {
        JsonValue lj = JsonValue::make_object();
        lj.set("from_node", static_cast<double>(lk.from_node));
        lj.set("from_pin", lk.from_pin);
        lj.set("to_node", static_cast<double>(lk.to_node));
        lj.set("to_pin", lk.to_pin);
        links_arr.push_back(std::move(lj));
    }
    root.set("links", std::move(links_arr));
    return root;
}

Result<MaterialGraph> material_graph_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "MaterialGraph JSON must be an object"));
    }
    MaterialGraph g{};
    if (const auto* v = json.find("version")) {
        if (!try_json_u32(v, g.version)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialGraph JSON version"));
        }
    }
    if (const auto* nm = json.find("name"); nm && nm->is_string()) {
        g.name = nm->string_val;
    } else {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing MaterialGraph JSON name"));
    }
    if (const auto* am = json.find("alpha_mode")) {
        if (!am->is_string() || !parse_alpha_mode_str(am->string_val, g.alpha_mode)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialGraph JSON alpha_mode"));
        }
    }
    if (const auto* ac = json.find("alpha_cutoff")) {
        if (!try_json_f32(ac, g.alpha_cutoff)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialGraph JSON alpha_cutoff"));
        }
    }

    const auto* nodes_j = json.find("nodes");
    if (!nodes_j || !nodes_j->is_array()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "MaterialGraph JSON missing 'nodes' array"));
    }
    if (nodes_j->array_val.size() > kMaxMaterialNodes) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("MaterialGraph exceeds maximum node count ({})", kMaxMaterialNodes)));
    }
    g.nodes.reserve(nodes_j->array_val.size());
    for (const JsonValue& nj : nodes_j->array_val) {
        if (!nj.is_object()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "MaterialNode JSON entry must be object"));
        }
        MaterialNode n{};
        if (!try_json_u32(nj.find("id"), n.id)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "MaterialNode JSON missing valid 'id'"));
        }
        const auto* kj = nj.find("kind");
        if (!kj || !kj->is_string() || !parse_material_node_kind(kj->string_val, n.kind)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "MaterialNode JSON missing valid 'kind'"));
        }
        const auto* nnj = nj.find("name");
        if (!nnj || !nnj->is_string()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "MaterialNode JSON missing valid 'name'"));
        }
        n.name = nnj->string_val;
        if (const auto* p = nj.find("pos"); p && !try_json_f2(p, n.pos)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialNode JSON pos"));
        }
        if (const auto* mo = nj.find("math_op")) {
            if (!mo->is_string() || !parse_material_math_op(mo->string_val, n.math_op)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialNode JSON math_op"));
            }
        }
        if (const auto* f1 = nj.find("float_val")) {
            if (!try_json_f32(f1, n.float_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid float_val"));
        } else if (n.kind == MaterialNodeKind::NormalMap) {
            n.float_val = 1.0f;
        }
        if (const auto* f2 = nj.find("float_val2")) {
            if (!try_json_f32(f2, n.float_val2)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid float_val2"));
        } else if (n.kind == MaterialNodeKind::VoronoiNoise) {
            n.float_val2 = 1.0f;
        }
        if (const auto* f3 = nj.find("float_val3"); f3 && !try_json_f32(f3, n.float_val3)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid float_val3"));
        if (const auto* v2 = nj.find("vec2_val")) {
            if (!try_json_f2(v2, n.vec2_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid vec2_val"));
        } else if (n.kind == MaterialNodeKind::UvRotator) {
            n.vec2_val = Float2{0.5f, 0.5f};
        }
        if (const auto* v22 = nj.find("vec2_val2"); v22 && !try_json_f2(v22, n.vec2_val2)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid vec2_val2"));
        if (const auto* v3 = nj.find("vec3_val"); v3 && !try_json_f3(v3, n.vec3_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid vec3_val"));
        if (const auto* v4 = nj.find("vec4_val"); v4 && !try_json_f4(v4, n.vec4_val)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid vec4_val"));
        if (const auto* tu = nj.find("texture_uri"); tu && tu->is_string()) n.texture_uri = tu->string_val;
        if (const auto* ts = nj.find("texture_srgb"); ts && ts->is_bool()) n.texture_srgb = ts->bool_val;
        if (const auto* no = nj.find("noise_octaves"); no && !try_json_u32(no, n.noise_octaves)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid noise_octaves"));
        if (const auto* co = nj.find("clamp_output"); co && co->is_bool()) n.clamp_output = co->bool_val;
        if (const auto* pn = nj.find("param_name"); pn && pn->is_string()) n.param_name = pn->string_val;
        if (const auto* ct = nj.find("custom_type"); ct && ct->is_string()) n.custom_type = ct->string_val;
        if (const auto* mb = nj.find("master_base_color"); mb && !try_json_f3(mb, n.master_base_color)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_base_color"));
        if (const auto* mm = nj.find("master_metallic"); mm && !try_json_f32(mm, n.master_metallic)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_metallic"));
        if (const auto* mr = nj.find("master_roughness"); mr && !try_json_f32(mr, n.master_roughness)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_roughness"));
        if (const auto* ma = nj.find("master_ao"); ma && !try_json_f32(ma, n.master_ao)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_ao"));
        if (const auto* me = nj.find("master_emissive"); me && !try_json_f3(me, n.master_emissive)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_emissive"));
        if (const auto* mc = nj.find("master_clearcoat"); mc && !try_json_f32(mc, n.master_clearcoat)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_clearcoat"));
        if (const auto* mcr = nj.find("master_clearcoat_roughness"); mcr && !try_json_f32(mcr, n.master_clearcoat_roughness)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_clearcoat_roughness"));
        if (const auto* ms = nj.find("master_sheen"); ms && !try_json_f32(ms, n.master_sheen)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_sheen"));
        if (const auto* msc = nj.find("master_sheen_color"); msc && !try_json_f3(msc, n.master_sheen_color)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_sheen_color"));
        if (const auto* msr = nj.find("master_sheen_roughness"); msr && !try_json_f32(msr, n.master_sheen_roughness)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_sheen_roughness"));
        if (const auto* msub = nj.find("master_subsurface"); msub && !try_json_f32(msub, n.master_subsurface)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_subsurface"));
        if (const auto* msubc = nj.find("master_subsurface_color"); msubc && !try_json_f3(msubc, n.master_subsurface_color)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_subsurface_color"));
        if (const auto* man = nj.find("master_anisotropy"); man && !try_json_f32(man, n.master_anisotropy)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_anisotropy"));
        if (const auto* mop = nj.find("master_opacity"); mop && !try_json_f32(mop, n.master_opacity)) return std::unexpected(make_error(ErrorCode::ParseError, "Invalid master_opacity"));
        g.nodes.push_back(std::move(n));
    }

    if (const auto* links_j = json.find("links")) {
        if (!links_j->is_array()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "MaterialGraph JSON 'links' must be array"));
        }
        if (links_j->array_val.size() > kMaxMaterialLinks) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("MaterialGraph exceeds maximum link count ({})", kMaxMaterialLinks)));
        }
        g.links.reserve(links_j->array_val.size());
        for (const JsonValue& lj : links_j->array_val) {
            if (!lj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "MaterialLink JSON entry must be object"));
            }
            MaterialLink lk{};
            if (!try_json_u32(lj.find("from_node"), lk.from_node) ||
                !try_json_u32(lj.find("to_node"), lk.to_node)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialLink node id"));
            }
            const auto* fp = lj.find("from_pin");
            const auto* tp = lj.find("to_pin");
            if (!fp || !fp->is_string() || !tp || !tp->is_string()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid MaterialLink pin name"));
            }
            lk.from_pin = fp->string_val;
            lk.to_pin = tp->string_val;
            g.links.push_back(std::move(lk));
        }
    }

    if (auto vst = validate_material_graph(g); !vst) {
        return std::unexpected(vst.error());
    }
    return g;
}

Status validate_material_graph(const MaterialGraph& graph) {
    auto res = analyze_and_validate(graph);
    if (!res) {
        return std::unexpected(res.error());
    }
    return {};
}

bool would_create_material_cycle(const MaterialGraph& graph,
                                 uint32_t from_node,
                                 uint32_t to_node) noexcept {
    if (from_node == 0u || to_node == 0u || from_node == to_node) {
        return true;
    }
    std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
    for (const MaterialLink& lk : graph.links) {
        adj[lk.from_node].push_back(lk.to_node);
    }
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> stack;
    stack.push_back(to_node);
    while (!stack.empty()) {
        const uint32_t cur = stack.back();
        stack.pop_back();
        if (cur == from_node) {
            return true;
        }
        if (!visited.insert(cur).second) {
            continue;
        }
        auto it = adj.find(cur);
        if (it != adj.end()) {
            for (uint32_t nxt : it->second) {
                if (!visited.contains(nxt)) {
                    stack.push_back(nxt);
                }
            }
        }
    }
    return false;
}

Result<std::vector<uint32_t>> topological_sort_material_graph(const MaterialGraph& graph) {
    auto res = analyze_and_validate(graph);
    if (!res) {
        return std::unexpected(res.error());
    }
    return std::move(res->topo_order);
}

std::optional<uint32_t> resolve_material_node_id(const MaterialGraph& graph,
                                                 std::string_view id_or_name) noexcept {
    if (id_or_name.empty()) {
        return std::nullopt;
    }
    uint32_t parsed_id = 0u;
    const auto [ptr, ec] = std::from_chars(id_or_name.data(), id_or_name.data() + id_or_name.size(), parsed_id);
    if (ec == std::errc{} && ptr == id_or_name.data() + id_or_name.size() && parsed_id != 0u) {
        for (const MaterialNode& n : graph.nodes) {
            if (n.id == parsed_id) {
                return n.id;
            }
        }
    }
    for (const MaterialNode& n : graph.nodes) {
        if (n.name == id_or_name) {
            return n.id;
        }
    }
    return std::nullopt;
}

uint64_t compute_material_graph_hash(const MaterialGraph& graph) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, graph.version);
    h = hash_str(h, graph.name);
    h = hash_u64(h, graph.alpha_mode);
    h = hash_f32(h, graph.alpha_cutoff);

    std::vector<size_t> node_idx(graph.nodes.size());
    for (size_t i = 0; i < node_idx.size(); ++i) node_idx[i] = i;
    std::sort(node_idx.begin(), node_idx.end(), [&](size_t a, size_t b) {
        return graph.nodes[a].id < graph.nodes[b].id;
    });
    for (size_t idx : node_idx) {
        const MaterialNode& n = graph.nodes[idx];
        h = hash_u64(h, n.id);
        h = hash_u64(h, static_cast<uint64_t>(n.kind));
        h = hash_u64(h, static_cast<uint64_t>(n.math_op));
        h = hash_f32(h, n.float_val);
        h = hash_f32(h, n.float_val2);
        h = hash_f32(h, n.float_val3);
        h = hash_f32(h, n.vec2_val.x);
        h = hash_f32(h, n.vec2_val.y);
        h = hash_f32(h, n.vec2_val2.x);
        h = hash_f32(h, n.vec2_val2.y);
        h = hash_f32(h, n.vec3_val.x);
        h = hash_f32(h, n.vec3_val.y);
        h = hash_f32(h, n.vec3_val.z);
        h = hash_f32(h, n.vec4_val.x);
        h = hash_f32(h, n.vec4_val.y);
        h = hash_f32(h, n.vec4_val.z);
        h = hash_f32(h, n.vec4_val.w);
        h = hash_str(h, n.texture_uri);
        h = hash_u64(h, n.texture_srgb ? 1u : 0u);
        h = hash_u64(h, n.noise_octaves);
        h = hash_u64(h, n.clamp_output ? 1u : 0u);
        h = hash_str(h, n.param_name);
        h = hash_str(h, n.custom_type);
        h = hash_f32(h, n.master_base_color.x);
        h = hash_f32(h, n.master_base_color.y);
        h = hash_f32(h, n.master_base_color.z);
        h = hash_f32(h, n.master_metallic);
        h = hash_f32(h, n.master_roughness);
        h = hash_f32(h, n.master_ao);
        h = hash_f32(h, n.master_emissive.x);
        h = hash_f32(h, n.master_emissive.y);
        h = hash_f32(h, n.master_emissive.z);
        h = hash_f32(h, n.master_clearcoat);
        h = hash_f32(h, n.master_clearcoat_roughness);
        h = hash_f32(h, n.master_sheen);
        h = hash_f32(h, n.master_sheen_color.x);
        h = hash_f32(h, n.master_sheen_color.y);
        h = hash_f32(h, n.master_sheen_color.z);
        h = hash_f32(h, n.master_sheen_roughness);
        h = hash_f32(h, n.master_subsurface);
        h = hash_f32(h, n.master_subsurface_color.x);
        h = hash_f32(h, n.master_subsurface_color.y);
        h = hash_f32(h, n.master_subsurface_color.z);
        h = hash_f32(h, n.master_anisotropy);
        h = hash_f32(h, n.master_opacity);
    }

    std::vector<size_t> link_idx(graph.links.size());
    for (size_t i = 0; i < link_idx.size(); ++i) link_idx[i] = i;
    std::sort(link_idx.begin(), link_idx.end(), [&](size_t a, size_t b) {
        const MaterialLink& la = graph.links[a];
        const MaterialLink& lb = graph.links[b];
        if (la.to_node != lb.to_node) return la.to_node < lb.to_node;
        if (la.to_pin != lb.to_pin) return la.to_pin < lb.to_pin;
        if (la.from_node != lb.from_node) return la.from_node < lb.from_node;
        return la.from_pin < lb.from_pin;
    });
    for (size_t idx : link_idx) {
        const MaterialLink& lk = graph.links[idx];
        h = hash_u64(h, lk.from_node);
        h = hash_str(h, lk.from_pin);
        h = hash_u64(h, lk.to_node);
        h = hash_str(h, lk.to_pin);
    }
    return (h == 0u) ? 1u : h;
}

std::vector<std::string> extract_material_dependencies(const MaterialGraph& graph) {
    std::vector<std::string> deps;
    std::unordered_set<std::string> seen;
    for (const MaterialNode& n : graph.nodes) {
        if (node_uses_texture_slot(n.kind) &&
            !n.texture_uri.empty() &&
            !n.texture_uri.starts_with("proc://") &&
            !n.texture_uri.starts_with("tex://")) {
            if (seen.insert(n.texture_uri).second) {
                deps.push_back(n.texture_uri);
            }
        }
    }
    std::sort(deps.begin(), deps.end());
    return deps;
}

Result<std::vector<std::string>> extract_material_dependencies(const std::filesystem::path& stmat_path) {
    auto g = load_stmat(stmat_path);
    if (!g) {
        return std::unexpected(g.error());
    }
    return extract_material_dependencies(*g);
}

std::string make_non_bindless_material_glsl(std::string_view bindless_glsl) {
    std::string s(bindless_glsl);
    auto replace_all = [](std::string& target, std::string_view from, std::string_view to) {
        size_t p = 0;
        while ((p = target.find(from, p)) != std::string::npos) {
            target.replace(p, from.size(), to);
            p += to.size();
        }
    };
    replace_all(s, "#extension GL_EXT_nonuniform_qualifier : require", "// non-bindless fallback");
    replace_all(s, "sampler2D bindless_textures[1024];", "sampler2D bindless_textures[64];");
    replace_all(s, "nonuniformEXT(", "min(63u, ");
    return s;
}

std::string make_error_fallback_material_glsl(bool bindless_textures,
                                              bool nextgen_outputs,
                                              bool alpha_blend) {
    const bool emit_mrt = nextgen_outputs && !alpha_blend;
    std::string glsl;
    glsl.reserve(2048u);
    glsl += kGlslPreambleBindless;
    glsl += emit_mrt ? kGlslOutputsNextgen : kGlslOutputsSingle;
    glsl += R"GLSL(void main() {
    vec2 cell = floor(in_uv * 10.0) + floor(in_world_pos.xz * 2.0);
    float checker = mod(cell.x + cell.y, 2.0);
    vec3 magenta = vec3(1.0, 0.06, 0.82);
    vec3 dark = vec3(0.06, 0.03, 0.08);
    vec3 N = normalize(in_world_normal);
    float shade = 0.72 + 0.28 * max(N.y, 0.0);
    vec3 color = mix(dark, magenta, checker) * shade;
)GLSL";
    if (emit_mrt) {
        glsl += "    out_hdr_color = vec4(color, 1.0);\n";
        glsl += "    out_velocity = vec2(0.0);\n";
        glsl += "    out_normal_roughness = vec4(N * 0.5 + 0.5, 0.5);\n";
        glsl += "    out_reactive = 0.25;\n";
        glsl += "}\n";
    } else {
        glsl += "    out_hdr_color = vec4(color, 1.0);\n";
        glsl += "    out_reactive = 0.5;\n";
        glsl += "    out_transparency = 0.5;\n";
        glsl += "}\n";
    }
    if (!bindless_textures) {
        glsl = make_non_bindless_material_glsl(glsl);
    }
    return glsl;
}

void pack_material_parameter_slots(
    std::span<const MaterialParameterSlot> slots,
    std::span<const std::pair<std::string, Float4>> overrides,
    std::span<Float4> out_slots) noexcept {
    const size_t cap = std::min<size_t>(out_slots.size(), kMaxMaterialParamSlots);
    for (size_t i = 0u; i < cap; ++i) {
        out_slots[i] = Float4{0.0f, 0.0f, 0.0f, 1.0f};
    }
    for (const MaterialParameterSlot& s : slots) {
        if (s.slot_index < cap) {
            out_slots[s.slot_index] = s.default_value;
        }
    }
    for (const auto& [name, val] : overrides) {
        for (const MaterialParameterSlot& s : slots) {
            if (s.name == name && s.slot_index < cap) {
                if (s.type == MaterialPinType::Float) {
                    out_slots[s.slot_index] = Float4{val.x, val.x, val.x, 1.0f};
                } else if (s.type == MaterialPinType::Vec3) {
                    out_slots[s.slot_index] = Float4{val.x, val.y, val.z, 1.0f};
                } else {
                    out_slots[s.slot_index] = val;
                }
            }
        }
    }
}

const MaterialLineMapEntry* find_material_node_for_glsl_line(
    const std::vector<MaterialLineMapEntry>& line_map,
    uint32_t glsl_line) noexcept {
    if (glsl_line == 0u) {
        return nullptr;
    }
    for (const MaterialLineMapEntry& e : line_map) {
        if (glsl_line >= e.glsl_line_start && glsl_line <= e.glsl_line_end) {
            return &e;
        }
    }
    return nullptr;
}

const MaterialLineMapEntry* find_material_node_for_glsl_line(
    const CompiledMaterialGraph& compiled,
    uint32_t glsl_line) noexcept {
    return find_material_node_for_glsl_line(compiled.line_map, glsl_line);
}

std::vector<MaterialCompileDiagnostic> parse_glslc_diagnostics(
    std::string_view compiler_output,
    const std::vector<MaterialLineMapEntry>& line_map) {
    std::vector<MaterialCompileDiagnostic> diags;
    size_t pos = 0u;
    while (pos < compiler_output.size()) {
        size_t eol = compiler_output.find('\n', pos);
        if (eol == std::string_view::npos) {
            eol = compiler_output.size();
        }
        std::string_view line = compiler_output.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1u);
        }
        pos = (eol < compiler_output.size()) ? (eol + 1u) : compiler_output.size();
        if (line.empty()) {
            continue;
        }

        // Match glslc / glslang formats:
        //   1) "<path>:<line>: error: <msg>" / "<path>:<line>: warning: <msg>"
        //   2) "ERROR: 0:<line>: <msg>" / "WARNING: 0:<line>: <msg>"
        MaterialDiagnosticSeverity sev = MaterialDiagnosticSeverity::Error;
        bool matched = false;
        uint32_t glsl_line = 0u;
        std::string msg;

        const size_t err_pos = line.find(": error:");
        const size_t warn_pos = line.find(": warning:");
        const size_t note_pos = line.find(": note:");
        size_t tag_pos = std::string_view::npos;
        size_t tag_len = 0u;
        if (err_pos != std::string_view::npos) {
            tag_pos = err_pos;
            tag_len = 8u;
            sev = MaterialDiagnosticSeverity::Error;
        } else if (warn_pos != std::string_view::npos) {
            tag_pos = warn_pos;
            tag_len = 10u;
            sev = MaterialDiagnosticSeverity::Warning;
        } else if (note_pos != std::string_view::npos) {
            tag_pos = note_pos;
            tag_len = 7u;
            sev = MaterialDiagnosticSeverity::Info;
        }

        if (tag_pos != std::string_view::npos) {
            // Walk backward from tag_pos to extract :<line> (or :<line>:<col>)
            std::string_view prefix = line.substr(0u, tag_pos);
            const size_t last_colon = prefix.rfind(':');
            if (last_colon != std::string_view::npos) {
                std::string_view num_sv = prefix.substr(last_colon + 1u);
                uint32_t num_val = 0u;
                auto [p, ec] = std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), num_val);
                if (ec == std::errc{} && p == num_sv.data() + num_sv.size()) {
                    // Check if prefix before last_colon also ends in :<line> (when format is file:line:col)
                    std::string_view before_last = prefix.substr(0u, last_colon);
                    const size_t prev_colon = before_last.rfind(':');
                    uint32_t prev_val = 0u;
                    bool has_prev_num = false;
                    if (prev_colon != std::string_view::npos) {
                        std::string_view psv = before_last.substr(prev_colon + 1u);
                        auto [pp, pec] = std::from_chars(psv.data(), psv.data() + psv.size(), prev_val);
                        has_prev_num = (pec == std::errc{} && pp == psv.data() + psv.size());
                    }
                    glsl_line = has_prev_num ? prev_val : num_val;
                    msg = std::string(line.substr(tag_pos + tag_len));
                    while (!msg.empty() && msg.front() == ' ') msg.erase(msg.begin());
                    matched = true;
                }
            }
        } else if (line.starts_with("ERROR:") || line.starts_with("WARNING:")) {
            sev = line.starts_with("WARNING:") ? MaterialDiagnosticSeverity::Warning : MaterialDiagnosticSeverity::Error;
            const size_t c1 = line.find(':');
            const size_t c2 = (c1 != std::string_view::npos) ? line.find(':', c1 + 1u) : std::string_view::npos;
            const size_t c3 = (c2 != std::string_view::npos) ? line.find(':', c2 + 1u) : std::string_view::npos;
            if (c2 != std::string_view::npos && c3 != std::string_view::npos) {
                std::string_view lsv = line.substr(c2 + 1u, c3 - c2 - 1u);
                uint32_t lv = 0u;
                auto [p, ec] = std::from_chars(lsv.data(), lsv.data() + lsv.size(), lv);
                if (ec == std::errc{} && p == lsv.data() + lsv.size()) {
                    glsl_line = lv;
                    msg = std::string(line.substr(c3 + 1u));
                    while (!msg.empty() && msg.front() == ' ') msg.erase(msg.begin());
                    matched = true;
                }
            }
        }

        if (matched) {
            MaterialCompileDiagnostic d{};
            d.glsl_line = glsl_line;
            d.severity = sev;
            d.message = std::move(msg);
            if (const MaterialLineMapEntry* entry = find_material_node_for_glsl_line(line_map, glsl_line)) {
                d.node_id = entry->node_id;
                d.node_name = entry->node_name;
            }
            diags.push_back(std::move(d));
        }
    }
    return diags;
}

Result<CompiledMaterialGraph> compile_material_graph(const MaterialGraph& graph,
                                                     const MaterialCompileOptions& opts) {
    auto analyzed_res = analyze_and_validate(graph);
    if (!analyzed_res) {
        return std::unexpected(analyzed_res.error());
    }
    const AnalyzedGraph& ag = *analyzed_res;

    if (opts.debug_preview_node_id != 0u && !ag.node_by_id.contains(opts.debug_preview_node_id)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Solo preview node id {} does not exist in material '{}'",
                        opts.debug_preview_node_id, graph.name)));
    }

    // Assign up to 4 unique (texture_uri, srgb) textures from TextureSample/TriplanarSample/ParallaxBump nodes
    std::array<std::string, 4> slot_uris{};
    std::array<bool, 4> slot_srgb{true, false, false, true};
    std::unordered_map<std::string, uint32_t> uri_to_slot;
    uint32_t used_slots = 0u;

    auto tex_slot_key = [](std::string_view uri, bool srgb) {
        std::string k;
        k.reserve(uri.size() + 2u);
        k.append(uri);
        k.push_back(srgb ? '\x01' : '\x00');
        return k;
    };

    bool need_noise_helpers = false;
    std::vector<MaterialParameterSlot> param_slots;
    std::unordered_map<std::string, uint32_t> param_name_to_slot;
    std::unordered_map<uint32_t, uint32_t> node_to_param_slot;

    for (uint32_t nid : ag.topo_order) {
        const MaterialNode& n = *ag.node_by_id.at(nid);
        if (n.kind == MaterialNodeKind::ValueNoise ||
            n.kind == MaterialNodeKind::FbmNoise ||
            n.kind == MaterialNodeKind::VoronoiNoise) {
            need_noise_helpers = true;
        }
        if (node_uses_texture_slot(n.kind) && !n.texture_uri.empty()) {
            const std::string skey = tex_slot_key(n.texture_uri, n.texture_srgb);
            if (!uri_to_slot.contains(skey)) {
                if (used_slots >= 4u) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "MaterialGraph references more than 4 unique texture slots"));
                }
                slot_uris[used_slots] = n.texture_uri;
                slot_srgb[used_slots] = n.texture_srgb;
                uri_to_slot.emplace(skey, used_slots);
                ++used_slots;
            }
        }
        if (is_parameter_node(n)) {
            const std::string pname = resolved_param_name(n);
            MaterialPinType ptype = MaterialPinType::Float;
            Float4 pdef{0.0f, 0.0f, 0.0f, 1.0f};
            if (n.kind == MaterialNodeKind::ScalarParam || n.kind == MaterialNodeKind::ConstantFloat) {
                ptype = MaterialPinType::Float;
                pdef = Float4{n.float_val, n.float_val, n.float_val, 1.0f};
            } else if (n.kind == MaterialNodeKind::Vec3Param || n.kind == MaterialNodeKind::ConstantVec3) {
                ptype = MaterialPinType::Vec3;
                pdef = Float4{n.vec3_val.x, n.vec3_val.y, n.vec3_val.z, 1.0f};
            } else {
                ptype = MaterialPinType::Vec4;
                pdef = n.vec4_val;
            }
            auto pit = param_name_to_slot.find(pname);
            if (pit != param_name_to_slot.end()) {
                if (param_slots[pit->second].type != ptype) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("Conflicting parameter types for shared parameter name '{}'", pname)));
                }
                node_to_param_slot[nid] = pit->second;
            } else {
                if (param_slots.size() >= kMaxMaterialParamSlots) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        std::format("MaterialGraph exceeds maximum {} runtime parameter slots",
                                    kMaxMaterialParamSlots)));
                }
                const uint32_t sidx = static_cast<uint32_t>(param_slots.size());
                param_name_to_slot.emplace(pname, sidx);
                node_to_param_slot[nid] = sidx;
                param_slots.push_back(MaterialParameterSlot{pname, nid, sidx, ptype, pdef});
            }
        }
    }

    auto slot_field_expr = [](uint32_t slot) -> const char* {
        switch (slot) {
            case 0u: return "mat.albedo_tex_idx";
            case 1u: return "mat.normal_tex_idx";
            case 2u: return "mat.orm_tex_idx";
            case 3u:
            default: return "mat.emissive_tex_idx";
        }
    };

    struct CpuPinVal {
        MaterialPinType type = MaterialPinType::Float;
        float f = 0.0f;
        Float2 v2{0.0f, 0.0f};
        Float3 v3{0.0f, 0.0f, 0.0f};
        Float4 v4{1.0f, 1.0f, 1.0f, 1.0f};
    };
    struct GlslPinExpr {
        MaterialPinType type = MaterialPinType::Float;
        std::string expr;
    };

    std::unordered_map<std::string, CpuPinVal> cpu_vals;
    std::unordered_map<std::string, GlslPinExpr> glsl_vals;
    std::unordered_map<uint32_t, int> node_tex_slot;

    auto key_for = [](uint32_t nid, std::string_view pin) {
        return std::format("{}:{}", nid, pin);
    };

    auto lookup_link = [&](uint32_t nid, std::string_view pin) -> const MaterialLink* {
        auto it = ag.incoming.find(nid);
        if (it == ag.incoming.end()) return nullptr;
        const MaterialNode& tn = *ag.node_by_id.at(nid);
        const std::string canon = std::string(canonical_input_pin_name(tn.kind, pin));
        auto pit = it->second.find(canon);
        return (pit == it->second.end()) ? nullptr : pit->second;
    };

    auto get_glsl_float = [&](uint32_t nid, std::string_view pin, float def_val) -> std::string {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) return fmt_glsl_f(def_val);
        return glsl_vals.at(key_for(lk->from_node, lk->from_pin)).expr;
    };

    auto get_glsl_vec2 = [&](uint32_t nid, std::string_view pin, std::string_view def_expr) -> std::string {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) return std::string(def_expr);
        return glsl_vals.at(key_for(lk->from_node, lk->from_pin)).expr;
    };

    auto get_glsl_vec3 = [&](uint32_t nid, std::string_view pin, Float3 def_val) -> std::string {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) {
            return std::format("vec3({}, {}, {})", fmt_glsl_f(def_val.x), fmt_glsl_f(def_val.y), fmt_glsl_f(def_val.z));
        }
        const GlslPinExpr& src = glsl_vals.at(key_for(lk->from_node, lk->from_pin));
        if (src.type == MaterialPinType::Float) return "vec3(" + src.expr + ")";
        if (src.type == MaterialPinType::Vec4)  return "(" + src.expr + ").rgb";
        return src.expr;
    };

    auto get_glsl_vec3_expr_default = [&](uint32_t nid, std::string_view pin, std::string_view def_expr) -> std::string {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) return std::string(def_expr);
        const GlslPinExpr& src = glsl_vals.at(key_for(lk->from_node, lk->from_pin));
        if (src.type == MaterialPinType::Float) return "vec3(" + src.expr + ")";
        if (src.type == MaterialPinType::Vec4)  return "(" + src.expr + ").rgb";
        return src.expr;
    };

    auto get_cpu_float = [&](uint32_t nid, std::string_view pin, float def_val) -> float {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) return def_val;
        return cpu_vals.at(key_for(lk->from_node, lk->from_pin)).f;
    };

    auto get_cpu_vec2 = [&](uint32_t nid, std::string_view pin, Float2 def_val) -> Float2 {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) return def_val;
        return cpu_vals.at(key_for(lk->from_node, lk->from_pin)).v2;
    };

    auto get_cpu_vec3 = [&](uint32_t nid, std::string_view pin, Float3 def_val) -> Float3 {
        const MaterialLink* lk = lookup_link(nid, pin);
        if (!lk) return def_val;
        const CpuPinVal& src = cpu_vals.at(key_for(lk->from_node, lk->from_pin));
        if (src.type == MaterialPinType::Float) return Float3{src.f, src.f, src.f};
        if (src.type == MaterialPinType::Vec4)  return Float3{src.v4.x, src.v4.y, src.v4.z};
        return src.v3;
    };

    bool uses_time = false;
    bool uses_fresnel = false;
    bool uses_uv_pan = false;
    bool uses_triplanar = false;
    bool uses_parallax = false;
    bool uses_anisotropy = false;

    const bool alpha_blend = (graph.alpha_mode == 2u);
    const bool emit_mrt = opts.nextgen_outputs && !alpha_blend;

    GlslLineBuilder glsl{};
    glsl.source.reserve(16384u);
    glsl.append_block(kGlslPreambleBindless, 0u, "", "preamble");
    glsl.append_block(emit_mrt ? kGlslOutputsNextgen : kGlslOutputsSingle, 0u, "", "preamble");
    glsl.append_block(kGlslBindingsAndBrdf, 0u, "", "preamble");
    if (need_noise_helpers) {
        glsl.append_block(kGlslProceduralNoiseHelpers, 0u, "", "helpers");
    }
    if (opts.debug_preview_node_id != 0u && opts.debug_preview_false_color) {
        glsl.append_block(kGlslFalseColorHelper, 0u, "", "helpers");
    }

    glsl.append_block(
        "void main() {\n"
        "    GpuMaterialData mat = materials[in_material_id];\n"
        "    float u_time = ubo.ambient_color.w;\n"
        "    float geom_N_len = length(in_world_normal);\n"
        "    vec3 geom_N = (geom_N_len > 1e-5) ? (in_world_normal / geom_N_len) : vec3(0.0, 1.0, 0.0);\n"
        "    vec3 T_raw = in_world_tangent - geom_N * dot(geom_N, in_world_tangent);\n"
        "    float T_len = length(T_raw);\n"
        "    vec3 T = (T_len > 1e-5) ? (T_raw / T_len) : normalize(cross((abs(geom_N.y) < 0.99) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), geom_N));\n"
        "    vec3 B = cross(geom_N, T);\n"
        "    mat3 TBN = mat3(T, B, geom_N);\n"
        "    vec3 V_raw = ubo.camera_pos.xyz - in_world_pos;\n"
        "    float V_len = length(V_raw);\n"
        "    vec3 V = (V_len > 1e-5) ? (V_raw / V_len) : vec3(0.0, 0.0, 1.0);\n"
        "    float geom_NdotV = clamp(dot(geom_N, V), 0.0, 1.0);\n\n",
        0u, "", "preamble");

    SceneMaterial baked{};
    baked.albedo_tex = slot_uris[0];
    baked.normal_tex = slot_uris[1];
    baked.orm_tex = slot_uris[2];
    baked.emissive_tex = slot_uris[3];
    baked.alpha_mode = graph.alpha_mode;
    baked.alpha_cutoff = graph.alpha_cutoff;

    auto sanitize_f = [](float v) noexcept -> float {
        return std::isfinite(v) ? v : 0.0f;
    };
    auto sanitize_f3 = [](Float3 v) noexcept -> Float3 {
        return Float3{
            std::isfinite(v.x) ? v.x : 0.0f,
            std::isfinite(v.y) ? v.y : 0.0f,
            std::isfinite(v.z) ? v.z : 0.0f
        };
    };

    auto resolve_tex_slot = [&](uint32_t nid, const MaterialNode& n) -> int {
        int resolved_slot = -1;
        if (!n.texture_uri.empty()) {
            if (auto sit = uri_to_slot.find(tex_slot_key(n.texture_uri, n.texture_srgb));
                sit != uri_to_slot.end()) {
                resolved_slot = static_cast<int>(sit->second);
            }
        } else if (const MaterialLink* tex_lk = lookup_link(nid, "tex")) {
            if (auto uit = node_tex_slot.find(tex_lk->from_node); uit != node_tex_slot.end()) {
                resolved_slot = uit->second;
            }
        }
        node_tex_slot[nid] = resolved_slot;
        return resolved_slot;
    };

    for (uint32_t nid : ag.topo_order) {
        const MaterialNode& n = *ag.node_by_id.at(nid);
        const std::string pfx = std::format("n_{}", n.id);
        std::ostringstream nb;
        if (opts.emit_node_comments) {
            nb << "    // @node:" << n.id << ":" << sanitize_glsl_comment(n.name) << "\n";
        }
        std::string_view section_name = (n.kind == MaterialNodeKind::MasterPBR) ? "master_pbr" : "node";

        switch (n.kind) {
            case MaterialNodeKind::ConstantFloat:
            case MaterialNodeKind::ScalarParam: {
                const std::string vn = pfx + "_val";
                if (auto pit = node_to_param_slot.find(nid); pit != node_to_param_slot.end()) {
                    nb << "    float " << vn << " = mat_params[in_material_id * kMaterialParamStride + "
                       << pit->second << "u].x;\n";
                } else {
                    nb << "    float " << vn << " = " << fmt_glsl_f(n.float_val) << ";\n";
                }
                glsl_vals[key_for(nid, "value")] = {MaterialPinType::Float, vn};
                CpuPinVal cv{}; cv.type = MaterialPinType::Float; cv.f = n.float_val;
                cpu_vals[key_for(nid, "value")] = cv;
                break;
            }
            case MaterialNodeKind::ConstantVec3:
            case MaterialNodeKind::Vec3Param: {
                const std::string vn = pfx + "_val";
                if (auto pit = node_to_param_slot.find(nid); pit != node_to_param_slot.end()) {
                    nb << "    vec3 " << vn << " = mat_params[in_material_id * kMaterialParamStride + "
                       << pit->second << "u].xyz;\n";
                } else {
                    nb << "    vec3 " << vn << " = vec3(" << fmt_glsl_f(n.vec3_val.x) << ", "
                       << fmt_glsl_f(n.vec3_val.y) << ", " << fmt_glsl_f(n.vec3_val.z) << ");\n";
                }
                glsl_vals[key_for(nid, "value")] = {MaterialPinType::Vec3, vn};
                CpuPinVal cv{}; cv.type = MaterialPinType::Vec3; cv.v3 = n.vec3_val;
                cpu_vals[key_for(nid, "value")] = cv;
                break;
            }
            case MaterialNodeKind::ConstantColor:
            case MaterialNodeKind::ColorParam: {
                const std::string vn = pfx + "_rgba";
                if (auto pit = node_to_param_slot.find(nid); pit != node_to_param_slot.end()) {
                    nb << "    vec4 " << vn << " = mat_params[in_material_id * kMaterialParamStride + "
                       << pit->second << "u];\n";
                } else {
                    nb << "    vec4 " << vn << " = vec4(" << fmt_glsl_f(n.vec4_val.x) << ", "
                       << fmt_glsl_f(n.vec4_val.y) << ", " << fmt_glsl_f(n.vec4_val.z) << ", "
                       << fmt_glsl_f(n.vec4_val.w) << ");\n";
                }
                glsl_vals[key_for(nid, "rgba")] = {MaterialPinType::Vec4, vn};
                glsl_vals[key_for(nid, "rgb")]  = {MaterialPinType::Vec3, vn + ".rgb"};
                glsl_vals[key_for(nid, "a")]    = {MaterialPinType::Float, vn + ".a"};
                CpuPinVal cv4{}; cv4.type = MaterialPinType::Vec4; cv4.v4 = n.vec4_val;
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{n.vec4_val.x, n.vec4_val.y, n.vec4_val.z};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = n.vec4_val.w;
                cpu_vals[key_for(nid, "rgba")] = cv4;
                cpu_vals[key_for(nid, "rgb")] = cv3;
                cpu_vals[key_for(nid, "a")] = cv1;
                break;
            }
            case MaterialNodeKind::TextureSample: {
                const std::string uv_expr = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string vn = pfx + "_tex";
                const int resolved_slot = resolve_tex_slot(nid, n);
                if (resolved_slot >= 0) {
                    nb << "    vec4 " << vn << " = texture(bindless_textures[nonuniformEXT("
                       << slot_field_expr(static_cast<uint32_t>(resolved_slot)) << ")], " << uv_expr << ", lgt.tex_lod_bias);\n";
                } else {
                    nb << "    vec4 " << vn << " = vec4(1.0);\n";
                }
                glsl_vals[key_for(nid, "rgba")] = {MaterialPinType::Vec4, vn};
                glsl_vals[key_for(nid, "rgb")]  = {MaterialPinType::Vec3, vn + ".rgb"};
                glsl_vals[key_for(nid, "r")]    = {MaterialPinType::Float, vn + ".r"};
                glsl_vals[key_for(nid, "g")]    = {MaterialPinType::Float, vn + ".g"};
                glsl_vals[key_for(nid, "b")]    = {MaterialPinType::Float, vn + ".b"};
                glsl_vals[key_for(nid, "a")]    = {MaterialPinType::Float, vn + ".a"};
                glsl_vals[key_for(nid, "texture")] = {MaterialPinType::Texture2D, vn};

                CpuPinVal cv4{}; cv4.type = MaterialPinType::Vec4; cv4.v4 = Float4{1.0f, 1.0f, 1.0f, 1.0f};
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{1.0f, 1.0f, 1.0f};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = 1.0f;
                cpu_vals[key_for(nid, "rgba")] = cv4;
                cpu_vals[key_for(nid, "rgb")] = cv3;
                cpu_vals[key_for(nid, "r")] = cv1;
                cpu_vals[key_for(nid, "g")] = cv1;
                cpu_vals[key_for(nid, "b")] = cv1;
                cpu_vals[key_for(nid, "a")] = cv1;
                cpu_vals[key_for(nid, "texture")] = cv4;
                break;
            }
            case MaterialNodeKind::TriplanarSample: {
                uses_triplanar = true;
                const int resolved_slot = resolve_tex_slot(nid, n);
                const float def_scale = (std::abs(n.float_val) > 1e-6f) ? n.float_val : 1.0f;
                const float def_sharp = (n.float_val2 > 0.0f) ? n.float_val2 : 4.0f;
                const std::string wp_e = get_glsl_vec3_expr_default(nid, "world_pos", "in_world_pos");
                const std::string wn_e = get_glsl_vec3_expr_default(nid, "world_normal", "geom_N");
                const std::string sc_e = get_glsl_float(nid, "scale", def_scale);
                const std::string sh_e = get_glsl_float(nid, "sharpness", def_sharp);
                const std::string vn = pfx + "_tri";

                if (resolved_slot >= 0) {
                    const char* sfield = slot_field_expr(static_cast<uint32_t>(resolved_slot));
                    nb << "    vec3 " << pfx << "_wn_raw = (" << wn_e << ");\n";
                    nb << "    float " << pfx << "_wn_len = length(" << pfx << "_wn_raw);\n";
                    nb << "    vec3 " << pfx << "_wn = (" << pfx << "_wn_len > 1e-5) ? (" << pfx << "_wn_raw / " << pfx << "_wn_len) : vec3(0.0, 1.0, 0.0);\n";
                    nb << "    float " << pfx << "_sh = clamp((" << sh_e << "), 0.25, 32.0);\n";
                    nb << "    vec3 " << pfx << "_w = pow(max(abs(" << pfx << "_wn), vec3(1e-4)), vec3(" << pfx << "_sh));\n";
                    nb << "    " << pfx << "_w /= max(" << pfx << "_w.x + " << pfx << "_w.y + " << pfx << "_w.z, 1e-6);\n";
                    nb << "    vec3 " << pfx << "_p = (" << wp_e << ") * (" << sc_e << ");\n";
                    nb << "    vec4 " << pfx << "_sx = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << pfx << "_p.zy, lgt.tex_lod_bias);\n";
                    nb << "    vec4 " << pfx << "_sy = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << pfx << "_p.xz, lgt.tex_lod_bias);\n";
                    nb << "    vec4 " << pfx << "_sz = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << pfx << "_p.xy, lgt.tex_lod_bias);\n";
                    nb << "    vec4 " << vn << " = " << pfx << "_sx * " << pfx << "_w.x + " << pfx << "_sy * " << pfx << "_w.y + " << pfx << "_sz * " << pfx << "_w.z;\n";
                } else {
                    nb << "    vec4 " << vn << " = vec4(1.0);\n";
                }
                glsl_vals[key_for(nid, "rgba")] = {MaterialPinType::Vec4, vn};
                glsl_vals[key_for(nid, "rgb")]  = {MaterialPinType::Vec3, vn + ".rgb"};
                glsl_vals[key_for(nid, "r")]    = {MaterialPinType::Float, vn + ".r"};
                glsl_vals[key_for(nid, "g")]    = {MaterialPinType::Float, vn + ".g"};
                glsl_vals[key_for(nid, "b")]    = {MaterialPinType::Float, vn + ".b"};
                glsl_vals[key_for(nid, "a")]    = {MaterialPinType::Float, vn + ".a"};
                glsl_vals[key_for(nid, "texture")] = {MaterialPinType::Texture2D, vn};

                CpuPinVal cv4{}; cv4.type = MaterialPinType::Vec4; cv4.v4 = Float4{1.0f, 1.0f, 1.0f, 1.0f};
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{1.0f, 1.0f, 1.0f};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = 1.0f;
                cpu_vals[key_for(nid, "rgba")] = cv4;
                cpu_vals[key_for(nid, "rgb")] = cv3;
                cpu_vals[key_for(nid, "r")] = cv1;
                cpu_vals[key_for(nid, "g")] = cv1;
                cpu_vals[key_for(nid, "b")] = cv1;
                cpu_vals[key_for(nid, "a")] = cv1;
                cpu_vals[key_for(nid, "texture")] = cv4;
                break;
            }
            case MaterialNodeKind::ParallaxBump: {
                uses_parallax = true;
                const int resolved_slot = resolve_tex_slot(nid, n);
                const float def_hscale = (std::abs(n.float_val) > 1e-6f) ? n.float_val : 0.04f;
                const float def_str = (n.float_val2 > 0.0f) ? n.float_val2 : 2.0f;
                const uint32_t steps = std::clamp(n.noise_octaves, 1u, 16u);
                const std::string uv_e = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string hs_e = get_glsl_float(nid, "height_scale", def_hscale);
                const std::string st_e = get_glsl_float(nid, "strength", def_str);
                const std::string v_uv = pfx + "_uv";
                const std::string v_nrm = pfx + "_nrm";
                const std::string v_h = pfx + "_h";

                nb << "    vec3 " << pfx << "_vts_raw = transpose(TBN) * V;\n";
                nb << "    float " << pfx << "_vts_len = length(" << pfx << "_vts_raw);\n";
                nb << "    vec3 " << pfx << "_vts = (" << pfx << "_vts_len > 1e-5) ? (" << pfx << "_vts_raw / " << pfx << "_vts_len) : vec3(0.0, 0.0, 1.0);\n";
                nb << "    float " << pfx << "_hs = clamp((" << hs_e << "), -0.5, 0.5);\n";
                nb << "    float " << pfx << "_st = clamp((" << st_e << "), -16.0, 16.0);\n";
                if (resolved_slot >= 0) {
                    const char* sfield = slot_field_expr(static_cast<uint32_t>(resolved_slot));
                    nb << "    vec2 " << pfx << "_pdir = (" << pfx << "_vts.xy / max(" << pfx << "_vts.z, 0.2)) * " << pfx << "_hs;\n";
                    nb << "    float " << pfx << "_ldepth = 1.0 / float(" << steps << "u);\n";
                    nb << "    vec2 " << pfx << "_duv = " << pfx << "_pdir * " << pfx << "_ldepth;\n";
                    nb << "    vec2 " << v_uv << " = (" << uv_e << ");\n";
                    nb << "    float " << pfx << "_cur_layer = 0.0;\n";
                    nb << "    float " << v_h << " = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << v_uv << ", lgt.tex_lod_bias).r;\n";
                    nb << "    for (uint " << pfx << "_i = 0u; " << pfx << "_i < " << steps << "u; ++" << pfx << "_i) {\n";
                    nb << "        if (" << pfx << "_cur_layer >= (1.0 - " << v_h << ")) break;\n";
                    nb << "        " << v_uv << " -= " << pfx << "_duv;\n";
                    nb << "        " << v_h << " = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << v_uv << ", lgt.tex_lod_bias).r;\n";
                    nb << "        " << pfx << "_cur_layer += " << pfx << "_ldepth;\n";
                    nb << "    }\n";
                    nb << "    float " << pfx << "_hL = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << v_uv << " - vec2(0.004, 0.0), lgt.tex_lod_bias).r;\n";
                    nb << "    float " << pfx << "_hR = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << v_uv << " + vec2(0.004, 0.0), lgt.tex_lod_bias).r;\n";
                    nb << "    float " << pfx << "_hD = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << v_uv << " - vec2(0.0, 0.004), lgt.tex_lod_bias).r;\n";
                    nb << "    float " << pfx << "_hU = texture(bindless_textures[nonuniformEXT(" << sfield << ")], " << v_uv << " + vec2(0.0, 0.004), lgt.tex_lod_bias).r;\n";
                    nb << "    vec3 " << v_nrm << " = normalize(vec3(clamp((" << pfx << "_hL - " << pfx << "_hR) * " << pfx << "_st, -32.0, 32.0), clamp(("
                       << pfx << "_hD - " << pfx << "_hU) * " << pfx << "_st, -32.0, 32.0), 1.0));\n";
                } else {
                    const std::string h_in = get_glsl_float(nid, "height", 0.5f);
                    nb << "    float " << v_h << " = clamp((" << h_in << "), -1024.0, 1024.0);\n";
                    nb << "    vec2 " << v_uv << " = (" << uv_e << ") - (" << pfx << "_vts.xy / max(" << pfx
                       << "_vts.z, 0.2)) * ((" << v_h << " - 0.5) * " << pfx << "_hs);\n";
                    nb << "    vec3 " << v_nrm << " = normalize(vec3(clamp(-dFdx(" << v_h << ") * " << pfx
                       << "_st, -32.0, 32.0), clamp(-dFdy(" << v_h << ") * " << pfx << "_st, -32.0, 32.0), 1.0));\n";
                }
                glsl_vals[key_for(nid, "uv")]     = {MaterialPinType::Vec2, v_uv};
                glsl_vals[key_for(nid, "normal")] = {MaterialPinType::Vec3, v_nrm};
                glsl_vals[key_for(nid, "height")] = {MaterialPinType::Float, v_h};

                CpuPinVal cv2{}; cv2.type = MaterialPinType::Vec2; cv2.v2 = get_cpu_vec2(nid, "uv", Float2{0.5f, 0.5f});
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{0.0f, 0.0f, 1.0f};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = sanitize_f(get_cpu_float(nid, "height", 0.5f));
                cpu_vals[key_for(nid, "uv")] = cv2;
                cpu_vals[key_for(nid, "normal")] = cv3;
                cpu_vals[key_for(nid, "height")] = cv1;
                break;
            }
            case MaterialNodeKind::Time: {
                uses_time = true;
                const std::string vt = pfx + "_t";
                const std::string vs = pfx + "_sin";
                const std::string vc = pfx + "_cos";
                nb << "    float " << vt << " = u_time;\n";
                nb << "    float " << vs << " = sin(u_time);\n";
                nb << "    float " << vc << " = cos(u_time);\n";
                glsl_vals[key_for(nid, "time")]     = {MaterialPinType::Float, vt};
                glsl_vals[key_for(nid, "sin_time")] = {MaterialPinType::Float, vs};
                glsl_vals[key_for(nid, "cos_time")] = {MaterialPinType::Float, vc};
                CpuPinVal ct{}; ct.type = MaterialPinType::Float; ct.f = 0.0f;
                CpuPinVal cs{}; cs.type = MaterialPinType::Float; cs.f = 0.0f;
                CpuPinVal cc{}; cc.type = MaterialPinType::Float; cc.f = 1.0f;
                cpu_vals[key_for(nid, "time")] = ct;
                cpu_vals[key_for(nid, "sin_time")] = cs;
                cpu_vals[key_for(nid, "cos_time")] = cc;
                break;
            }
            case MaterialNodeKind::UVPan:
            case MaterialNodeKind::UvPanner: {
                uses_uv_pan = true;
                const std::string uv_in = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string t_in = lookup_link(nid, "time")
                    ? get_glsl_float(nid, "time", 0.0f)
                    : std::string("u_time");
                if (!lookup_link(nid, "time")) {
                    uses_time = true;
                }
                const std::string vn = pfx + "_uv";
                nb << "    vec2 " << vn << " = (" << uv_in << ") * vec2("
                   << fmt_glsl_f(n.vec2_val2.x) << ", " << fmt_glsl_f(n.vec2_val2.y)
                   << ") + vec2(" << fmt_glsl_f(n.vec2_val.x) << ", " << fmt_glsl_f(n.vec2_val.y)
                   << ") * (" << t_in << ");\n";
                glsl_vals[key_for(nid, "uv")] = {MaterialPinType::Vec2, vn};

                const Float2 uv_c = get_cpu_vec2(nid, "uv", Float2{0.5f, 0.5f});
                const float t_c = get_cpu_float(nid, "time", 0.0f);
                CpuPinVal cv{};
                cv.type = MaterialPinType::Vec2;
                cv.v2 = Float2{uv_c.x * n.vec2_val2.x + n.vec2_val.x * t_c,
                               uv_c.y * n.vec2_val2.y + n.vec2_val.y * t_c};
                cpu_vals[key_for(nid, "uv")] = cv;
                break;
            }
            case MaterialNodeKind::UvRotator: {
                uses_uv_pan = true;
                const std::string uv_in = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string ang_in = get_glsl_float(nid, "angle", n.float_val);
                const bool has_speed = std::abs(n.float_val2) > 1e-6f;
                const std::string t_in = lookup_link(nid, "time")
                    ? get_glsl_float(nid, "time", 0.0f)
                    : std::string("u_time");
                if (has_speed && !lookup_link(nid, "time")) {
                    uses_time = true;
                }
                const std::string vn = pfx + "_uv";
                nb << "    float " << pfx << "_ang = (" << ang_in << ")";
                if (has_speed) {
                    nb << " + (" << fmt_glsl_f(n.float_val2) << ") * (" << t_in << ")";
                }
                nb << ";\n";
                nb << "    float " << pfx << "_c = cos(" << pfx << "_ang);\n";
                nb << "    float " << pfx << "_s = sin(" << pfx << "_ang);\n";
                nb << "    vec2 " << pfx << "_piv = vec2(" << fmt_glsl_f(n.vec2_val.x) << ", " << fmt_glsl_f(n.vec2_val.y) << ");\n";
                nb << "    vec2 " << pfx << "_d = (" << uv_in << ") - " << pfx << "_piv;\n";
                nb << "    vec2 " << vn << " = vec2(" << pfx << "_d.x * " << pfx << "_c - " << pfx << "_d.y * " << pfx
                   << "_s, " << pfx << "_d.x * " << pfx << "_s + " << pfx << "_d.y * " << pfx << "_c) + " << pfx << "_piv;\n";
                glsl_vals[key_for(nid, "uv")] = {MaterialPinType::Vec2, vn};

                const Float2 uv_c = get_cpu_vec2(nid, "uv", Float2{0.5f, 0.5f});
                const float ang_c = get_cpu_float(nid, "angle", n.float_val) +
                                    n.float_val2 * get_cpu_float(nid, "time", 0.0f);
                const float ca = std::cos(ang_c);
                const float sa = std::sin(ang_c);
                const float dx = uv_c.x - n.vec2_val.x;
                const float dy = uv_c.y - n.vec2_val.y;
                CpuPinVal cv{};
                cv.type = MaterialPinType::Vec2;
                cv.v2 = Float2{dx * ca - dy * sa + n.vec2_val.x, dx * sa + dy * ca + n.vec2_val.y};
                cpu_vals[key_for(nid, "uv")] = cv;
                break;
            }
            case MaterialNodeKind::ValueNoise: {
                const float def_sc = (std::abs(n.float_val) > 1e-6f) ? n.float_val : 4.0f;
                const std::string uv_in = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string sc_in = get_glsl_float(nid, "scale", def_sc);
                const std::string vn = pfx + "_vnoise";
                nb << "    float " << vn << " = mg_value_noise((" << uv_in << ") * (" << sc_in << "));\n";
                glsl_vals[key_for(nid, "value")] = {MaterialPinType::Float, vn};

                const Float2 uvc = get_cpu_vec2(nid, "uv", Float2{0.5f, 0.5f});
                const float scc = get_cpu_float(nid, "scale", def_sc);
                CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                cv.f = sanitize_f(cpu_value_noise(Float2{uvc.x * scc, uvc.y * scc}));
                cpu_vals[key_for(nid, "value")] = cv;
                break;
            }
            case MaterialNodeKind::FbmNoise: {
                const float def_sc = (std::abs(n.float_val) > 1e-6f) ? n.float_val : 4.0f;
                const float def_lac = (n.float_val2 > 0.0f) ? n.float_val2 : 2.0f;
                const float def_gain = (n.float_val3 > 0.0f) ? n.float_val3 : 0.5f;
                const uint32_t oct = std::clamp(n.noise_octaves, 1u, 8u);
                const std::string uv_in = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string sc_in = get_glsl_float(nid, "scale", def_sc);
                const std::string lac_in = get_glsl_float(nid, "lacunarity", def_lac);
                const std::string gain_in = get_glsl_float(nid, "gain", def_gain);
                const std::string vn = pfx + "_fbm";
                nb << "    float " << vn << " = mg_fbm_noise((" << uv_in << ") * (" << sc_in << "), "
                   << oct << ", max(" << lac_in << ", 1.0), clamp(" << gain_in << ", 0.05, 0.95));\n";
                glsl_vals[key_for(nid, "value")] = {MaterialPinType::Float, vn};

                const Float2 uvc = get_cpu_vec2(nid, "uv", Float2{0.5f, 0.5f});
                const float scc = get_cpu_float(nid, "scale", def_sc);
                const float lacc = std::max(get_cpu_float(nid, "lacunarity", def_lac), 1.0f);
                const float gainc = std::clamp(get_cpu_float(nid, "gain", def_gain), 0.05f, 0.95f);
                CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                cv.f = sanitize_f(cpu_fbm_noise(Float2{uvc.x * scc, uvc.y * scc}, oct, lacc, gainc));
                cpu_vals[key_for(nid, "value")] = cv;
                break;
            }
            case MaterialNodeKind::VoronoiNoise: {
                const float def_sc = (std::abs(n.float_val) > 1e-6f) ? n.float_val : 4.0f;
                const float def_jit = std::clamp(n.float_val2, 0.0f, 1.0f);
                const std::string uv_in = get_glsl_vec2(nid, "uv", "in_uv");
                const std::string sc_in = get_glsl_float(nid, "scale", def_sc);
                const std::string jit_in = get_glsl_float(nid, "jitter", def_jit);
                const std::string vn = pfx + "_voro";
                nb << "    vec3 " << vn << " = mg_voronoi_noise((" << uv_in << ") * (" << sc_in << "), " << jit_in << ");\n";
                glsl_vals[key_for(nid, "distance")] = {MaterialPinType::Float, vn + ".x"};
                glsl_vals[key_for(nid, "cell_id")]  = {MaterialPinType::Float, vn + ".y"};
                glsl_vals[key_for(nid, "edge")]     = {MaterialPinType::Float, vn + ".z"};

                const Float2 uvc = get_cpu_vec2(nid, "uv", Float2{0.5f, 0.5f});
                const float scc = get_cpu_float(nid, "scale", def_sc);
                const float jitc = get_cpu_float(nid, "jitter", def_jit);
                const Float3 vr = cpu_voronoi_noise(Float2{uvc.x * scc, uvc.y * scc}, jitc);
                CpuPinVal cd{}; cd.type = MaterialPinType::Float; cd.f = sanitize_f(vr.x);
                CpuPinVal ci{}; ci.type = MaterialPinType::Float; ci.f = sanitize_f(vr.y);
                CpuPinVal ce{}; ce.type = MaterialPinType::Float; ce.f = sanitize_f(vr.z);
                cpu_vals[key_for(nid, "distance")] = cd;
                cpu_vals[key_for(nid, "cell_id")] = ci;
                cpu_vals[key_for(nid, "edge")] = ce;
                break;
            }
            case MaterialNodeKind::VertexColor: {
                const std::string vn = pfx + "_vcol";
                nb << "    vec4 " << vn << " = in_instance_tint;\n";
                glsl_vals[key_for(nid, "rgba")] = {MaterialPinType::Vec4, vn};
                glsl_vals[key_for(nid, "rgb")]  = {MaterialPinType::Vec3, vn + ".rgb"};
                glsl_vals[key_for(nid, "a")]    = {MaterialPinType::Float, vn + ".a"};
                CpuPinVal cv4{}; cv4.type = MaterialPinType::Vec4; cv4.v4 = Float4{1.0f, 1.0f, 1.0f, 1.0f};
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{1.0f, 1.0f, 1.0f};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = 1.0f;
                cpu_vals[key_for(nid, "rgba")] = cv4;
                cpu_vals[key_for(nid, "rgb")] = cv3;
                cpu_vals[key_for(nid, "a")] = cv1;
                break;
            }
            case MaterialNodeKind::WorldPos: {
                const std::string vn = pfx + "_wpos";
                nb << "    vec3 " << vn << " = in_world_pos;\n";
                glsl_vals[key_for(nid, "xyz")] = {MaterialPinType::Vec3, vn};
                glsl_vals[key_for(nid, "x")]   = {MaterialPinType::Float, vn + ".x"};
                glsl_vals[key_for(nid, "y")]   = {MaterialPinType::Float, vn + ".y"};
                glsl_vals[key_for(nid, "z")]   = {MaterialPinType::Float, vn + ".z"};
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{0.0f, 0.0f, 0.0f};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = 0.0f;
                cpu_vals[key_for(nid, "xyz")] = cv3;
                cpu_vals[key_for(nid, "x")] = cv1;
                cpu_vals[key_for(nid, "y")] = cv1;
                cpu_vals[key_for(nid, "z")] = cv1;
                break;
            }
            case MaterialNodeKind::WorldNormal: {
                const std::string vn = pfx + "_wnrm";
                nb << "    vec3 " << vn << " = geom_N;\n";
                glsl_vals[key_for(nid, "xyz")] = {MaterialPinType::Vec3, vn};
                glsl_vals[key_for(nid, "x")]   = {MaterialPinType::Float, vn + ".x"};
                glsl_vals[key_for(nid, "y")]   = {MaterialPinType::Float, vn + ".y"};
                glsl_vals[key_for(nid, "z")]   = {MaterialPinType::Float, vn + ".z"};
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{0.0f, 1.0f, 0.0f};
                CpuPinVal cx{}; cx.type = MaterialPinType::Float; cx.f = 0.0f;
                CpuPinVal cy{}; cy.type = MaterialPinType::Float; cy.f = 1.0f;
                cpu_vals[key_for(nid, "xyz")] = cv3;
                cpu_vals[key_for(nid, "x")] = cx;
                cpu_vals[key_for(nid, "y")] = cy;
                cpu_vals[key_for(nid, "z")] = cx;
                break;
            }
            case MaterialNodeKind::ViewDir: {
                const std::string vn = pfx + "_vdir";
                const std::string vd = pfx + "_ndv";
                nb << "    vec3 " << vn << " = V;\n";
                nb << "    float " << vd << " = geom_NdotV;\n";
                glsl_vals[key_for(nid, "xyz")]   = {MaterialPinType::Vec3, vn};
                glsl_vals[key_for(nid, "ndotv")] = {MaterialPinType::Float, vd};
                CpuPinVal cv3{}; cv3.type = MaterialPinType::Vec3; cv3.v3 = Float3{0.0f, 0.0f, 1.0f};
                CpuPinVal cv1{}; cv1.type = MaterialPinType::Float; cv1.f = 0.5f;
                cpu_vals[key_for(nid, "xyz")] = cv3;
                cpu_vals[key_for(nid, "ndotv")] = cv1;
                break;
            }
            case MaterialNodeKind::DepthFade: {
                const float def_dist = (n.float_val > 1e-4f) ? n.float_val : 1.0f;
                const std::string fd_e = get_glsl_float(nid, "fade_distance", def_dist);
                const std::string do_e = get_glsl_float(nid, "depth_offset", n.float_val2);
                const std::string vn = pfx + "_dfade";
                const std::string vi = pfx + "_dfade_inv";
                nb << "    float " << pfx << "_vz = max(-(ubo.view * vec4(in_world_pos, 1.0)).z, 0.0);\n";
                nb << "    float " << vn << " = clamp((" << pfx << "_vz - (" << do_e << ")) / max(" << fd_e << ", 1e-4), 0.0, 1.0);\n";
                nb << "    float " << vi << " = 1.0 - " << vn << ";\n";
                glsl_vals[key_for(nid, "value")]     = {MaterialPinType::Float, vn};
                glsl_vals[key_for(nid, "inv_value")] = {MaterialPinType::Float, vi};
                const float fdc = std::max(get_cpu_float(nid, "fade_distance", def_dist), 1e-4f);
                const float doc = get_cpu_float(nid, "depth_offset", n.float_val2);
                const float fv = std::clamp((5.0f - doc) / fdc, 0.0f, 1.0f);
                CpuPinVal cv{}; cv.type = MaterialPinType::Float; cv.f = fv;
                CpuPinVal cvi{}; cvi.type = MaterialPinType::Float; cvi.f = 1.0f - fv;
                cpu_vals[key_for(nid, "value")] = cv;
                cpu_vals[key_for(nid, "inv_value")] = cvi;
                break;
            }
            case MaterialNodeKind::Smoothstep: {
                const MaterialPinType out_t = ag.inferred_output_type.at(nid);
                const std::string vn = pfx + "_sstep";
                auto cpu_sstep = [](float e0, float e1, float x) noexcept {
                    const float span = e1 - e0;
                    const float t = (std::abs(span) < 1e-5f)
                        ? ((x >= e0) ? 1.0f : 0.0f)
                        : std::clamp((x - e0) / span, 0.0f, 1.0f);
                    return t * t * (3.0f - 2.0f * t);
                };
                if (out_t == MaterialPinType::Vec3) {
                    const std::string e0 = get_glsl_vec3(nid, "edge0", Float3{n.float_val, n.float_val, n.float_val});
                    const std::string e1 = get_glsl_vec3(nid, "edge1", Float3{n.float_val2, n.float_val2, n.float_val2});
                    const std::string xe = get_glsl_vec3(nid, "x", Float3{n.float_val3, n.float_val3, n.float_val3});
                    nb << "    vec3 " << pfx << "_e0 = (" << e0 << ");\n";
                    nb << "    vec3 " << pfx << "_e1 = (" << e1 << ");\n";
                    nb << "    vec3 " << pfx << "_x = (" << xe << ");\n";
                    nb << "    vec3 " << pfx << "_span = " << pfx << "_e1 - " << pfx << "_e0;\n";
                    nb << "    bvec3 " << pfx << "_deg = lessThan(abs(" << pfx << "_span), vec3(1e-5));\n";
                    nb << "    vec3 " << pfx << "_safe = mix(" << pfx << "_span, vec3(1.0), " << pfx << "_deg);\n";
                    nb << "    vec3 " << pfx << "_t = mix(clamp((" << pfx << "_x - " << pfx << "_e0) / " << pfx
                       << "_safe, vec3(0.0), vec3(1.0)), step(" << pfx << "_e0, " << pfx << "_x), " << pfx << "_deg);\n";
                    nb << "    vec3 " << vn << " = " << pfx << "_t * " << pfx << "_t * (3.0 - 2.0 * " << pfx << "_t);\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                    const Float3 v0 = get_cpu_vec3(nid, "edge0", Float3{n.float_val, n.float_val, n.float_val});
                    const Float3 v1 = get_cpu_vec3(nid, "edge1", Float3{n.float_val2, n.float_val2, n.float_val2});
                    const Float3 vx = get_cpu_vec3(nid, "x", Float3{n.float_val3, n.float_val3, n.float_val3});
                    CpuPinVal cv{}; cv.type = MaterialPinType::Vec3;
                    cv.v3 = sanitize_f3(Float3{cpu_sstep(v0.x, v1.x, vx.x), cpu_sstep(v0.y, v1.y, vx.y), cpu_sstep(v0.z, v1.z, vx.z)});
                    cpu_vals[key_for(nid, "out")] = cv;
                } else {
                    const std::string e0 = get_glsl_float(nid, "edge0", n.float_val);
                    const std::string e1 = get_glsl_float(nid, "edge1", n.float_val2);
                    const std::string xe = get_glsl_float(nid, "x", n.float_val3);
                    nb << "    float " << pfx << "_e0 = (" << e0 << ");\n";
                    nb << "    float " << pfx << "_e1 = (" << e1 << ");\n";
                    nb << "    float " << pfx << "_x = (" << xe << ");\n";
                    nb << "    float " << pfx << "_span = " << pfx << "_e1 - " << pfx << "_e0;\n";
                    nb << "    float " << pfx << "_t = (abs(" << pfx << "_span) < 1e-5) ? step(" << pfx << "_e0, " << pfx
                       << "_x) : clamp((" << pfx << "_x - " << pfx << "_e0) / " << pfx << "_span, 0.0, 1.0);\n";
                    nb << "    float " << vn << " = " << pfx << "_t * " << pfx << "_t * (3.0 - 2.0 * " << pfx << "_t);\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                    const float v0 = get_cpu_float(nid, "edge0", n.float_val);
                    const float v1 = get_cpu_float(nid, "edge1", n.float_val2);
                    const float vx = get_cpu_float(nid, "x", n.float_val3);
                    CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                    cv.f = sanitize_f(cpu_sstep(v0, v1, vx));
                    cpu_vals[key_for(nid, "out")] = cv;
                }
                break;
            }
            case MaterialNodeKind::Remap: {
                const MaterialPinType out_t = ag.inferred_output_type.at(nid);
                const std::string vn = pfx + "_remap";
                auto cpu_remap = [&](float x, float i0, float i1, float o0, float o1) noexcept {
                    const float span = i1 - i0;
                    float t = (std::abs(span) < 1e-5f) ? 0.0f : ((x - i0) / span);
                    if (n.clamp_output) t = std::clamp(t, 0.0f, 1.0f);
                    return o0 + (o1 - o0) * t;
                };
                if (out_t == MaterialPinType::Vec3) {
                    const std::string xe = get_glsl_vec3(nid, "x", Float3{n.float_val3, n.float_val3, n.float_val3});
                    const std::string i0 = get_glsl_vec3(nid, "in_min", Float3{n.float_val, n.float_val, n.float_val});
                    const std::string i1 = get_glsl_vec3(nid, "in_max", Float3{n.float_val2, n.float_val2, n.float_val2});
                    const std::string o0 = get_glsl_vec3(nid, "out_min", Float3{n.vec2_val.x, n.vec2_val.x, n.vec2_val.x});
                    const std::string o1 = get_glsl_vec3(nid, "out_max", Float3{n.vec2_val.y, n.vec2_val.y, n.vec2_val.y});
                    nb << "    vec3 " << pfx << "_span = (" << i1 << ") - (" << i0 << ");\n";
                    nb << "    bvec3 " << pfx << "_deg = lessThan(abs(" << pfx << "_span), vec3(1e-5));\n";
                    nb << "    vec3 " << pfx << "_safe = mix(" << pfx << "_span, vec3(1.0), " << pfx << "_deg);\n";
                    nb << "    vec3 " << pfx << "_t = mix(((" << xe << ") - (" << i0 << ")) / " << pfx << "_safe, vec3(0.0), " << pfx << "_deg);\n";
                    if (n.clamp_output) {
                        nb << "    " << pfx << "_t = clamp(" << pfx << "_t, vec3(0.0), vec3(1.0));\n";
                    }
                    nb << "    vec3 " << vn << " = mix(" << o0 << ", " << o1 << ", " << pfx << "_t);\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                    const Float3 vx = get_cpu_vec3(nid, "x", Float3{n.float_val3, n.float_val3, n.float_val3});
                    const Float3 vi0 = get_cpu_vec3(nid, "in_min", Float3{n.float_val, n.float_val, n.float_val});
                    const Float3 vi1 = get_cpu_vec3(nid, "in_max", Float3{n.float_val2, n.float_val2, n.float_val2});
                    const Float3 vo0 = get_cpu_vec3(nid, "out_min", Float3{n.vec2_val.x, n.vec2_val.x, n.vec2_val.x});
                    const Float3 vo1 = get_cpu_vec3(nid, "out_max", Float3{n.vec2_val.y, n.vec2_val.y, n.vec2_val.y});
                    CpuPinVal cv{}; cv.type = MaterialPinType::Vec3;
                    cv.v3 = sanitize_f3(Float3{
                        cpu_remap(vx.x, vi0.x, vi1.x, vo0.x, vo1.x),
                        cpu_remap(vx.y, vi0.y, vi1.y, vo0.y, vo1.y),
                        cpu_remap(vx.z, vi0.z, vi1.z, vo0.z, vo1.z)});
                    cpu_vals[key_for(nid, "out")] = cv;
                } else {
                    const std::string xe = get_glsl_float(nid, "x", n.float_val3);
                    const std::string i0 = get_glsl_float(nid, "in_min", n.float_val);
                    const std::string i1 = get_glsl_float(nid, "in_max", n.float_val2);
                    const std::string o0 = get_glsl_float(nid, "out_min", n.vec2_val.x);
                    const std::string o1 = get_glsl_float(nid, "out_max", n.vec2_val.y);
                    nb << "    float " << pfx << "_span = (" << i1 << ") - (" << i0 << ");\n";
                    nb << "    float " << pfx << "_t = (abs(" << pfx << "_span) < 1e-5) ? 0.0 : (((" << xe << ") - (" << i0 << ")) / " << pfx << "_span);\n";
                    if (n.clamp_output) {
                        nb << "    " << pfx << "_t = clamp(" << pfx << "_t, 0.0, 1.0);\n";
                    }
                    nb << "    float " << vn << " = mix(" << o0 << ", " << o1 << ", " << pfx << "_t);\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                    const float vx = get_cpu_float(nid, "x", n.float_val3);
                    const float vi0 = get_cpu_float(nid, "in_min", n.float_val);
                    const float vi1 = get_cpu_float(nid, "in_max", n.float_val2);
                    const float vo0 = get_cpu_float(nid, "out_min", n.vec2_val.x);
                    const float vo1 = get_cpu_float(nid, "out_max", n.vec2_val.y);
                    CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                    cv.f = sanitize_f(cpu_remap(vx, vi0, vi1, vo0, vo1));
                    cpu_vals[key_for(nid, "out")] = cv;
                }
                break;
            }
            case MaterialNodeKind::OneMinus: {
                const MaterialPinType out_t = ag.inferred_output_type.at(nid);
                const std::string vn = pfx + "_oneminus";
                if (out_t == MaterialPinType::Vec3) {
                    const std::string xe = get_glsl_vec3(nid, "x", Float3{n.float_val, n.float_val, n.float_val});
                    nb << "    vec3 " << vn << " = vec3(1.0) - (" << xe << ");\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                    const Float3 vx = get_cpu_vec3(nid, "x", Float3{n.float_val, n.float_val, n.float_val});
                    CpuPinVal cv{}; cv.type = MaterialPinType::Vec3;
                    cv.v3 = sanitize_f3(Float3{1.0f - vx.x, 1.0f - vx.y, 1.0f - vx.z});
                    cpu_vals[key_for(nid, "out")] = cv;
                } else {
                    const std::string xe = get_glsl_float(nid, "x", n.float_val);
                    nb << "    float " << vn << " = 1.0 - (" << xe << ");\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                    const float vx = get_cpu_float(nid, "x", n.float_val);
                    CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                    cv.f = sanitize_f(1.0f - vx);
                    cpu_vals[key_for(nid, "out")] = cv;
                }
                break;
            }
            case MaterialNodeKind::Saturate: {
                const MaterialPinType out_t = ag.inferred_output_type.at(nid);
                const std::string vn = pfx + "_sat";
                if (out_t == MaterialPinType::Vec3) {
                    const std::string xe = get_glsl_vec3(nid, "x", Float3{n.float_val, n.float_val, n.float_val});
                    nb << "    vec3 " << vn << " = clamp(" << xe << ", vec3(0.0), vec3(1.0));\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                    const Float3 vx = get_cpu_vec3(nid, "x", Float3{n.float_val, n.float_val, n.float_val});
                    CpuPinVal cv{}; cv.type = MaterialPinType::Vec3;
                    cv.v3 = sanitize_f3(Float3{std::clamp(vx.x, 0.0f, 1.0f), std::clamp(vx.y, 0.0f, 1.0f), std::clamp(vx.z, 0.0f, 1.0f)});
                    cpu_vals[key_for(nid, "out")] = cv;
                } else {
                    const std::string xe = get_glsl_float(nid, "x", n.float_val);
                    nb << "    float " << vn << " = clamp(" << xe << ", 0.0, 1.0);\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                    const float vx = get_cpu_float(nid, "x", n.float_val);
                    CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                    cv.f = sanitize_f(std::clamp(vx, 0.0f, 1.0f));
                    cpu_vals[key_for(nid, "out")] = cv;
                }
                break;
            }
            case MaterialNodeKind::Math: {
                const std::string vn = pfx + "_out";
                if (n.math_op == MaterialMathOp::Dot) {
                    const std::string a_e = get_glsl_vec3(nid, "a", Float3{n.float_val, n.float_val, n.float_val});
                    const std::string b_e = get_glsl_vec3(nid, "b", Float3{n.float_val2, n.float_val2, n.float_val2});
                    nb << "    float " << vn << " = dot(" << a_e << ", " << b_e << ");\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                    const Float3 av = get_cpu_vec3(nid, "a", Float3{n.float_val, n.float_val, n.float_val});
                    const Float3 bv = get_cpu_vec3(nid, "b", Float3{n.float_val2, n.float_val2, n.float_val2});
                    CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                    cv.f = sanitize_f(av.x * bv.x + av.y * bv.y + av.z * bv.z);
                    cpu_vals[key_for(nid, "out")] = cv;
                } else if (n.math_op == MaterialMathOp::Normalize) {
                    const std::string a_e = get_glsl_vec3(nid, "a", Float3{0.0f, 0.0f, 1.0f});
                    nb << "    vec3 " << vn << " = normalize((" << a_e << ") + vec3(0.0, 0.0, 1e-6));\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                    const Float3 av = get_cpu_vec3(nid, "a", Float3{0.0f, 0.0f, 1.0f});
                    const Vec3 nv = normalize(Vec3(av.x, av.y, av.z + 1e-6f));
                    CpuPinVal cv{}; cv.type = MaterialPinType::Vec3; cv.v3 = sanitize_f3(nv.to_float3());
                    cpu_vals[key_for(nid, "out")] = cv;
                } else {
                    const MaterialPinType out_t = ag.inferred_output_type.at(nid);
                    if (out_t == MaterialPinType::Vec3) {
                        const std::string a_e = get_glsl_vec3(nid, "a", Float3{n.float_val, n.float_val, n.float_val});
                        const std::string b_e = get_glsl_vec3(nid, "b", Float3{n.float_val2, n.float_val2, n.float_val2});
                        const std::string c_e = get_glsl_vec3(nid, "c", Float3{n.float_val3, n.float_val3, n.float_val3});
                        const Float3 av = get_cpu_vec3(nid, "a", Float3{n.float_val, n.float_val, n.float_val});
                        const Float3 bv = get_cpu_vec3(nid, "b", Float3{n.float_val2, n.float_val2, n.float_val2});
                        const Float3 cv_max = get_cpu_vec3(nid, "c", Float3{n.float_val3, n.float_val3, n.float_val3});
                        Float3 rv{0.0f, 0.0f, 0.0f};
                        switch (n.math_op) {
                            case MaterialMathOp::Add:
                                nb << "    vec3 " << vn << " = (" << a_e << ") + (" << b_e << ");\n";
                                rv = {av.x + bv.x, av.y + bv.y, av.z + bv.z};
                                break;
                            case MaterialMathOp::Sub:
                                nb << "    vec3 " << vn << " = (" << a_e << ") - (" << b_e << ");\n";
                                rv = {av.x - bv.x, av.y - bv.y, av.z - bv.z};
                                break;
                            case MaterialMathOp::Mul:
                                nb << "    vec3 " << vn << " = (" << a_e << ") * (" << b_e << ");\n";
                                rv = {av.x * bv.x, av.y * bv.y, av.z * bv.z};
                                break;
                            case MaterialMathOp::Div: {
                                auto safe_div_f = [](float x, float y) noexcept {
                                    const float d = (std::abs(y) < 1e-5f) ? (y < 0.0f ? -1e-5f : 1e-5f) : y;
                                    return x / d;
                                };
                                nb << "    vec3 " << pfx << "_den = (" << b_e << ");\n";
                                nb << "    vec3 " << pfx << "_safe = mix(" << pfx << "_den, mix(vec3(1e-5), vec3(-1e-5), lessThan("
                                   << pfx << "_den, vec3(0.0))), lessThan(abs(" << pfx << "_den), vec3(1e-5)));\n";
                                nb << "    vec3 " << vn << " = (" << a_e << ") / " << pfx << "_safe;\n";
                                rv = {safe_div_f(av.x, bv.x), safe_div_f(av.y, bv.y), safe_div_f(av.z, bv.z)};
                                break;
                            }
                            case MaterialMathOp::Pow: {
                                auto safe_pow_f = [](float x, float y) noexcept {
                                    const float p = std::pow(std::max(x, 1e-5f), y);
                                    return std::isfinite(p) ? p : 0.0f;
                                };
                                nb << "    vec3 " << vn << " = pow(max(" << a_e << ", vec3(1e-5)), " << b_e << ");\n";
                                rv = {safe_pow_f(av.x, bv.x), safe_pow_f(av.y, bv.y), safe_pow_f(av.z, bv.z)};
                                break;
                            }
                            case MaterialMathOp::Sin:
                                nb << "    vec3 " << vn << " = sin(" << a_e << ");\n";
                                rv = {std::sin(av.x), std::sin(av.y), std::sin(av.z)};
                                break;
                            case MaterialMathOp::Clamp:
                            default:
                                nb << "    vec3 " << pfx << "_b = (" << b_e << ");\n";
                                nb << "    vec3 " << pfx << "_c = (" << c_e << ");\n";
                                nb << "    vec3 " << vn << " = clamp(" << a_e << ", min(" << pfx << "_b, " << pfx << "_c), max("
                                   << pfx << "_b, " << pfx << "_c));\n";
                                rv = {std::clamp(av.x, std::min(bv.x, cv_max.x), std::max(bv.x, cv_max.x)),
                                      std::clamp(av.y, std::min(bv.y, cv_max.y), std::max(bv.y, cv_max.y)),
                                      std::clamp(av.z, std::min(bv.z, cv_max.z), std::max(bv.z, cv_max.z))};
                                break;
                        }
                        glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                        CpuPinVal cv{}; cv.type = MaterialPinType::Vec3; cv.v3 = sanitize_f3(rv);
                        cpu_vals[key_for(nid, "out")] = cv;
                    } else {
                        const std::string a_e = get_glsl_float(nid, "a", n.float_val);
                        const std::string b_e = get_glsl_float(nid, "b", n.float_val2);
                        const std::string c_e = get_glsl_float(nid, "c", n.float_val3);
                        const float av = get_cpu_float(nid, "a", n.float_val);
                        const float bv = get_cpu_float(nid, "b", n.float_val2);
                        const float cv_max = get_cpu_float(nid, "c", n.float_val3);
                        float rv = 0.0f;
                        switch (n.math_op) {
                            case MaterialMathOp::Add:
                                nb << "    float " << vn << " = (" << a_e << ") + (" << b_e << ");\n";
                                rv = av + bv;
                                break;
                            case MaterialMathOp::Sub:
                                nb << "    float " << vn << " = (" << a_e << ") - (" << b_e << ");\n";
                                rv = av - bv;
                                break;
                            case MaterialMathOp::Mul:
                                nb << "    float " << vn << " = (" << a_e << ") * (" << b_e << ");\n";
                                rv = av * bv;
                                break;
                            case MaterialMathOp::Div: {
                                const float safe_b = (std::abs(bv) < 1e-5f) ? (bv < 0.0f ? -1e-5f : 1e-5f) : bv;
                                nb << "    float " << pfx << "_den = (" << b_e << ");\n";
                                nb << "    float " << vn << " = (" << a_e << ") / (abs(" << pfx << "_den) < 1e-5 ? ("
                                   << pfx << "_den < 0.0 ? -1e-5 : 1e-5) : " << pfx << "_den);\n";
                                rv = av / safe_b;
                                break;
                            }
                            case MaterialMathOp::Pow: {
                                nb << "    float " << vn << " = pow(max(" << a_e << ", 1e-5), " << b_e << ");\n";
                                const float p = std::pow(std::max(av, 1e-5f), bv);
                                rv = std::isfinite(p) ? p : 0.0f;
                                break;
                            }
                            case MaterialMathOp::Sin:
                                nb << "    float " << vn << " = sin(" << a_e << ");\n";
                                rv = std::sin(av);
                                break;
                            case MaterialMathOp::Clamp:
                            default:
                                nb << "    float " << pfx << "_b = (" << b_e << ");\n";
                                nb << "    float " << pfx << "_c = (" << c_e << ");\n";
                                nb << "    float " << vn << " = clamp(" << a_e << ", min(" << pfx << "_b, " << pfx << "_c), max("
                                   << pfx << "_b, " << pfx << "_c));\n";
                                rv = std::clamp(av, std::min(bv, cv_max), std::max(bv, cv_max));
                                break;
                        }
                        glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                        CpuPinVal cv{}; cv.type = MaterialPinType::Float; cv.f = sanitize_f(rv);
                        cpu_vals[key_for(nid, "out")] = cv;
                    }
                }
                break;
            }
            case MaterialNodeKind::Lerp: {
                const MaterialPinType out_t = ag.inferred_output_type.at(nid);
                const std::string vn = pfx + "_lerp";
                const std::string t_e = get_glsl_float(nid, "t", n.float_val3);
                const float tv = std::clamp(get_cpu_float(nid, "t", n.float_val3), 0.0f, 1.0f);
                if (out_t == MaterialPinType::Vec3) {
                    const std::string a_e = get_glsl_vec3(nid, "a", Float3{0.0f, 0.0f, 0.0f});
                    const std::string b_e = get_glsl_vec3(nid, "b", Float3{1.0f, 1.0f, 1.0f});
                    nb << "    vec3 " << vn << " = mix(" << a_e << ", " << b_e << ", clamp(" << t_e << ", 0.0, 1.0));\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn};
                    const Float3 av = get_cpu_vec3(nid, "a", Float3{0.0f, 0.0f, 0.0f});
                    const Float3 bv = get_cpu_vec3(nid, "b", Float3{1.0f, 1.0f, 1.0f});
                    CpuPinVal cv{}; cv.type = MaterialPinType::Vec3;
                    cv.v3 = Float3{av.x + (bv.x - av.x) * tv,
                                   av.y + (bv.y - av.y) * tv,
                                   av.z + (bv.z - av.z) * tv};
                    cpu_vals[key_for(nid, "out")] = cv;
                } else {
                    const std::string a_e = get_glsl_float(nid, "a", 0.0f);
                    const std::string b_e = get_glsl_float(nid, "b", 1.0f);
                    nb << "    float " << vn << " = mix(" << a_e << ", " << b_e << ", clamp(" << t_e << ", 0.0, 1.0));\n";
                    glsl_vals[key_for(nid, "out")] = {MaterialPinType::Float, vn};
                    const float av = get_cpu_float(nid, "a", 0.0f);
                    const float bv = get_cpu_float(nid, "b", 1.0f);
                    CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                    cv.f = av + (bv - av) * tv;
                    cpu_vals[key_for(nid, "out")] = cv;
                }
                break;
            }
            case MaterialNodeKind::Fresnel: {
                uses_fresnel = true;
                const float def_pow = (n.float_val > 0.0f) ? n.float_val : 3.0f;
                const std::string p_e = get_glsl_float(nid, "power", def_pow);
                const std::string b_e = get_glsl_float(nid, "bias", n.float_val2);
                const std::string vn = pfx + "_fresnel";
                nb << "    float " << vn << " = clamp((" << b_e << ") + (1.0 - (" << b_e
                   << ")) * pow(1.0 - geom_NdotV, max(" << p_e << ", 0.01)), 0.0, 1.0);\n";
                glsl_vals[key_for(nid, "value")] = {MaterialPinType::Float, vn};
                const float pv = std::max(get_cpu_float(nid, "power", def_pow), 0.01f);
                const float bv = get_cpu_float(nid, "bias", n.float_val2);
                CpuPinVal cv{}; cv.type = MaterialPinType::Float;
                cv.f = std::clamp(bv + (1.0f - bv) * std::pow(0.5f, pv), 0.0f, 1.0f);
                cpu_vals[key_for(nid, "value")] = cv;
                break;
            }
            case MaterialNodeKind::NormalMap: {
                const std::string c_e = get_glsl_vec3(nid, "color", Float3{0.5f, 0.5f, 1.0f});
                const std::string s_e = get_glsl_float(nid, "strength", n.float_val);
                const std::string vn = pfx + "_nrm";
                nb << "    vec3 " << vn << "_raw = (" << c_e << ") * 2.0 - 1.0;\n";
                nb << "    vec3 " << vn << " = normalize(vec3(" << vn << "_raw.xy * (" << s_e
                   << "), max(" << vn << "_raw.z, 0.05)));\n";
                glsl_vals[key_for(nid, "normal")] = {MaterialPinType::Vec3, vn};
                CpuPinVal cv{}; cv.type = MaterialPinType::Vec3; cv.v3 = Float3{0.0f, 0.0f, 1.0f};
                cpu_vals[key_for(nid, "normal")] = cv;
                break;
            }
            case MaterialNodeKind::MasterPBR: {
                const bool has_normal = (lookup_link(nid, "Normal") != nullptr);
                const std::string bc_e = get_glsl_vec3(nid, "BaseColor", n.master_base_color);
                const std::string mt_e = get_glsl_float(nid, "Metallic", n.master_metallic);
                const std::string rg_e = get_glsl_float(nid, "Roughness", n.master_roughness);
                const std::string nm_e = has_normal ? get_glsl_vec3(nid, "Normal", Float3{0.0f, 0.0f, 1.0f}) : std::string("vec3(0.0, 0.0, 1.0)");
                const std::string ao_e = get_glsl_float(nid, "AO", n.master_ao);
                const std::string em_e = get_glsl_vec3(nid, "Emissive", n.master_emissive);
                const std::string cc_e = get_glsl_float(nid, "Clearcoat", n.master_clearcoat);
                const std::string ccr_e = get_glsl_float(nid, "ClearcoatRoughness", n.master_clearcoat_roughness);
                const std::string sh_e = get_glsl_float(nid, "Sheen", n.master_sheen);
                const std::string shc_e = get_glsl_vec3(nid, "SheenColor", n.master_sheen_color);
                const std::string shr_e = get_glsl_float(nid, "SheenRoughness", n.master_sheen_roughness);
                const std::string ss_e = get_glsl_float(nid, "SubsurfaceWeight", n.master_subsurface);
                const std::string ssc_e = get_glsl_vec3(nid, "SubsurfaceColor", n.master_subsurface_color);
                const std::string an_e = get_glsl_float(nid, "Anisotropy", n.master_anisotropy);
                const std::string op_e = get_glsl_float(nid, "Opacity", n.master_opacity);

                if (lookup_link(nid, "Anisotropy") != nullptr || std::abs(n.master_anisotropy) > 1e-4f) {
                    uses_anisotropy = true;
                }

                nb << "    vec3 mg_base_color = " << bc_e << ";\n";
                nb << "    float mg_metallic = " << mt_e << ";\n";
                nb << "    float mg_roughness = " << rg_e << ";\n";
                nb << "    bool mg_has_normal = " << (has_normal ? "true" : "false") << ";\n";
                nb << "    vec3 mg_normal_ts = " << nm_e << ";\n";
                nb << "    float mg_ao = " << ao_e << ";\n";
                nb << "    vec3 mg_emissive = " << em_e << ";\n";
                nb << "    float mg_clearcoat = " << cc_e << ";\n";
                nb << "    float mg_clearcoat_roughness = " << ccr_e << ";\n";
                nb << "    float mg_sheen = " << sh_e << ";\n";
                nb << "    vec3 mg_sheen_color = " << shc_e << ";\n";
                nb << "    float mg_sheen_roughness = " << shr_e << ";\n";
                nb << "    float mg_subsurface = " << ss_e << ";\n";
                nb << "    vec3 mg_subsurface_color = " << ssc_e << ";\n";
                nb << "    float mg_anisotropy = " << an_e << ";\n";
                nb << "    float mg_opacity = clamp(" << op_e << ", 0.0, 1.0);\n";
                nb << "    uint mg_alpha_mode = " << static_cast<uint32_t>(graph.alpha_mode) << "u;\n";
                nb << "    float mg_alpha_cutoff = " << fmt_glsl_f(graph.alpha_cutoff) << ";\n";

                const Float3 bc_c = sanitize_f3(get_cpu_vec3(nid, "BaseColor", n.master_base_color));
                const float mt_c = std::clamp(sanitize_f(get_cpu_float(nid, "Metallic", n.master_metallic)), 0.0f, 1.0f);
                const float rg_c = std::clamp(sanitize_f(get_cpu_float(nid, "Roughness", n.master_roughness)), 0.045f, 1.0f);
                const Float3 em_c = sanitize_f3(get_cpu_vec3(nid, "Emissive", n.master_emissive));
                const float cc_c = std::clamp(sanitize_f(get_cpu_float(nid, "Clearcoat", n.master_clearcoat)), 0.0f, 1.0f);
                const float ccr_c = std::clamp(sanitize_f(get_cpu_float(nid, "ClearcoatRoughness", n.master_clearcoat_roughness)), 0.04f, 1.0f);
                const float sh_c = std::clamp(sanitize_f(get_cpu_float(nid, "Sheen", n.master_sheen)), 0.0f, 1.0f);
                const Float3 shc_c = sanitize_f3(get_cpu_vec3(nid, "SheenColor", n.master_sheen_color));
                const float ss_c = std::clamp(sanitize_f(get_cpu_float(nid, "SubsurfaceWeight", n.master_subsurface)), 0.0f, 1.0f);
                const Float3 ssc_c = sanitize_f3(get_cpu_vec3(nid, "SubsurfaceColor", n.master_subsurface_color));
                const float op_c = std::clamp(sanitize_f(get_cpu_float(nid, "Opacity", n.master_opacity)), 0.0f, 1.0f);

                baked.albedo = Float4{std::max(0.0f, bc_c.x), std::max(0.0f, bc_c.y), std::max(0.0f, bc_c.z), op_c};
                baked.metallic = mt_c;
                baked.roughness = rg_c;
                baked.emissive = std::max({0.0f, em_c.x, em_c.y, em_c.z});
                baked.clearcoat = cc_c;
                baked.clearcoat_roughness = ccr_c;
                baked.sheen = sh_c;
                baked.sheen_color = shc_c;
                baked.subsurface = ss_c;
                baked.subsurface_color = ssc_c;
                break;
            }
            case MaterialNodeKind::Custom: {
                const CustomMaterialNodeRegistry& reg =
                    opts.custom_nodes ? *opts.custom_nodes : global_custom_material_node_registry();
                auto fn = reg.find(n.custom_type);
                if (!fn) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Unregistered custom material node type '" + n.custom_type + "'"));
                }
                const std::string a_e = get_glsl_vec3(nid, "a", Float3{n.float_val, n.float_val, n.float_val});
                const std::string b_e = get_glsl_vec3(nid, "b", Float3{n.float_val2, n.float_val2, n.float_val2});
                const std::string t_e = get_glsl_float(nid, "t", n.float_val3);
                const Float3 av = get_cpu_vec3(nid, "a", Float3{n.float_val, n.float_val, n.float_val});
                const Float3 bv = get_cpu_vec3(nid, "b", Float3{n.float_val2, n.float_val2, n.float_val2});
                const float tv = get_cpu_float(nid, "t", n.float_val3);

                CustomMaterialNodeEvalInput ev_in{};
                ev_in.node_id = nid;
                ev_in.node_name = n.name;
                ev_in.custom_type = n.custom_type;
                ev_in.input_a_glsl = a_e;
                ev_in.input_b_glsl = b_e;
                ev_in.input_t_glsl = t_e;
                ev_in.param_a = n.float_val;
                ev_in.param_b = n.float_val2;
                ev_in.param_t = n.float_val3;
                ev_in.cpu_a = av;
                ev_in.cpu_b = bv;
                ev_in.cpu_t = tv;

                auto ev_res = (*fn)(ev_in);
                if (!ev_res) {
                    return std::unexpected(ev_res.error());
                }
                if (ev_res->glsl_expr.empty()) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Custom material node '" + n.custom_type + "' emitted empty GLSL expression"));
                }
                if (ev_res->glsl_statements.find("u_time") != std::string::npos ||
                    ev_res->glsl_expr.find("u_time") != std::string::npos) {
                    uses_time = true;
                }
                if (!ev_res->glsl_statements.empty()) {
                    nb << "    " << ev_res->glsl_statements;
                    if (ev_res->glsl_statements.back() != '\n') {
                        nb << "\n";
                    }
                }
                const std::string vn_out = pfx + "_custom_out";
                const std::string vn_val = pfx + "_custom_val";
                if (ev_res->output_type == MaterialPinType::Float) {
                    nb << "    float " << vn_val << " = (" << ev_res->glsl_expr << ");\n";
                    nb << "    vec3 " << vn_out << " = vec3(" << vn_val << ");\n";
                } else {
                    nb << "    vec3 " << vn_out << " = (" << ev_res->glsl_expr << ");\n";
                    nb << "    float " << vn_val << " = (" << vn_out << ").r;\n";
                }
                glsl_vals[key_for(nid, "out")] = {MaterialPinType::Vec3, vn_out};
                glsl_vals[key_for(nid, "value")] = {MaterialPinType::Float, vn_val};

                CpuPinVal cv3{};
                cv3.type = MaterialPinType::Vec3;
                cv3.v3 = sanitize_f3(ev_res->cpu_rgb);
                CpuPinVal cv1{};
                cv1.type = MaterialPinType::Float;
                cv1.f = sanitize_f(ev_res->cpu_scalar);
                cpu_vals[key_for(nid, "out")] = cv3;
                cpu_vals[key_for(nid, "value")] = cv1;
                break;
            }
        }

        glsl.append_block(nb.str(), n.id, n.name, section_name);
    }

    std::string resolved_solo_pin;
    if (opts.debug_preview_node_id != 0u) {
        const MaterialNode& sn = *ag.node_by_id.at(opts.debug_preview_node_id);
        std::ostringstream sb;
        if (opts.emit_node_comments) {
            sb << "\n    // @solo_preview:" << sn.id << ":" << sanitize_glsl_comment(sn.name) << "\n";
        }
        if (sn.kind == MaterialNodeKind::MasterPBR) {
            resolved_solo_pin = opts.debug_preview_pin.empty() ? std::string("BaseColor") : opts.debug_preview_pin;
            sb << "    vec3 solo_rgb = clamp(mg_base_color + mg_emissive, vec3(0.0), vec3(4.0));\n";
        } else {
            const auto sp = describe_material_node_pins(sn.kind, sn.math_op);
            std::string chosen_pin = opts.debug_preview_pin;
            if (chosen_pin.empty()) {
                // Prefer rgb -> xyz -> normal -> out -> value -> distance -> uv -> rgba -> first output
                const char* prefs[] = {"rgb", "xyz", "normal", "out", "value", "distance", "uv", "rgba"};
                for (const char* pref : prefs) {
                    MaterialPinDesc d{};
                    if (find_pin(sp, pref, true, d, sn.kind)) {
                        chosen_pin = pref;
                        break;
                    }
                }
                if (chosen_pin.empty()) {
                    for (const MaterialPinDesc& p : sp) {
                        if (p.is_output) {
                            chosen_pin = std::string(p.name);
                            break;
                        }
                    }
                }
            }
            const std::string gkey = key_for(sn.id, chosen_pin);
            auto git = glsl_vals.find(gkey);
            if (git == glsl_vals.end()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Unknown solo preview output pin '{}.{}'", sn.name, chosen_pin)));
            }
            resolved_solo_pin = chosen_pin;
            const GlslPinExpr& pe = git->second;
            const bool is_normal_like =
                (sn.kind == MaterialNodeKind::NormalMap ||
                 sn.kind == MaterialNodeKind::WorldNormal ||
                 sn.kind == MaterialNodeKind::ViewDir ||
                 (sn.kind == MaterialNodeKind::ParallaxBump && chosen_pin == "normal"));

            if (pe.type == MaterialPinType::Float) {
                if (opts.debug_preview_false_color) {
                    sb << "    vec3 solo_rgb = mg_false_color(" << pe.expr << ");\n";
                } else {
                    sb << "    vec3 solo_rgb = vec3(clamp(" << pe.expr << ", 0.0, 1.0));\n";
                }
            } else if (pe.type == MaterialPinType::Vec2) {
                sb << "    vec3 solo_rgb = vec3(fract(" << pe.expr << "), 0.0);\n";
            } else if (pe.type == MaterialPinType::Vec3) {
                if (is_normal_like) {
                    sb << "    vec3 solo_rgb = normalize(" << pe.expr << ") * 0.5 + 0.5;\n";
                } else {
                    sb << "    vec3 solo_rgb = max(" << pe.expr << ", vec3(0.0));\n";
                }
            } else {
                sb << "    vec3 solo_rgb = max((" << pe.expr << ").rgb, vec3(0.0));\n";
            }
        }
        if (emit_mrt) {
            sb << "    out_hdr_color = vec4(solo_rgb, 1.0);\n";
            sb << "    vec2 curr_ndc = in_curr_clip.xy / max(in_curr_clip.w, 1e-5);\n";
            sb << "    vec2 prev_ndc = in_prev_clip.xy / max(in_prev_clip.w, 1e-5);\n";
            sb << "    out_velocity = (curr_ndc - prev_ndc) * 0.5;\n";
            sb << "    out_normal_roughness = vec4(geom_N * 0.5 + 0.5, 0.5);\n";
            sb << "    out_reactive = 0.0;\n";
            sb << "}\n";
        } else {
            sb << "    out_hdr_color = vec4(solo_rgb, 1.0);\n";
            sb << "    out_reactive = 0.0;\n";
            sb << "    out_transparency = 0.0;\n";
            sb << "}\n";
        }
        glsl.append_block(sb.str(), sn.id, sn.name, "solo_preview");
    } else {
        glsl.append_block(kGlslLightingFooter, 0u, "", "lighting");
        const float anim_react = (uses_time || uses_uv_pan) ? 0.82f : 0.0f;
        const float alpha_mask_react = (graph.alpha_mode == 1u) ? 0.72f : 0.0f;
        const float base_react = std::max(anim_react, alpha_mask_react);
        if (emit_mrt) {
            glsl.append_block(
                std::format(
                    "\n    out_hdr_color = vec4(color, 1.0);\n"
                    "    vec2 curr_ndc = in_curr_clip.xy / max(in_curr_clip.w, 1e-5);\n"
                    "    vec2 prev_ndc = in_prev_clip.xy / max(in_prev_clip.w, 1e-5);\n"
                    "    out_velocity = (curr_ndc - prev_ndc) * 0.5;\n"
                    "    out_normal_roughness = vec4(N * 0.5 + 0.5, roughness);\n"
                    "    float mg_em_l = dot(max(mg_emissive, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));\n"
                    "    out_reactive = clamp(max({:.3f}, clamp(mg_em_l * 0.5, 0.0, 0.94)), 0.0, 1.0);\n"
                    "}}\n",
                    static_cast<double>(base_react)),
                0u, "", "lighting");
        } else {
            glsl.append_block(
                std::format(
                    "\n    out_hdr_color = vec4(color, mg_opacity);\n"
                    "    float mg_em_l = dot(max(mg_emissive, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));\n"
                    "    out_reactive = clamp(max({:.3f}, max(mg_opacity * 0.88, clamp(mg_em_l * 0.55, 0.0, 0.95))), 0.0, 1.0);\n"
                    "    out_transparency = clamp(max(mg_opacity, mg_em_l * 0.35), 0.0, 1.0);\n"
                    "}}\n",
                    static_cast<double>(base_react)),
                0u, "", "lighting");
        }
    }

    if (!opts.bindless_textures) {
        glsl.source = make_non_bindless_material_glsl(glsl.source);
    }

    uint64_t final_hash = compute_material_graph_hash(graph);
    if (opts.debug_preview_node_id != 0u) {
        final_hash = hash_u64(final_hash, 0x534F4C4F50524556ULL); // "SOLOPREV"
        final_hash = hash_u64(final_hash, opts.debug_preview_node_id);
        final_hash = hash_str(final_hash, resolved_solo_pin);
        final_hash = hash_u64(final_hash, opts.debug_preview_false_color ? 1u : 0u);
        if (final_hash == 0u) final_hash = 1u;
    }

    CompiledMaterialGraph compiled{};
    compiled.graph_hash = final_hash;
    compiled.glsl_fragment_source = std::move(glsl.source);
    compiled.baked_material = std::move(baked);
    compiled.referenced_textures = extract_material_dependencies(graph);
    compiled.texture_slot_uris = std::move(slot_uris);
    compiled.texture_slot_srgb = slot_srgb;
    compiled.line_map = std::move(glsl.line_map);
    compiled.parameter_slots = std::move(param_slots);
    compiled.solo_preview_node_id = opts.debug_preview_node_id;
    compiled.solo_preview_pin = std::move(resolved_solo_pin);
    compiled.uses_time = uses_time;
    compiled.uses_fresnel = uses_fresnel;
    compiled.uses_uv_pan = uses_uv_pan;
    compiled.uses_parameters = !compiled.parameter_slots.empty();
    compiled.uses_triplanar = uses_triplanar;
    compiled.uses_parallax = uses_parallax;
    compiled.uses_procedural_noise = need_noise_helpers;
    compiled.uses_anisotropy = uses_anisotropy;
    compiled.alpha_blend = alpha_blend;
    compiled.node_count = static_cast<uint32_t>(graph.nodes.size());
    compiled.link_count = static_cast<uint32_t>(graph.links.size());
    return compiled;
}

namespace {

std::atomic<uint64_t> g_material_glslc_invocations{0u};

constexpr uint64_t kMaterialSpvCompileOptionsHash =
    fnv1a_64("--target-env=vulkan1.3;-O;-fshader-stage=frag");

} // namespace

std::filesystem::path find_glslc_executable() {
    if (const char* env_p = std::getenv("STRATUM_GLSLC"); env_p != nullptr && env_p[0] != '\0') {
        std::filesystem::path cand = core::os_find_executable(env_p);
        if (!cand.empty()) {
            return cand;
        }
    }
    return core::os_find_executable("glslc");
}

bool has_cached_material_spv(std::string_view glsl_fragment_source, rhi::ShaderCache* cache) {
    if (glsl_fragment_source.empty()) {
        return false;
    }
    rhi::ShaderCache& active_cache = cache ? *cache : rhi::global_shader_cache();
    const rhi::ShaderCacheKey key = rhi::make_material_spv_cache_key(
        glsl_fragment_source, 0u, kMaterialSpvCompileOptionsHash);
    return active_cache.has_cached_entry(key);
}

uint64_t material_glslc_invocation_count() noexcept {
    return g_material_glslc_invocations.load(std::memory_order_acquire);
}

Result<std::vector<uint32_t>> compile_material_glsl_to_spv_with_diagnostics(
    std::string_view glsl_fragment_source,
    const std::vector<MaterialLineMapEntry>& line_map,
    std::vector<MaterialCompileDiagnostic>& out_diagnostics,
    std::string* out_raw_compiler_output,
    std::string_view debug_name,
    rhi::ShaderCache* cache,
    bool* out_cache_hit) {
    out_diagnostics.clear();
    if (out_raw_compiler_output) {
        out_raw_compiler_output->clear();
    }
    if (out_cache_hit) {
        *out_cache_hit = false;
    }
    if (glsl_fragment_source.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty GLSL fragment source"));
    }

    rhi::ShaderCache& active_cache = cache ? *cache : rhi::global_shader_cache();
    const rhi::ShaderCacheKey cache_key = rhi::make_material_spv_cache_key(
        glsl_fragment_source, 0u, kMaterialSpvCompileOptionsHash);
    if (auto cached_spv = active_cache.lookup_material_spv(cache_key); cached_spv.has_value()) {
        if (out_cache_hit) {
            *out_cache_hit = true;
        }
        return std::move(*cached_spv);
    }

    const std::filesystem::path glslc = find_glslc_executable();
    if (glslc.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "glslc compiler not found on PATH"));
    }

    static std::atomic<uint64_t> compile_seq{0u};
    const uint64_t seq = compile_seq.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t h = fnv1a_64(glsl_fragment_source);
    const std::filesystem::path tmp_dir = core::os_temp_dir();
    const std::string base = std::format("stratum_mat_{}_{}_{:016x}", core::os_pid(), seq, h);
    const std::filesystem::path frag_path = tmp_dir / (base + ".frag");
    const std::filesystem::path spv_path = tmp_dir / (base + ".spv");

    struct Cleanup {
        std::filesystem::path a;
        std::filesystem::path b;
        ~Cleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove(a, ec);
            std::filesystem::remove(b, ec);
        }
    } cleanup{frag_path, spv_path};

    {
        std::ofstream ofs(frag_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to write temp GLSL file"));
        }
        ofs.write(glsl_fragment_source.data(), static_cast<std::streamsize>(glsl_fragment_source.size()));
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing temp GLSL source"));
        }
    }

    std::string compiler_out;
    const std::vector<std::string> args = {
        "--target-env=vulkan1.3",
        "-O",
        "-fshader-stage=frag",
        frag_path.string(),
        "-o",
        spv_path.string(),
    };
    g_material_glslc_invocations.fetch_add(1u, std::memory_order_acq_rel);
    auto rc = core::os_run_process(glslc, args, &compiler_out);
    if (!rc) {
        return std::unexpected(rc.error());
    }
    if (out_raw_compiler_output) {
        *out_raw_compiler_output = compiler_out;
    }
    if (!compiler_out.empty()) {
        out_diagnostics = parse_glslc_diagnostics(compiler_out, line_map);
    }
    if (*rc != 0) {
        if (out_diagnostics.empty()) {
            out_diagnostics.push_back(MaterialCompileDiagnostic{
                0u, "", 0u, MaterialDiagnosticSeverity::Error,
                compiler_out.empty() ? "glslc exited with non-zero status" : compiler_out
            });
        }
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("glslc failed for '{}' (exit {}): {}", debug_name, *rc, compiler_out)));
    }

    auto spv_res = load_spirv_words(spv_path);
    if (spv_res) {
        active_cache.store_material_spv(cache_key, *spv_res);
    }
    return spv_res;
}

Result<std::vector<uint32_t>> compile_material_glsl_to_spv(
    std::string_view glsl_fragment_source,
    std::string_view debug_name,
    rhi::ShaderCache* cache,
    bool* out_cache_hit) {
    std::vector<MaterialCompileDiagnostic> ignored_diags;
    return compile_material_glsl_to_spv_with_diagnostics(
        glsl_fragment_source, {}, ignored_diags, nullptr, debug_name, cache, out_cache_hit);
}

Status save_spirv_words(const std::filesystem::path& path,
                        const std::vector<uint32_t>& spv_words) {
    if (spv_words.empty() || spv_words[0] != kSpirvMagicNumber) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid SPIR-V word buffer"));
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed creating .spv directory: " + ec.message()));
        }
    }
    static std::atomic<uint64_t> spv_seq{0u};
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), spv_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open temp .spv file"));
        }
        ofs.write(reinterpret_cast<const char*>(spv_words.data()),
                  static_cast<std::streamsize>(spv_words.size() * sizeof(uint32_t)));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing temp .spv file"));
        }
    }
    auto rst = core::os_atomic_replace_file(tmp_path, path);
    if (!rst) {
        std::filesystem::remove(tmp_path, ec);
    }
    return rst;
}

Result<std::vector<uint32_t>> load_spirv_words(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed to open .spv file: " + path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 20 || (sz % 4) != 0 || sz > 16 * 1024 * 1024) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid SPIR-V file size: " + path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / sizeof(uint32_t));
    if (!ifs.read(reinterpret_cast<char*>(words.data()), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed reading .spv file: " + path.string()));
    }
    if (words[0] != kSpirvMagicNumber) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid SPIR-V magic number: " + path.string()));
    }
    return words;
}

bool CustomMaterialNodeRegistry::register_node(std::string_view type_name,
                                               CustomMaterialNodeFn fn) {
    if (type_name.empty() || !fn) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.insert_or_assign(std::string(type_name), std::move(fn));
    return true;
}

bool CustomMaterialNodeRegistry::unregister_node(std::string_view type_name) {
    if (type_name.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_.erase(std::string(type_name)) > 0u;
}

bool CustomMaterialNodeRegistry::has_node(std::string_view type_name) const {
    if (type_name.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_.find(type_name) != nodes_.end();
}

std::optional<CustomMaterialNodeFn> CustomMaterialNodeRegistry::find(
    std::string_view type_name) const {
    if (type_name.empty()) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = nodes_.find(type_name);
    if (it == nodes_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<std::string> CustomMaterialNodeRegistry::registered_types() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(nodes_.size());
    for (const auto& [k, v] : nodes_) {
        (void)v;
        out.push_back(k);
    }
    return out;
}

void CustomMaterialNodeRegistry::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.clear();
}

size_t CustomMaterialNodeRegistry::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_.size();
}

CustomMaterialNodeRegistry& global_custom_material_node_registry() {
    static CustomMaterialNodeRegistry instance;
    return instance;
}

} // namespace stratum::scene
