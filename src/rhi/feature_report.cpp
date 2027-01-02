#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <utility>
#include <variant>

namespace stratum::rhi {

namespace {

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

unsigned char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

bool eq_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(a[i])) != ascii_lower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool contains_icase(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (needle.size() > haystack.size()) return false;
    for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (ascii_lower(static_cast<unsigned char>(haystack[i + j])) !=
                ascii_lower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool is_signed_integer_literal(std::string_view sv) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    size_t i = 0u;
    if (sv[0] == '-' || sv[0] == '+') {
        i = 1u;
        if (i >= sv.size()) return false;
    }
    for (; i < sv.size(); ++i) {
        if (sv[i] < '0' || sv[i] > '9') return false;
    }
    return true;
}

bool parse_i32_exact(std::string_view sv, int32_t& out) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    int32_t v = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

bool parse_vendor_id(std::string_view sv, uint32_t& out) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    if (eq_icase(sv, "nvidia") || eq_icase(sv, "nv")) { out = 0x10DEu; return true; }
    if (eq_icase(sv, "amd") || eq_icase(sv, "ati") || eq_icase(sv, "radv")) { out = 0x1002u; return true; }
    if (eq_icase(sv, "intel")) { out = 0x8086u; return true; }
    if (eq_icase(sv, "arm")) { out = 0x13B5u; return true; }
    if (eq_icase(sv, "qualcomm") || eq_icase(sv, "qcom")) { out = 0x5143u; return true; }
    if (eq_icase(sv, "apple")) { out = 0x106Bu; return true; }
    if (eq_icase(sv, "mesa") || eq_icase(sv, "lavapipe") || eq_icase(sv, "llvmpipe")) { out = 0x10005u; return true; }

    if (sv.size() >= 2u && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) {
        sv.remove_prefix(2);
    }
    if (sv.empty()) return false;
    uint32_t val = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val, 16);
    if (ec != std::errc{} || ptr != sv.data() + sv.size() || val == 0u) return false;
    out = val;
    return true;
}

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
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

void append_indent(std::string& out, int indent, int depth) {
    if (indent > 0 && depth > 0) {
        out.append(static_cast<size_t>(indent * depth), ' ');
    }
}

void append_nl_indent(std::string& out, int indent, int depth) {
    if (indent > 0) {
        out.push_back('\n');
        append_indent(out, indent, depth);
    }
}

std::string format_f32_json(float v) {
    if (!std::isfinite(v)) return "0.0";
    if (v == 0.0f) return "0.0";
    char buf[64];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s = (ec == std::errc{})
        ? std::string(buf, static_cast<size_t>(ptr - buf))
        : std::format("{:.9g}", static_cast<double>(v));
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

void serialize_feature_entry(std::string& out, const FeatureStatusEntry& e, int indent, int depth) {
    const std::string_view sep = (indent > 0) ? ": " : ":";
    out.push_back('{');
    auto field_prefix = [&](bool first) {
        if (!first) out.push_back(',');
        append_nl_indent(out, indent, depth + 1);
    };

    field_prefix(true);
    out += "\"name\""; out += sep; append_json_escaped(out, e.name);
    field_prefix(false);
    out += "\"state\""; out += sep; append_json_escaped(out, to_string(e.state()));
    field_prefix(false);
    out += "\"hardware_supported\""; out += sep; out += (e.hardware_supported ? "true" : "false");
    field_prefix(false);
    out += "\"requested\""; out += sep; out += (e.requested ? "true" : "false");
    field_prefix(false);
    out += "\"active\""; out += sep; out += (e.active ? "true" : "false");
    field_prefix(false);
    out += "\"fallback_active\""; out += sep; out += (e.fallback_active ? "true" : "false");
    field_prefix(false);
    out += "\"active_path\""; out += sep; append_json_escaped(out, e.active_path);
    field_prefix(false);
    out += "\"reason\""; out += sep; append_json_escaped(out, e.reason);

    append_nl_indent(out, indent, depth);
    out.push_back('}');
}

void serialize_upscaler_entry(std::string& out, const UpscalerBackendReport& u, int indent, int depth) {
    const std::string_view sep = (indent > 0) ? ": " : ":";
    out.push_back('{');
    bool first = true;
    auto key = [&](std::string_view k) {
        if (!first) out.push_back(',');
        first = false;
        append_nl_indent(out, indent, depth + 1);
        append_json_escaped(out, k);
        out += sep;
    };
    auto kv_str = [&](std::string_view k, std::string_view v) { key(k); append_json_escaped(out, v); };
    auto kv_bool = [&](std::string_view k, bool v) { key(k); out += (v ? "true" : "false"); };
    auto kv_u32 = [&](std::string_view k, uint32_t v) { key(k); out += std::to_string(v); };

    kv_str("name", u.name);
    kv_bool("runtime_library_found", u.runtime_library_found);
    kv_bool("sdk_payload_present", u.sdk_payload_present);
    kv_bool("hardware_supported", u.hardware_supported);
    kv_bool("requested", u.requested);
    kv_bool("active", u.active);
    kv_bool("fallback_active", u.fallback_active);
    kv_str("active_path", u.active_path);
    kv_str("render_resolution", std::format("{}x{}", u.render_width, u.render_height));
    kv_str("display_resolution", std::format("{}x{}", u.display_width, u.display_height));
    kv_u32("render_width", u.render_width);
    kv_u32("render_height", u.render_height);
    kv_u32("display_width", u.display_width);
    kv_u32("display_height", u.display_height);
    key("mip_lod_bias");
    out += format_f32_json(u.mip_lod_bias);
    kv_u32("jitter_phase_count", u.jitter_phase_count);
    kv_str("reason", u.reason);

    append_nl_indent(out, indent, depth);
    out.push_back('}');
}

void serialize_upscaler_telemetry(std::string& out, const UpscalerTelemetryReport& t, int indent, int depth) {
    const std::string_view sep = (indent > 0) ? ": " : ":";
    out.push_back('{');
    bool first = true;
    auto key = [&](std::string_view k) {
        if (!first) out.push_back(',');
        first = false;
        append_nl_indent(out, indent, depth + 1);
        append_json_escaped(out, k);
        out += sep;
    };
    auto kv_str = [&](std::string_view k, std::string_view v) { key(k); append_json_escaped(out, v); };
    auto kv_bool = [&](std::string_view k, bool v) { key(k); out += (v ? "true" : "false"); };
    auto kv_u64 = [&](std::string_view k, uint64_t v) { key(k); out += std::to_string(v); };

    kv_u64("dispatch_failures", t.dispatch_failures);
    kv_u64("consecutive_failures", t.consecutive_failures);
    kv_u64("recovery_fallbacks", t.recovery_fallbacks);
    kv_u64("history_resets", t.history_resets);
    kv_u64("circuit_breaker_threshold", t.circuit_breaker_threshold);
    kv_bool("fallback_active", t.fallback_active);
    kv_bool("circuit_breaker_tripped", t.circuit_breaker_tripped);
    kv_str("last_error_code", t.last_error_code);
    kv_str("last_error_message", t.last_error_message);
    kv_str("fallback_reason", t.fallback_reason);

    append_nl_indent(out, indent, depth);
    out.push_back('}');
}

void serialize_upscaler_evidence(std::string& out, const UpscalerEvidence& e, int indent, int depth) {
    const std::string_view sep = (indent > 0) ? ": " : ":";
    out.push_back('{');
    for (const auto& [name, result] : kUpscalerEvidenceParts) {
        const CheckResult& r = e.*result;
        if (out.back() != '{') out.push_back(',');
        append_nl_indent(out, indent, depth + 1);
        append_json_escaped(out, name);
        out += sep;
        out.push_back('{');
        append_nl_indent(out, indent, depth + 2);
        append_json_escaped(out, "state");
        out += sep;
        append_json_escaped(out, to_string(r.state));
        out.push_back(',');
        append_nl_indent(out, indent, depth + 2);
        append_json_escaped(out, "detail");
        out += sep;
        append_json_escaped(out, r.detail);
        append_nl_indent(out, indent, depth + 1);
        out.push_back('}');
    }
    append_nl_indent(out, indent, depth);
    out.push_back('}');
}

void serialize_device_summary(std::string& out, const VulkanDeviceSummary& d, int indent, int depth) {
    const std::string_view sep = (indent > 0) ? ": " : ":";
    out.push_back('{');
    bool first = true;
    auto key = [&](std::string_view k) {
        if (!first) out.push_back(',');
        first = false;
        append_nl_indent(out, indent, depth + 1);
        append_json_escaped(out, k);
        out += sep;
    };
    auto kv_str = [&](std::string_view k, std::string_view v) { key(k); append_json_escaped(out, v); };
    auto kv_u64 = [&](std::string_view k, uint64_t v) { key(k); out += std::to_string(v); };
    auto kv_bool = [&](std::string_view k, bool v) { key(k); out += (v ? "true" : "false"); };

    kv_u64("index", d.index);
    kv_str("device_name", d.device_name);
    kv_u64("vendor_id", d.vendor_id);
    kv_str("vendor_name", d.vendor_name.empty() ? vulkan_vendor_name(d.vendor_id) : std::string_view(d.vendor_name));
    kv_u64("device_id", d.device_id);
    kv_u64("device_type", d.device_type);
    kv_str("device_type_name", d.device_type_name.empty() ? vulkan_device_type_name(d.device_type) : std::string_view(d.device_type_name));
    kv_u64("driver_id", d.driver_id);
    kv_str("driver_name", d.driver_name);
    kv_str("driver_info", d.driver_info);
    kv_u64("raw_driver_version", d.raw_driver_version);
    kv_u64("raw_api_version", d.raw_api_version);
    kv_str("api_version", d.api_version);
    kv_str("conformance_version", d.conformance_version);
    kv_u64("dedicated_vram_bytes", d.dedicated_vram_bytes);
    kv_bool("hardware_accelerated", d.hardware_accelerated);
    kv_bool("meets_minimum_requirements", d.meets_minimum_requirements);
    kv_str("ineligible_reason", d.ineligible_reason);

    kv_bool("has_memory_budget", d.has_memory_budget);
    kv_bool("has_swapchain", d.has_swapchain);
    kv_bool("has_swapchain_colorspace", d.has_swapchain_colorspace);
    kv_bool("has_hdr10_st2084", d.has_hdr10_st2084);
    kv_bool("has_scrgb_linear", d.has_scrgb_linear);
    kv_bool("has_bindless_textures", d.has_bindless_textures);
    kv_bool("has_fill_mode_non_solid", d.has_fill_mode_non_solid);
    kv_bool("has_texture_compression_bc", d.has_texture_compression_bc);
    kv_bool("has_mesh_shader", d.has_mesh_shader);
    kv_bool("has_fragment_stores_and_atomics", d.has_fragment_stores_and_atomics);
    kv_bool("has_sparse_binding", d.has_sparse_binding);
    kv_bool("has_sparse_residency_image2d", d.has_sparse_residency_image2d);
    kv_bool("has_acceleration_structure", d.has_acceleration_structure);
    kv_bool("has_ray_query", d.has_ray_query);
    kv_bool("has_ray_tracing_pipeline", d.has_ray_tracing_pipeline);
    kv_bool("has_timeline_semaphore", d.has_timeline_semaphore);
    kv_bool("has_timestamps", d.has_timestamps);
    kv_u64("timestamp_valid_bits", d.timestamp_valid_bits);
    key("timestamp_period_ns");
    out += format_f32_json(d.timestamp_period_ns);
    kv_bool("has_multi_draw_indirect", d.has_multi_draw_indirect);
    kv_bool("has_draw_indirect_first_instance", d.has_draw_indirect_first_instance);
    kv_bool("has_dynamic_rendering", d.has_dynamic_rendering);
    kv_bool("has_synchronization2", d.has_synchronization2);
    kv_u64("max_image_dimension_2d", d.max_image_dimension_2d);

    append_nl_indent(out, indent, depth);
    out.push_back('}');
}

// Minimal self-contained strict JSON DOM parser (zero dependency on stratum_scene).
struct MiniJson {
    enum class Kind : uint8_t { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    uint64_t u = 0;
    bool is_unsigned = false;
    double d = 0.0;
    float f = 0.0f;
    std::string s;
    std::vector<MiniJson> arr;
    std::map<std::string, MiniJson> obj;

    const MiniJson* find(std::string_view k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(std::string(k));
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) noexcept : src_(src) {}

    Result<MiniJson> parse_root() {
        skip_ws();
        auto val = parse_value(0);
        if (!val) return std::unexpected(val.error());
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing tokens in feature report JSON"));
        }
        return val;
    }

private:
    static constexpr int kMaxDepth = 64;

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

    Result<MiniJson> parse_value(int depth) {
        if (depth > kMaxDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "JSON nesting depth exceeded"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of JSON input"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            auto sr = parse_string();
            if (!sr) return std::unexpected(sr.error());
            MiniJson v{};
            v.kind = MiniJson::Kind::String;
            v.s = std::move(*sr);
            return v;
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            MiniJson v{};
            v.kind = MiniJson::Kind::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            MiniJson v{};
            v.kind = MiniJson::Kind::Bool;
            v.b = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            MiniJson v{};
            v.kind = MiniJson::Kind::Null;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected character in JSON"));
    }

    Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in JSON"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated escape in JSON string"));
                }
                const char esc = src_[pos_++];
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
                        if (pos_ + 4 > src_.size()) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Short \\u escape in JSON"));
                        }
                        uint32_t cp = 0u;
                        const auto [ptr, ec] = std::from_chars(src_.data() + pos_, src_.data() + pos_ + 4, cp, 16);
                        if (ec != std::errc{} || ptr != src_.data() + pos_ + 4) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid \\u hex in JSON"));
                        }
                        pos_ += 4;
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
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid escape in JSON string"));
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unescaped control character in JSON string"));
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON string"));
    }

    Result<MiniJson> parse_number() {
        const size_t start = pos_;
        bool is_neg = false;
        if (src_[pos_] == '-') {
            is_neg = true;
            ++pos_;
        }
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Leading zero not allowed in JSON number"));
            }
        } else {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid fractional JSON number"));
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid exponent in JSON number"));
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const std::string_view tok = src_.substr(start, pos_ - start);
        MiniJson v{};
        if (!is_float) {
            if (!is_neg) {
                uint64_t uv = 0ULL;
                const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
                if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
                    v.kind = MiniJson::Kind::Int;
                    v.u = uv;
                    v.i = (uv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                        ? static_cast<int64_t>(uv) : 0;
                    v.is_unsigned = true;
                    v.d = static_cast<double>(uv);
                    v.f = static_cast<float>(uv);
                    return v;
                }
            } else {
                int64_t iv = 0;
                const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
                if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
                    v.kind = MiniJson::Kind::Int;
                    v.i = iv;
                    v.d = static_cast<double>(iv);
                    v.f = static_cast<float>(iv);
                    return v;
                }
            }
        }
        std::string tmp(tok);
        char* endp = nullptr;
        const double dv = std::strtod(tmp.c_str(), &endp);
        if (!endp || *endp != '\0' || !std::isfinite(dv)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Failed parsing JSON float"));
        }
        char* endf = nullptr;
        const float fv = std::strtof(tmp.c_str(), &endf);
        v.kind = MiniJson::Kind::Double;
        v.d = dv;
        v.f = (endf && *endf == '\0') ? fv : static_cast<float>(dv);
        return v;
    }

    Result<MiniJson> parse_array(int depth) {
        ++pos_; // '['
        MiniJson v{};
        v.kind = MiniJson::Kind::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            auto elem = parse_value(depth);
            if (!elem) return std::unexpected(elem.error());
            v.arr.push_back(std::move(*elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON array"));
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return v;
            }
            if (src_[pos_] != ',') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in JSON array"));
            }
            ++pos_;
        }
    }

    Result<MiniJson> parse_object(int depth) {
        ++pos_; // '{'
        MiniJson v{};
        v.kind = MiniJson::Kind::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            auto kr = parse_string();
            if (!kr) return std::unexpected(kr.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in JSON object"));
            }
            ++pos_;
            auto vr = parse_value(depth);
            if (!vr) return std::unexpected(vr.error());
            v.obj[std::move(*kr)] = std::move(*vr);
            skip_ws();
            if (pos_ >= src_.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON object"));
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            if (src_[pos_] != ',') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in JSON object"));
            }
            ++pos_;
        }
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

Status parse_opt_bool_field(const MiniJson& obj, std::string_view key, bool& out) {
    const MiniJson* v = obj.find(key);
    if (!v) return {};
    if (v->kind != MiniJson::Kind::Bool) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Field '" + std::string(key) + "' must be a JSON boolean"));
    }
    out = v->b;
    return {};
}

Status parse_opt_str_field(const MiniJson& obj, std::string_view key, std::string& out, bool* out_present = nullptr) {
    const MiniJson* v = obj.find(key);
    if (!v) {
        if (out_present) *out_present = false;
        return {};
    }
    if (v->kind != MiniJson::Kind::String) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Field '" + std::string(key) + "' must be a JSON string"));
    }
    out = v->s;
    if (out_present) *out_present = true;
    return {};
}

Status parse_opt_u64_field(const MiniJson& obj, std::string_view key, uint64_t& out) {
    const MiniJson* v = obj.find(key);
    if (!v) return {};
    if (v->kind != MiniJson::Kind::Int || !v->is_unsigned) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Field '" + std::string(key) + "' must be a non-negative JSON integer"));
    }
    out = v->u;
    return {};
}

Status parse_opt_u32_field(const MiniJson& obj, std::string_view key, uint32_t& out) {
    const MiniJson* v = obj.find(key);
    if (!v) return {};
    if (v->kind != MiniJson::Kind::Int || !v->is_unsigned || v->u > std::numeric_limits<uint32_t>::max()) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Field '" + std::string(key) + "' must be a uint32 JSON integer"));
    }
    out = static_cast<uint32_t>(v->u);
    return {};
}

Status parse_opt_f32_field(const MiniJson& obj, std::string_view key, float& out) {
    const MiniJson* v = obj.find(key);
    if (!v) return {};
    if (v->kind != MiniJson::Kind::Double && v->kind != MiniJson::Kind::Int) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Field '" + std::string(key) + "' must be a JSON number"));
    }
    const float fv = (v->kind == MiniJson::Kind::Double) ? v->f : static_cast<float>(v->d);
    if (!std::isfinite(fv)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Field '" + std::string(key) + "' out of finite float32 range"));
    }
    out = fv;
    return {};
}

Result<VulkanDeviceSummary> decode_device_summary(const MiniJson& obj) {
    if (obj.kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "VulkanDeviceSummary JSON must be an object"));
    }
    VulkanDeviceSummary d{};
    bool has_device_name = false;
    bool has_vendor_name = false;
    bool has_device_type_name = false;
    if (auto st = parse_opt_u32_field(obj, "index", d.index); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_str_field(obj, "device_name", d.device_name, &has_device_name); !st) {
        return std::unexpected(st.error());
    }
    if (!has_device_name) {
        return std::unexpected(make_error(ErrorCode::ParseError, "VulkanDeviceSummary missing 'device_name'"));
    }
    if (auto st = parse_opt_u32_field(obj, "vendor_id", d.vendor_id); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_str_field(obj, "vendor_name", d.vendor_name, &has_vendor_name); !st) {
        return std::unexpected(st.error());
    }
    if (!has_vendor_name) {
        d.vendor_name = std::string(vulkan_vendor_name(d.vendor_id));
    }
    if (auto st = parse_opt_u32_field(obj, "device_id", d.device_id); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_u32_field(obj, "device_type", d.device_type); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_str_field(obj, "device_type_name", d.device_type_name, &has_device_type_name); !st) {
        return std::unexpected(st.error());
    }
    if (!has_device_type_name) {
        d.device_type_name = std::string(vulkan_device_type_name(d.device_type));
    }
    if (auto st = parse_opt_u32_field(obj, "driver_id", d.driver_id); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_str_field(obj, "driver_name", d.driver_name); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_str_field(obj, "driver_info", d.driver_info); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_u32_field(obj, "raw_driver_version", d.raw_driver_version); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "raw_api_version", d.raw_api_version); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "api_version", d.api_version); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_str_field(obj, "conformance_version", d.conformance_version); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u64_field(obj, "dedicated_vram_bytes", d.dedicated_vram_bytes); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "hardware_accelerated", d.hardware_accelerated); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "meets_minimum_requirements", d.meets_minimum_requirements); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "ineligible_reason", d.ineligible_reason); !st) {
        return std::unexpected(st.error());
    }

    if (auto st = parse_opt_bool_field(obj, "has_memory_budget", d.has_memory_budget); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_swapchain", d.has_swapchain); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_swapchain_colorspace", d.has_swapchain_colorspace); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_hdr10_st2084", d.has_hdr10_st2084); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_scrgb_linear", d.has_scrgb_linear); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_bindless_textures", d.has_bindless_textures); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_fill_mode_non_solid", d.has_fill_mode_non_solid); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_texture_compression_bc", d.has_texture_compression_bc); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_mesh_shader", d.has_mesh_shader); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_fragment_stores_and_atomics", d.has_fragment_stores_and_atomics); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_sparse_binding", d.has_sparse_binding); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_sparse_residency_image2d", d.has_sparse_residency_image2d); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_acceleration_structure", d.has_acceleration_structure); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_ray_query", d.has_ray_query); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_ray_tracing_pipeline", d.has_ray_tracing_pipeline); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_timeline_semaphore", d.has_timeline_semaphore); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_timestamps", d.has_timestamps); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "timestamp_valid_bits", d.timestamp_valid_bits); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_f32_field(obj, "timestamp_period_ns", d.timestamp_period_ns); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_multi_draw_indirect", d.has_multi_draw_indirect); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_draw_indirect_first_instance", d.has_draw_indirect_first_instance); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_dynamic_rendering", d.has_dynamic_rendering); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "has_synchronization2", d.has_synchronization2); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "max_image_dimension_2d", d.max_image_dimension_2d); !st) {
        return std::unexpected(st.error());
    }
    return d;
}

Result<FeatureStatusEntry> decode_feature_entry(const MiniJson& obj) {
    if (obj.kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "FeatureStatusEntry JSON must be an object"));
    }
    FeatureStatusEntry e{};
    bool has_name = false;
    if (auto st = parse_opt_str_field(obj, "name", e.name, &has_name); !st) {
        return std::unexpected(st.error());
    }
    if (!has_name || e.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "FeatureStatusEntry missing 'name'"));
    }
    std::string state_str;
    bool has_state = false;
    if (auto st = parse_opt_str_field(obj, "state", state_str, &has_state); !st) {
        return std::unexpected(st.error());
    }
    if (has_state) {
        FeatureState parsed_state{};
        if (!parse_feature_state(state_str, parsed_state)) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "FeatureStatusEntry invalid 'state': '" + state_str + "'"));
        }
    }
    if (auto st = parse_opt_bool_field(obj, "hardware_supported", e.hardware_supported); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "requested", e.requested); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "active", e.active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "fallback_active", e.fallback_active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "active_path", e.active_path); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "reason", e.reason); !st) {
        return std::unexpected(st.error());
    }
    return e;
}

Result<UpscalerBackendReport> decode_upscaler_entry(const MiniJson& obj) {
    if (obj.kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "UpscalerBackendReport JSON must be an object"));
    }
    UpscalerBackendReport u{};
    bool has_name = false;
    if (auto st = parse_opt_str_field(obj, "name", u.name, &has_name); !st) {
        return std::unexpected(st.error());
    }
    if (!has_name || u.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "UpscalerBackendReport missing 'name'"));
    }
    if (auto st = parse_opt_bool_field(obj, "runtime_library_found", u.runtime_library_found); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "sdk_payload_present", u.sdk_payload_present); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "hardware_supported", u.hardware_supported); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "requested", u.requested); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "active", u.active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "fallback_active", u.fallback_active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "active_path", u.active_path); !st) {
        return std::unexpected(st.error());
    }
    std::string ignored_res;
    if (auto st = parse_opt_str_field(obj, "render_resolution", ignored_res); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "display_resolution", ignored_res); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "render_width", u.render_width); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "render_height", u.render_height); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "display_width", u.display_width); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "display_height", u.display_height); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_f32_field(obj, "mip_lod_bias", u.mip_lod_bias); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "jitter_phase_count", u.jitter_phase_count); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "reason", u.reason); !st) {
        return std::unexpected(st.error());
    }
    return u;
}

Result<UpscalerTelemetryReport> decode_upscaler_telemetry(const MiniJson& obj) {
    if (obj.kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "UpscalerTelemetryReport JSON must be an object"));
    }
    UpscalerTelemetryReport t{};
    if (auto st = parse_opt_u64_field(obj, "dispatch_failures", t.dispatch_failures); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "consecutive_failures", t.consecutive_failures); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u64_field(obj, "recovery_fallbacks", t.recovery_fallbacks); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u64_field(obj, "history_resets", t.history_resets); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "circuit_breaker_threshold", t.circuit_breaker_threshold); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "fallback_active", t.fallback_active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "circuit_breaker_tripped", t.circuit_breaker_tripped); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "last_error_code", t.last_error_code); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "last_error_message", t.last_error_message); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "fallback_reason", t.fallback_reason); !st) {
        return std::unexpected(st.error());
    }
    return t;
}

Result<UpscalerEvidence> decode_upscaler_evidence(const MiniJson& obj) {
    if (obj.kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "'upscaler_evidence' must be a JSON object"));
    }
    UpscalerEvidence e{};
    for (const auto& [name, result] : kUpscalerEvidenceParts) {
        CheckResult& out = e.*result;
        const MiniJson* item = obj.find(name);
        if (item == nullptr) continue;
        if (item->kind != MiniJson::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("'{}' must be a JSON object", name)));
        }
        std::string state;
        if (auto st = parse_opt_str_field(*item, "state", state); !st) return std::unexpected(st.error());
        if (!parse_check_state(state, out.state)) {
            return std::unexpected(make_error(ErrorCode::ParseError, std::format("'{}' has an unknown state", name)));
        }
        if (auto st = parse_opt_str_field(*item, "detail", out.detail); !st) return std::unexpected(st.error());
    }
    return e;
}

} // namespace

std::string_view to_string(CheckState state) noexcept {
    switch (state) {
        case CheckState::NotRun: return "not_run";
        case CheckState::Passed: return "passed";
        case CheckState::Failed: return "failed";
        case CheckState::Unavailable: return "unavailable";
    }
    return "not_run";
}

bool parse_check_state(std::string_view text, CheckState& out) noexcept {
    for (const CheckState s : {CheckState::NotRun, CheckState::Passed, CheckState::Failed, CheckState::Unavailable}) {
        if (text == to_string(s)) {
            out = s;
            return true;
        }
    }
    return false;
}

bool UpscalerEvidence::any_failed() const noexcept {
    return std::ranges::any_of(kUpscalerEvidenceParts,
                               [&](const UpscalerEvidencePart& p) { return (this->*p.result).state == CheckState::Failed; });
}

void UpscalerEvidence::merge(const UpscalerEvidence& other) {
    const auto strength = [](CheckState s) {
        switch (s) {
            case CheckState::Failed: return 3;
            case CheckState::Passed: return 2;
            case CheckState::Unavailable: return 1;
            case CheckState::NotRun: break;
        }
        return 0;
    };
    for (const auto& [name, result] : kUpscalerEvidenceParts) {
        CheckResult& mine = this->*result;
        const CheckResult& theirs = other.*result;
        if (strength(theirs.state) > strength(mine.state)) {
            mine = theirs;
        } else if (mine.state == CheckState::Failed && theirs.state == CheckState::Failed && mine.detail != theirs.detail) {
            mine.detail += "; " + theirs.detail;
        }
    }
}

std::string to_json(const UpscalerEvidence& evidence, int indent) {
    std::string out;
    serialize_upscaler_evidence(out, evidence, indent, 0);
    return out;
}

bool parse_feature_state(std::string_view text, FeatureState& out) noexcept {
    text = trim_sv(text);
    if (eq_icase(text, "unsupported")) { out = FeatureState::Unsupported; return true; }
    if (eq_icase(text, "supported_inactive")) { out = FeatureState::SupportedInactive; return true; }
    if (eq_icase(text, "active")) { out = FeatureState::Active; return true; }
    if (eq_icase(text, "fallback_active")) { out = FeatureState::FallbackActive; return true; }
    return false;
}

std::string_view vulkan_device_type_name(uint32_t raw_device_type) noexcept {
    switch (raw_device_type) {
        case static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu): return "integrated";
        case static_cast<uint32_t>(VulkanDeviceType::DiscreteGpu):   return "discrete";
        case static_cast<uint32_t>(VulkanDeviceType::VirtualGpu):    return "virtual";
        case static_cast<uint32_t>(VulkanDeviceType::Cpu):           return "cpu";
        default:                                                    return "other";
    }
}

bool parse_vulkan_device_type(std::string_view text, uint32_t& out_device_type) noexcept {
    text = trim_sv(text);
    if (eq_icase(text, "discrete") || eq_icase(text, "dgpu") || eq_icase(text, "discrete_gpu")) {
        out_device_type = static_cast<uint32_t>(VulkanDeviceType::DiscreteGpu);
        return true;
    }
    if (eq_icase(text, "integrated") || eq_icase(text, "igpu") || eq_icase(text, "integrated_gpu")) {
        out_device_type = static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu);
        return true;
    }
    if (eq_icase(text, "virtual") || eq_icase(text, "vgpu") || eq_icase(text, "virtual_gpu")) {
        out_device_type = static_cast<uint32_t>(VulkanDeviceType::VirtualGpu);
        return true;
    }
    if (eq_icase(text, "cpu") || eq_icase(text, "software") || eq_icase(text, "sw")) {
        out_device_type = static_cast<uint32_t>(VulkanDeviceType::Cpu);
        return true;
    }
    if (eq_icase(text, "other")) {
        out_device_type = static_cast<uint32_t>(VulkanDeviceType::Other);
        return true;
    }
    return false;
}

std::string_view vulkan_vendor_name(uint32_t vendor_id) noexcept {
    switch (vendor_id) {
        case 0x10DEu: return "NVIDIA";
        case 0x1002u: return "AMD";
        case 0x8086u: return "Intel";
        case 0x13B5u: return "ARM";
        case 0x5143u: return "Qualcomm";
        case 0x106Bu: return "Apple";
        case 0x1010u: return "Imagination";
        case 0x14E4u: return "Broadcom";
        case 0x10005u: return "Mesa";
        default: return "Unknown";
    }
}

std::string_view vulkan_driver_id_name(uint32_t driver_id) noexcept {
    switch (driver_id) {
        case 1u:  return "AMD_PROPRIETARY";
        case 2u:  return "AMD_OPEN_SOURCE";
        case 3u:  return "MESA_RADV";
        case 4u:  return "NVIDIA_PROPRIETARY";
        case 5u:  return "INTEL_PROPRIETARY_WINDOWS";
        case 6u:  return "INTEL_OPEN_SOURCE_MESA";
        case 7u:  return "IMAGINATION_PROPRIETARY";
        case 8u:  return "QUALCOMM_PROPRIETARY";
        case 9u:  return "ARM_PROPRIETARY";
        case 10u: return "GOOGLE_SWIFTSHADER";
        case 11u: return "GGP_PROPRIETARY";
        case 12u: return "BROADCOM_PROPRIETARY";
        case 13u: return "MESA_LLVMPIPE";
        case 14u: return "MOLTENVK";
        case 18u: return "MESA_TURNIP";
        case 19u: return "MESA_V3DV";
        case 20u: return "MESA_PANVK";
        case 21u: return "SAMSUNG_PROPRIETARY";
        case 22u: return "MESA_VENUS";
        case 23u: return "MESA_DOZEN";
        case 24u: return "MESA_NVK";
        case 25u: return "IMAGINATION_OPEN_SOURCE_MESA";
        case 26u: return "MESA_HONEYKRISP";
        default:  return "UNKNOWN";
    }
}

std::string format_vulkan_api_version(uint32_t raw_api_version) {
    const uint32_t major = (raw_api_version >> 22u) & 0x7Fu;
    const uint32_t minor = (raw_api_version >> 12u) & 0x3FFu;
    const uint32_t patch = raw_api_version & 0xFFFu;
    return std::format("{}.{}.{}", major, minor, patch);
}

std::string VkDeviceSelection::describe() const {
    if (is_empty()) return "auto";
    std::string out;
    auto add_part = [&](std::string part) {
        if (!out.empty()) out += ",";
        out += std::move(part);
    };
    if (gpu_index >= 0) {
        add_part(std::format("index={}", gpu_index));
    }
    if (device_type.has_value()) {
        add_part(std::format("type={}", vulkan_device_type_name(*device_type)));
    }
    if (vendor_id != 0u) {
        add_part(std::format("vendor=0x{:04x}", vendor_id));
    }
    if (!name_substr.empty()) {
        add_part(std::format("name={}", name_substr));
    }
    return out;
}

Result<VkDeviceSelection> parse_vk_device_selection(std::string_view spec) {
    spec = trim_sv(spec);
    VkDeviceSelection sel{};
    if (spec.empty() || eq_icase(spec, "auto")) {
        return sel;
    }

    size_t pos = 0u;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string_view raw_tok = (comma == std::string_view::npos)
            ? spec.substr(pos)
            : spec.substr(pos, comma - pos);
        const std::string_view tok = trim_sv(raw_tok);
        if (tok.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Empty clause in Vulkan GPU selector: '" + std::string(spec) + "'"));
        }

        const size_t eq = tok.find('=');
        if (eq != std::string_view::npos) {
            const std::string_view key = trim_sv(tok.substr(0, eq));
            const std::string_view val = trim_sv(tok.substr(eq + 1));
            if (val.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Missing value in Vulkan GPU selector clause: '" + std::string(tok) + "'"));
            }
            if (eq_icase(key, "index") || eq_icase(key, "gpu")) {
                int32_t idx = -1;
                if (!parse_i32_exact(val, idx) || idx < 0) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                      "Invalid non-negative GPU index in selector: '" + std::string(tok) + "'"));
                }
                sel.gpu_index = idx;
            } else if (eq_icase(key, "type") || eq_icase(key, "gpu_type")) {
                uint32_t dt = 0u;
                if (!parse_vulkan_device_type(val, dt)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                      "Unknown Vulkan GPU type in selector: '" + std::string(val) + "'"));
                }
                sel.device_type = dt;
            } else if (eq_icase(key, "vendor") || eq_icase(key, "vendor_id")) {
                uint32_t vid = 0u;
                if (!parse_vendor_id(val, vid)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                      "Invalid Vulkan vendor in selector: '" + std::string(val) + "'"));
                }
                sel.vendor_id = vid;
            } else if (eq_icase(key, "name")) {
                sel.name_substr = std::string(val);
            } else {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unknown key in Vulkan GPU selector: '" + std::string(key) + "'"));
            }
        } else {
            int32_t idx = -1;
            uint32_t dt = 0u;
            if (eq_icase(tok, "auto")) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Selector 'auto' cannot be combined with other clauses: '" + std::string(spec) + "'"));
            } else if (is_signed_integer_literal(tok)) {
                if (!parse_i32_exact(tok, idx) || idx < 0) {
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument,
                        "Invalid non-negative 32-bit GPU index in selector: '" + std::string(tok) + "'"));
                }
                sel.gpu_index = idx;
            } else if (parse_vulkan_device_type(tok, dt)) {
                sel.device_type = dt;
            } else if (eq_icase(tok, "nvidia") || eq_icase(tok, "amd") || eq_icase(tok, "intel")) {
                uint32_t vid = 0u;
                (void)parse_vendor_id(tok, vid);
                sel.vendor_id = vid;
            } else if (tok.size() >= 2u && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
                uint32_t vid = 0u;
                if (!parse_vendor_id(tok, vid)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                      "Invalid hex vendor ID in GPU selector: '" + std::string(tok) + "'"));
                }
                sel.vendor_id = vid;
            } else {
                sel.name_substr = std::string(tok);
            }
        }

        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }

    return sel;
}

Result<VkDeviceSelection> parse_vk_device_selection_from_env() {
    VkDeviceSelection sel{};
    if (const char* env_dev = std::getenv("STRATUM_VK_DEVICE"); env_dev && env_dev[0] != '\0') {
        auto parsed = parse_vk_device_selection(env_dev);
        if (!parsed) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid STRATUM_VK_DEVICE='" + std::string(env_dev) + "': " +
                                                  parsed.error().message));
        }
        sel = *parsed;
    }
    if (const char* env_type = std::getenv("STRATUM_VK_GPU_TYPE"); env_type && env_type[0] != '\0') {
        const std::string_view sv = trim_sv(env_type);
        if (!sv.empty() && !eq_icase(sv, "auto")) {
            uint32_t dt = 0u;
            if (!parse_vulkan_device_type(sv, dt)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Invalid STRATUM_VK_GPU_TYPE='" + std::string(sv) +
                                                      "' (expected discrete|integrated|virtual|cpu|other)"));
            }
            sel.device_type = dt;
        }
    }
    return sel;
}

bool matches_vk_device_selection(const VulkanDeviceSummary& dev,
                                 const VkDeviceSelection& sel) noexcept {
    if (sel.is_empty()) {
        return true;
    }
    if (sel.gpu_index >= 0 && static_cast<uint32_t>(sel.gpu_index) != dev.index) {
        return false;
    }
    if (sel.vendor_id != 0u && dev.vendor_id != sel.vendor_id) {
        return false;
    }
    if (sel.device_type.has_value() && dev.device_type != *sel.device_type) {
        return false;
    }
    if (!sel.name_substr.empty()) {
        const bool match_name = contains_icase(dev.device_name, sel.name_substr);
        const bool match_driver = contains_icase(dev.driver_name, sel.name_substr) ||
                                  contains_icase(dev.driver_info, sel.name_substr);
        if (!match_name && !match_driver) {
            return false;
        }
    }
    return true;
}

const FeatureStatusEntry* HardwareFeatureReport::find_feature(std::string_view name) const noexcept {
    for (const FeatureStatusEntry& e : features) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

const UpscalerBackendReport* HardwareFeatureReport::find_upscaler(std::string_view name) const noexcept {
    for (const UpscalerBackendReport& u : upscalers) {
        if (u.name == name) {
            return &u;
        }
    }
    return nullptr;
}

uint32_t HardwareFeatureReport::count_by_state(FeatureState st) const noexcept {
    uint32_t count = 0u;
    for (const FeatureStatusEntry& e : features) {
        if (e.state() == st) {
            ++count;
        }
    }
    return count;
}

std::vector<std::string> HardwareFeatureReport::feature_names_with_state(FeatureState st) const {
    std::vector<std::string> out;
    for (const FeatureStatusEntry& e : features) {
        if (e.state() == st) {
            out.push_back(e.name);
        }
    }
    return out;
}

std::vector<std::string> HardwareFeatureReport::active_feature_names() const {
    return feature_names_with_state(FeatureState::Active);
}

std::vector<std::string> HardwareFeatureReport::fallback_feature_names() const {
    return feature_names_with_state(FeatureState::FallbackActive);
}

HardwareFeatureReport make_non_vulkan_feature_report(std::string_view backend_name,
                                                     std::string_view reason) {
    HardwareFeatureReport rep{};
    rep.backend = backend_name.empty() ? std::string("software") : std::string(backend_name);
    rep.vulkan_active = false;
    rep.vt_active_mode = "inactive";
    rep.upscaler_requested = "none";
    rep.upscaler_active = "none";
    const RhiBackendInfo wgpu_info = probe_webgpu_backend();
    rep.webgpu_compiled_in = wgpu_info.compiled_in;
    rep.webgpu_runtime_available = wgpu_info.runtime_available;
    rep.webgpu_detail = wgpu_info.detail;

    const std::string fallback_reason = reason.empty()
        ? std::format("Vulkan backend inactive (active backend is '{}')", rep.backend)
        : std::string(reason);
    const std::string path = "non_vulkan_" + rep.backend;
    const CheckResult no_vendor{CheckState::Unavailable, "vendor upscalers need the Vulkan backend (active: " + rep.backend + ")"};
    rep.upscaler_evidence.vendor_initialization = no_vendor;
    rep.upscaler_evidence.vendor_dispatch = no_vendor;
    rep.upscaler_evidence.hardware_fallback_image = no_vendor;

    static constexpr std::array<std::string_view, 13> kAllTracks = {
        kFeatureMeshShader,
        kFeatureRayQuery,
        kFeatureRtPipeline,
        kFeatureSparseResidency2D,
        kFeatureFragmentStores,
        kFeatureDescriptorIndexing,
        kFeatureTimelineSemaphore,
        kFeatureTimestamps,
        kFeatureDynamicRenderingSync2,
        kFeatureHdrSwapchain,
        kFeatureUpscaler,
        kFeaturePipelineCache,
        kFeatureSyncValidation
    };

    rep.features.reserve(kAllTracks.size());
    for (std::string_view name : kAllTracks) {
        FeatureStatusEntry e{};
        e.name = std::string(name);
        e.hardware_supported = false;
        e.requested = false;
        e.active = false;
        e.fallback_active = false;
        e.active_path = path;
        e.reason = fallback_reason;
        rep.features.push_back(std::move(e));
    }

    static constexpr std::array<std::string_view, 4> kAllUpscalers = {
        "dlss", "fsr", "xess", "native_tsr"
    };
    rep.upscalers.reserve(kAllUpscalers.size());
    for (std::string_view uname : kAllUpscalers) {
        UpscalerBackendReport u{};
        u.name = std::string(uname);
        u.active_path = path;
        u.reason = fallback_reason;
        rep.upscalers.push_back(std::move(u));
    }
    return rep;
}

std::string to_json(const FeatureStatusEntry& entry, int indent) {
    std::string out;
    out.reserve(256u);
    serialize_feature_entry(out, entry, indent, 0);
    return out;
}

std::string to_json(const UpscalerBackendReport& entry, int indent) {
    std::string out;
    out.reserve(384u);
    serialize_upscaler_entry(out, entry, indent, 0);
    return out;
}

std::string to_json(const VulkanDeviceSummary& dev, int indent) {
    std::string out;
    out.reserve(1024u);
    serialize_device_summary(out, dev, indent, 0);
    return out;
}

std::string to_json(const HardwareFeatureReport& report, int indent) {
    std::string out;
    out.reserve(4096u);
    const std::string_view sep = (indent > 0) ? ": " : ":";

    out.push_back('{');
    bool first = true;
    auto key = [&](std::string_view k) {
        if (!first) out.push_back(',');
        first = false;
        append_nl_indent(out, indent, 1);
        append_json_escaped(out, k);
        out += sep;
    };
    auto kv_str = [&](std::string_view k, std::string_view v) { key(k); append_json_escaped(out, v); };
    auto kv_bool = [&](std::string_view k, bool v) { key(k); out += (v ? "true" : "false"); };

    kv_str("backend", report.backend);
    kv_bool("vulkan_active", report.vulkan_active);
    kv_bool("validation_layer_available", report.validation_layer_available);
    kv_bool("sync_validation_available", report.sync_validation_available);
    kv_bool("sparse_probe_verified", report.sparse_probe_verified);
    kv_str("vt_active_mode", report.vt_active_mode);
    kv_bool("webgpu_compiled_in", report.webgpu_compiled_in);
    kv_bool("webgpu_runtime_available", report.webgpu_runtime_available);
    kv_str("webgpu_detail", report.webgpu_detail);
    kv_str("upscaler_requested", report.upscaler_requested);
    kv_str("upscaler_active", report.upscaler_active);
    kv_str("upscaler_quality", report.upscaler_quality);
    kv_bool("upscaler_ngx_detected", report.upscaler_ngx_detected);
    kv_bool("upscaler_dlss_supported", report.upscaler_dlss_supported);
    kv_bool("upscaler_fsr_detected", report.upscaler_fsr_detected);
    kv_bool("upscaler_fsr_supported", report.upscaler_fsr_supported);
    kv_bool("upscaler_xess_detected", report.upscaler_xess_detected);
    kv_bool("upscaler_xess_supported", report.upscaler_xess_supported);
    key("upscaler_render_width"); out += std::to_string(report.upscaler_render_width);
    key("upscaler_render_height"); out += std::to_string(report.upscaler_render_height);
    key("upscaler_display_width"); out += std::to_string(report.upscaler_display_width);
    key("upscaler_display_height"); out += std::to_string(report.upscaler_display_height);
    key("upscaler_mip_lod_bias"); out += format_f32_json(report.upscaler_mip_lod_bias);
    key("upscaler_jitter_phase_count"); out += std::to_string(report.upscaler_jitter_phase_count);
    key("upscaler_telemetry");
    serialize_upscaler_telemetry(out, report.upscaler_telemetry, indent, 1);
    key("upscaler_evidence");
    serialize_upscaler_evidence(out, report.upscaler_evidence, indent, 1);

    key("upscalers");
    out.push_back('[');
    for (size_t i = 0; i < report.upscalers.size(); ++i) {
        if (i > 0u) out.push_back(',');
        append_nl_indent(out, indent, 2);
        serialize_upscaler_entry(out, report.upscalers[i], indent, 2);
    }
    if (!report.upscalers.empty()) {
        append_nl_indent(out, indent, 1);
    }
    out.push_back(']');

    key("selected_device");
    if (report.selected_device.has_value()) {
        serialize_device_summary(out, *report.selected_device, indent, 1);
    } else {
        out += "null";
    }

    key("enumerated_devices");
    out.push_back('[');
    for (size_t i = 0; i < report.enumerated_devices.size(); ++i) {
        if (i > 0u) out.push_back(',');
        append_nl_indent(out, indent, 2);
        serialize_device_summary(out, report.enumerated_devices[i], indent, 2);
    }
    if (!report.enumerated_devices.empty()) {
        append_nl_indent(out, indent, 1);
    }
    out.push_back(']');

    key("features");
    out.push_back('[');
    for (size_t i = 0; i < report.features.size(); ++i) {
        if (i > 0u) out.push_back(',');
        append_nl_indent(out, indent, 2);
        serialize_feature_entry(out, report.features[i], indent, 2);
    }
    if (!report.features.empty()) {
        append_nl_indent(out, indent, 1);
    }
    out.push_back(']');

    key("summary");
    out.push_back('{');
    auto sum_kv = [&](bool sfirst, std::string_view k, uint32_t val) {
        if (!sfirst) out.push_back(',');
        append_nl_indent(out, indent, 2);
        append_json_escaped(out, k);
        out += sep;
        out += std::to_string(val);
    };
    sum_kv(true, "total", static_cast<uint32_t>(report.features.size()));
    sum_kv(false, "active", report.count_by_state(FeatureState::Active));
    sum_kv(false, "fallback_active", report.count_by_state(FeatureState::FallbackActive));
    sum_kv(false, "supported_inactive", report.count_by_state(FeatureState::SupportedInactive));
    sum_kv(false, "unsupported", report.count_by_state(FeatureState::Unsupported));
    append_nl_indent(out, indent, 1);
    out.push_back('}');

    append_nl_indent(out, indent, 0);
    out.push_back('}');
    return out;
}

Result<VulkanDeviceSummary> parse_vulkan_device_summary_json(std::string_view json_text) {
    MiniJsonParser parser(json_text);
    auto root = parser.parse_root();
    if (!root) return std::unexpected(root.error());
    return decode_device_summary(*root);
}

Result<HardwareFeatureReport> parse_hardware_feature_report_json(std::string_view json_text) {
    MiniJsonParser parser(json_text);
    auto root_res = parser.parse_root();
    if (!root_res) return std::unexpected(root_res.error());
    const MiniJson& obj = *root_res;
    if (obj.kind != MiniJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "HardwareFeatureReport JSON must be an object"));
    }

    HardwareFeatureReport rep{};
    bool has_backend = false;
    if (auto st = parse_opt_str_field(obj, "backend", rep.backend, &has_backend); !st) {
        return std::unexpected(st.error());
    }
    if (!has_backend) {
        return std::unexpected(make_error(ErrorCode::ParseError, "HardwareFeatureReport missing 'backend'"));
    }
    if (auto st = parse_opt_bool_field(obj, "vulkan_active", rep.vulkan_active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "validation_layer_available", rep.validation_layer_available); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "sync_validation_available", rep.sync_validation_available); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "sparse_probe_verified", rep.sparse_probe_verified); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "vt_active_mode", rep.vt_active_mode); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "webgpu_compiled_in", rep.webgpu_compiled_in); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "webgpu_runtime_available", rep.webgpu_runtime_available); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "webgpu_detail", rep.webgpu_detail); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "upscaler_requested", rep.upscaler_requested); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "upscaler_active", rep.upscaler_active); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_str_field(obj, "upscaler_quality", rep.upscaler_quality); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "upscaler_ngx_detected", rep.upscaler_ngx_detected); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "upscaler_dlss_supported", rep.upscaler_dlss_supported); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "upscaler_fsr_detected", rep.upscaler_fsr_detected); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "upscaler_fsr_supported", rep.upscaler_fsr_supported); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "upscaler_xess_detected", rep.upscaler_xess_detected); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_bool_field(obj, "upscaler_xess_supported", rep.upscaler_xess_supported); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "upscaler_render_width", rep.upscaler_render_width); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "upscaler_render_height", rep.upscaler_render_height); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "upscaler_display_width", rep.upscaler_display_width); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "upscaler_display_height", rep.upscaler_display_height); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_f32_field(obj, "upscaler_mip_lod_bias", rep.upscaler_mip_lod_bias); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_u32_field(obj, "upscaler_jitter_phase_count", rep.upscaler_jitter_phase_count); !st) {
        return std::unexpected(st.error());
    }
    if (const MiniJson* ut = obj.find("upscaler_telemetry")) {
        auto tr = decode_upscaler_telemetry(*ut);
        if (!tr) return std::unexpected(tr.error());
        rep.upscaler_telemetry = std::move(*tr);
    }
    if (const MiniJson* ue = obj.find("upscaler_evidence")) {
        auto er = decode_upscaler_evidence(*ue);
        if (!er) return std::unexpected(er.error());
        rep.upscaler_evidence = std::move(*er);
    }

    if (const MiniJson* ups = obj.find("upscalers")) {
        if (ups->kind != MiniJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'upscalers' must be a JSON array"));
        }
        rep.upscalers.reserve(ups->arr.size());
        for (const MiniJson& item : ups->arr) {
            auto ur = decode_upscaler_entry(item);
            if (!ur) return std::unexpected(ur.error());
            rep.upscalers.push_back(std::move(*ur));
        }
    }

    if (const MiniJson* sel = obj.find("selected_device"); sel && sel->kind != MiniJson::Kind::Null) {
        auto dr = decode_device_summary(*sel);
        if (!dr) return std::unexpected(dr.error());
        rep.selected_device = std::move(*dr);
    }

    if (const MiniJson* devs = obj.find("enumerated_devices")) {
        if (devs->kind != MiniJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'enumerated_devices' must be a JSON array"));
        }
        rep.enumerated_devices.reserve(devs->arr.size());
        for (const MiniJson& item : devs->arr) {
            auto dr = decode_device_summary(item);
            if (!dr) return std::unexpected(dr.error());
            rep.enumerated_devices.push_back(std::move(*dr));
        }
    }

    if (const MiniJson* feats = obj.find("features")) {
        if (feats->kind != MiniJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'features' must be a JSON array"));
        }
        rep.features.reserve(feats->arr.size());
        for (const MiniJson& item : feats->arr) {
            auto fr = decode_feature_entry(item);
            if (!fr) return std::unexpected(fr.error());
            rep.features.push_back(std::move(*fr));
        }
    }

    if (const MiniJson* sum = obj.find("summary")) {
        if (sum->kind != MiniJson::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'summary' must be a JSON object"));
        }
    }

    return rep;
}

} // namespace stratum::rhi
