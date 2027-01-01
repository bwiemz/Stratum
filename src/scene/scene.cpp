#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#if defined(_WIN32)
#include <chrono>
#include <thread>
#endif
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace stratum::scene {

namespace {

std::string body_type_to_string(ecs::BodyType t) {
    switch (t) {
        case ecs::BodyType::Static: return "static";
        case ecs::BodyType::Dynamic: return "dynamic";
        case ecs::BodyType::Kinematic: return "kinematic";
    }
    return "dynamic";
}

Result<ecs::BodyType> body_type_from_string(std::string_view s) {
    if (s == "static") return ecs::BodyType::Static;
    if (s == "dynamic") return ecs::BodyType::Dynamic;
    if (s == "kinematic") return ecs::BodyType::Kinematic;
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid physics body type: " + std::string(s)));
}

std::string shape_type_to_string(ecs::ShapeType s) {
    switch (s) {
        case ecs::ShapeType::Sphere: return "sphere";
        case ecs::ShapeType::Box: return "box";
        case ecs::ShapeType::Capsule: return "capsule";
        case ecs::ShapeType::Plane: return "plane";
        case ecs::ShapeType::Heightfield: return "heightfield";
    }
    return "box";
}

Result<ecs::ShapeType> shape_type_from_string(std::string_view s) {
    if (s == "sphere") return ecs::ShapeType::Sphere;
    if (s == "box") return ecs::ShapeType::Box;
    if (s == "capsule") return ecs::ShapeType::Capsule;
    if (s == "plane") return ecs::ShapeType::Plane;
    if (s == "heightfield") return ecs::ShapeType::Heightfield;
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid physics shape type: " + std::string(s)));
}

std::string particle_shape_to_string(uint8_t s) {
    switch (s) {
        case 0u: return "point";
        case 1u: return "sphere";
        case 2u: return "cone";
        case 3u: return "box";
        case 4u: return "circle";
        default: return "point";
    }
}

Result<uint8_t> particle_shape_from_string(std::string_view s) {
    if (s == "point") return uint8_t{0};
    if (s == "sphere") return uint8_t{1};
    if (s == "cone") return uint8_t{2};
    if (s == "box") return uint8_t{3};
    if (s == "circle") return uint8_t{4};
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid particle_emitter.shape (expected point|sphere|cone|box|circle): " + std::string(s)));
}

std::string particle_blend_to_string(uint8_t b) {
    return (b == 1u) ? "alpha" : "additive";
}

Result<uint8_t> particle_blend_from_string(std::string_view s) {
    if (s == "additive" || s == "Additive") return uint8_t{0};
    if (s == "alpha" || s == "alpha_blend" || s == "Alpha" || s == "AlphaBlend") return uint8_t{1};
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid particle_emitter.blend_mode (expected additive|alpha): " + std::string(s)));
}

std::string particle_space_to_string(uint8_t sp) {
    return (sp == 1u) ? "local" : "world";
}

Result<uint8_t> particle_space_from_string(std::string_view s) {
    if (s == "world" || s == "World") return uint8_t{0};
    if (s == "local" || s == "Local") return uint8_t{1};
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid particle_emitter.space (expected world|local): " + std::string(s)));
}

std::string sub_trigger_to_string(uint8_t t) {
    switch (t) {
        case 1u: return "on_death";
        case 2u: return "on_birth";
        default: return "none";
    }
}

Result<uint8_t> sub_trigger_from_string(std::string_view s) {
    if (s == "none" || s == "None") return uint8_t{0};
    if (s == "on_death" || s == "OnDeath") return uint8_t{1};
    if (s == "on_birth" || s == "OnBirth") return uint8_t{2};
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid particle_emitter.sub_emitter_trigger (expected none|on_death|on_birth): " + std::string(s)));
}

std::string cloth_pin_mode_to_string(uint8_t m) {
    switch (m) {
        case 0u: return "top_edge";
        case 1u: return "top_corners";
        case 2u: return "left_edge";
        case 3u: return "cape_shoulders";
        case 4u: return "none";
        default: return "top_edge";
    }
}

Result<uint8_t> cloth_pin_mode_from_string(std::string_view s) {
    if (s == "top_edge" || s == "TopEdge") return uint8_t{0};
    if (s == "top_corners" || s == "TopCorners") return uint8_t{1};
    if (s == "left_edge" || s == "LeftEdge") return uint8_t{2};
    if (s == "cape_shoulders" || s == "CapeShoulders") return uint8_t{3};
    if (s == "none" || s == "None") return uint8_t{4};
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid cloth.pin_mode: " + std::string(s)));
}

// --- .stscene Lexer & Recursive Descent Parser ---

class StSceneParser {
public:
    explicit StSceneParser(std::string_view src) noexcept : src_(src) {}

    Result<SceneDocument> parse() {
        skip_ws_and_comments();
        auto kw = parse_ident();
        if (!kw || *kw != "scene") {
            return fail("Expected top-level 'scene' keyword");
        }
        skip_ws_and_comments();
        auto scene_name = parse_string();
        if (!scene_name) return std::unexpected(scene_name.error());

        SceneDocument doc;
        doc.schema_version = 1u; // legacy v1 default when version: is omitted
        doc.name = std::move(*scene_name);

        skip_ws_and_comments();
        if (!consume('{')) {
            return fail("Expected '{' after scene name");
        }

        while (true) {
            skip_ws_and_comments();
            if (pos_ >= src_.size()) {
                return fail("Unexpected end of file inside scene block");
            }
            if (peek() == '}') {
                advance();
                break;
            }
            if (peek() == ',') {
                advance();
                continue;
            }

            auto decl = parse_ident();
            if (!decl) return std::unexpected(decl.error());

            if (*decl == "version") {
                if (auto st = expect_colon(); !st) return std::unexpected(st.error());
                auto v = parse_schema_version();
                if (!v) return std::unexpected(v.error());
                doc.schema_version = *v;
            } else if (*decl == "settings") {
                if (auto st = parse_settings(doc.settings); !st) return std::unexpected(st.error());
            } else if (*decl == "camera") {
                SceneCamera cam;
                if (auto st = parse_camera(cam); !st) return std::unexpected(st.error());
                doc.cameras.push_back(std::move(cam));
            } else if (*decl == "light") {
                SceneLight light;
                if (auto st = parse_light(light); !st) return std::unexpected(st.error());
                doc.lights.push_back(std::move(light));
            } else if (*decl == "entity") {
                SceneEntity ent;
                if (auto st = parse_entity(ent); !st) return std::unexpected(st.error());
                doc.entities.push_back(std::move(ent));
            } else if (*decl == "prefab_instance") {
                ScenePrefabInstance pi;
                if (auto st = parse_prefab_instance(pi); !st) return std::unexpected(st.error());
                doc.prefab_instances.push_back(std::move(pi));
            } else {
                return fail("Unknown top-level scene declaration: " + *decl);
            }
        }

        skip_ws_and_comments();
        if (pos_ < src_.size()) {
            return fail("Unexpected trailing tokens after scene block");
        }
        return doc;
    }

    Result<PrefabDocument> parse_prefab() {
        skip_ws_and_comments();
        auto kw = parse_ident();
        if (!kw || *kw != "prefab") {
            return fail("Expected top-level 'prefab' keyword");
        }
        skip_ws_and_comments();
        auto prefab_name = parse_string();
        if (!prefab_name) return std::unexpected(prefab_name.error());

        PrefabDocument doc;
        doc.schema_version = 1u;
        doc.name = std::move(*prefab_name);

        skip_ws_and_comments();
        if (!consume('{')) {
            return fail("Expected '{' after prefab name");
        }

        while (true) {
            skip_ws_and_comments();
            if (pos_ >= src_.size()) {
                return fail("Unexpected end of file inside prefab block");
            }
            if (peek() == '}') {
                advance();
                break;
            }
            if (peek() == ',') {
                advance();
                continue;
            }

            auto decl = parse_ident();
            if (!decl) return std::unexpected(decl.error());

            if (*decl == "version") {
                if (auto st = expect_colon(); !st) return std::unexpected(st.error());
                auto v = parse_schema_version();
                if (!v) return std::unexpected(v.error());
                doc.schema_version = *v;
            } else if (*decl == "base") {
                if (auto st = expect_colon(); !st) return std::unexpected(st.error());
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                doc.base_uri = std::move(*v);
            } else if (*decl == "entity") {
                SceneEntity ent;
                if (auto st = parse_entity(ent); !st) return std::unexpected(st.error());
                doc.entities.push_back(std::move(ent));
            } else if (*decl == "prefab_instance") {
                ScenePrefabInstance pi;
                if (auto st = parse_prefab_instance(pi); !st) return std::unexpected(st.error());
                doc.prefab_instances.push_back(std::move(pi));
            } else if (*decl == "override") {
                skip_ws_and_comments();
                (void)consume(':');
                PrefabOverride ov;
                if (auto st = parse_override(ov); !st) return std::unexpected(st.error());
                doc.base_overrides.push_back(std::move(ov));
            } else {
                return fail("Unknown top-level prefab declaration: " + *decl);
            }
        }

        skip_ws_and_comments();
        if (pos_ < src_.size()) {
            return fail("Unexpected trailing tokens after prefab block");
        }
        return doc;
    }

private:
    char peek(size_t offset = 0) const noexcept {
        return (pos_ + offset < src_.size()) ? src_[pos_ + offset] : '\0';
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

    bool consume(char expected) noexcept {
        if (peek() == expected) {
            advance();
            return true;
        }
        return false;
    }

    void skip_ws_and_comments() noexcept {
        while (pos_ < src_.size()) {
            const char c = peek();
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                advance();
            } else if (c == '#') {
                while (pos_ < src_.size() && peek() != '\n') advance();
            } else if (c == '/' && peek(1) == '/') {
                while (pos_ < src_.size() && peek() != '\n') advance();
            } else if (c == '/' && peek(1) == '*') {
                advance();
                advance();
                while (pos_ < src_.size() && !(peek() == '*' && peek(1) == '/')) {
                    advance();
                }
                if (peek() == '*' && peek(1) == '/') {
                    advance();
                    advance();
                }
            } else {
                break;
            }
        }
    }

    std::unexpected<Error> fail(std::string_view msg) const {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format("stscene parse error at line {}, col {}: {}", line_, col_, msg)));
    }

    Result<std::string> parse_ident() {
        skip_ws_and_comments();
        if (pos_ >= src_.size()) {
            return fail("Expected identifier");
        }
        const char first = peek();
        if (!std::isalpha(static_cast<unsigned char>(first)) && first != '_') {
            return fail("Expected identifier");
        }
        std::string out;
        while (pos_ < src_.size()) {
            const char c = peek();
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
                out.push_back(advance());
            } else {
                break;
            }
        }
        return out;
    }

    Result<std::string> parse_string() {
        skip_ws_and_comments();
        if (peek() != '"') {
            return fail("Expected quoted string");
        }
        advance();
        std::string out;
        while (pos_ < src_.size()) {
            const char c = advance();
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return fail("Unterminated escape in string");
                }
                const char esc = advance();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return fail("Unterminated string literal");
    }

    Result<std::string> parse_string_or_ident() {
        skip_ws_and_comments();
        if (peek() == '"') {
            return parse_string();
        }
        return parse_ident();
    }

    Result<double> parse_number() {
        skip_ws_and_comments();
        const size_t start = pos_;
        if (peek() == '-' || peek() == '+') {
            advance();
        }
        bool any_digit = false;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(peek()))) {
            advance();
            any_digit = true;
        }
        if (peek() == '.') {
            advance();
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(peek()))) {
                advance();
                any_digit = true;
            }
        }
        if (any_digit && (peek() == 'e' || peek() == 'E')) {
            advance();
            if (peek() == '+' || peek() == '-') advance();
            bool exp_digit = false;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(peek()))) {
                advance();
                exp_digit = true;
            }
            if (!exp_digit) return fail("Invalid exponent in number");
        }
        if (!any_digit) {
            return fail("Expected numeric literal");
        }
        double val = 0.0;
        const char* first = src_.data() + start;
        const char* last = src_.data() + pos_;
        auto [ptr, ec] = stratum::core::from_chars_fp(first, last, val);
        if (ec != std::errc{} || ptr != last || !std::isfinite(val)) {
            return fail("Malformed numeric literal");
        }
        return val;
    }

    Result<float> parse_float() {
        auto d = parse_number();
        if (!d) return std::unexpected(d.error());
        const float f = static_cast<float>(*d);
        if (!std::isfinite(f)) {
            return fail("Float literal out of finite range");
        }
        return f;
    }

    Result<uint32_t> parse_u32() {
        skip_ws_and_comments();
        if (pos_ + 2 <= src_.size() && src_[pos_] == '0' &&
            (src_[pos_ + 1] == 'x' || src_[pos_ + 1] == 'X')) {
            pos_ += 2;
            col_ += 2;
            const size_t start = pos_;
            while (pos_ < src_.size() && std::isxdigit(static_cast<unsigned char>(peek()))) {
                advance();
            }
            if (pos_ == start) {
                return fail("Expected hex digits after 0x");
            }
            uint32_t val = 0;
            const char* first = src_.data() + start;
            const char* last = src_.data() + pos_;
            auto [ptr, ec] = std::from_chars(first, last, val, 16);
            if (ec != std::errc{} || ptr != last) {
                return fail("Invalid uint32 hex literal");
            }
            return val;
        }
        auto d = parse_number();
        if (!d) return std::unexpected(d.error());
        const double rounded = std::round(*d);
        if (*d < 0.0 || std::abs(*d - rounded) > 1e-6 || rounded > 4294967295.0) {
            return fail("Expected uint32 integer literal");
        }
        return static_cast<uint32_t>(rounded);
    }

    Result<bool> parse_bool() {
        auto id = parse_ident();
        if (!id) return std::unexpected(id.error());
        if (*id == "true") return true;
        if (*id == "false") return false;
        return fail("Expected 'true' or 'false'");
    }

    Result<std::vector<float>> parse_float_array(size_t min_len, size_t max_len) {
        skip_ws_and_comments();
        if (!consume('[')) {
            return fail("Expected '['");
        }
        std::vector<float> vals;
        skip_ws_and_comments();
        if (consume(']')) {
            if (vals.size() < min_len) {
                return fail("Array has fewer elements than expected");
            }
            return vals;
        }
        while (true) {
            auto f = parse_float();
            if (!f) return std::unexpected(f.error());
            vals.push_back(*f);
            skip_ws_and_comments();
            if (consume(']')) {
                break;
            }
            if (!consume(',')) {
                return fail("Expected ',' or ']' in array");
            }
        }
        if (vals.size() < min_len || vals.size() > max_len) {
            return fail("Unexpected array element count");
        }
        return vals;
    }

    Result<Float2> parse_float2() {
        auto arr = parse_float_array(2, 2);
        if (!arr) return std::unexpected(arr.error());
        return Float2{(*arr)[0], (*arr)[1]};
    }

    Result<Float3> parse_float3() {
        auto arr = parse_float_array(3, 3);
        if (!arr) return std::unexpected(arr.error());
        return Float3{(*arr)[0], (*arr)[1], (*arr)[2]};
    }

    Result<Float4> parse_color4() {
        auto arr = parse_float_array(3, 4);
        if (!arr) return std::unexpected(arr.error());
        return Float4{(*arr)[0], (*arr)[1], (*arr)[2], arr->size() == 4 ? (*arr)[3] : 1.0f};
    }

    Status expect_colon() {
        skip_ws_and_comments();
        if (!consume(':')) {
            return fail("Expected ':' after field key");
        }
        return {};
    }

    template <typename FieldFn>
    Status parse_block(FieldFn&& on_field) {
        skip_ws_and_comments();
        if (!consume('{')) {
            return fail("Expected '{'");
        }
        while (true) {
            skip_ws_and_comments();
            if (pos_ >= src_.size()) {
                return fail("Unexpected end of file inside '{...}' block");
            }
            if (consume('}')) {
                return {};
            }
            if (consume(',')) {
                continue;
            }
            auto key = parse_ident();
            if (!key) return std::unexpected(key.error());
            if (auto st = expect_colon(); !st) return st;
            if (auto st = on_field(*key); !st) return st;
            skip_ws_and_comments();
            consume(',');
        }
    }

    Status parse_settings(SceneSettings& settings) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "gravity") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                settings.gravity = *v;
            } else if (key == "ambient") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                settings.ambient = *v;
            } else if (key == "sky_hdr" || key == "sky_hdr_uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                settings.sky_hdr = std::move(*v);
            } else if (key == "ibl_intensity") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                settings.ibl_intensity = *v;
            } else if (key == "fog_density") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                settings.fog_density = *v;
            } else if (key == "fog_height_falloff") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                settings.fog_height_falloff = *v;
            } else if (key == "fog_start") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                settings.fog_start = *v;
            } else if (key == "fog_color") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                settings.fog_color = *v;
            } else if (key == "intro_sequence" || key == "intro_sequence_uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                settings.intro_sequence = std::move(*v);
            } else {
                return fail("Unknown settings field: " + key);
            }
            return {};
        });
    }

    Status parse_camera(SceneCamera& cam) {
        skip_ws_and_comments();
        auto name = parse_string();
        if (!name) return std::unexpected(name.error());
        cam.name = std::move(*name);
        return parse_block([&](const std::string& key) -> Status {
            if (key == "pos") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                cam.pos = *v;
            } else if (key == "look_at") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                cam.look_at = *v;
            } else if (key == "fov") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cam.fov = *v;
            } else if (key == "near") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cam.near_z = *v;
            } else if (key == "far") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cam.far_z = *v;
            } else if (key == "primary") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                cam.primary = *v;
            } else {
                return fail("Unknown camera field: " + key);
            }
            return {};
        });
    }

    Status parse_light(SceneLight& light) {
        skip_ws_and_comments();
        auto name = parse_string();
        if (!name) return std::unexpected(name.error());
        light.name = std::move(*name);
        bool explicit_cast_shadows = false;
        Status st = parse_block([&](const std::string& key) -> Status {
            if (key == "type") {
                auto v = parse_string_or_ident();
                if (!v) return std::unexpected(v.error());
                light.type = std::move(*v);
            } else if (key == "dir") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.dir = *v;
            } else if (key == "pos") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.pos = *v;
            } else if (key == "color") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.color = *v;
            } else if (key == "intensity") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                light.intensity = *v;
            } else if (key == "range") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                light.range = *v;
            } else if (key == "inner_cone") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                light.inner_cone_deg = *v;
            } else if (key == "outer_cone") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                light.outer_cone_deg = *v;
            } else if (key == "size") {
                auto v = parse_float2();
                if (!v) return std::unexpected(v.error());
                light.size = *v;
            } else if (key == "right") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.right = *v;
            } else if (key == "up") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.up = *v;
            } else if (key == "cast_shadows") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                light.cast_shadows = *v;
                explicit_cast_shadows = true;
            } else {
                return fail("Unknown light field: " + key);
            }
            return {};
        });
        if (!st) return st;
        if (!explicit_cast_shadows) {
            light.cast_shadows = (light.type == "directional");
        }
        return {};
    }

    Status parse_material(SceneMaterial& mat) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "albedo") {
                auto v = parse_color4();
                if (!v) return std::unexpected(v.error());
                mat.albedo = *v;
            } else if (key == "roughness") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.roughness = *v;
            } else if (key == "metallic") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.metallic = *v;
            } else if (key == "emissive") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.emissive = *v;
            } else if (key == "emissive_color") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                mat.emissive_color = *v;
            } else if (key == "flags") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                mat.flags = static_cast<uint32_t>(*v);
            } else if (key == "albedo_tex") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                mat.albedo_tex = std::move(*v);
            } else if (key == "normal_tex") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                mat.normal_tex = std::move(*v);
            } else if (key == "orm_tex") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                mat.orm_tex = std::move(*v);
            } else if (key == "emissive_tex") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                mat.emissive_tex = std::move(*v);
            } else if (key == "virtual_tex") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                mat.virtual_tex = std::move(*v);
            } else if (key == "clearcoat") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.clearcoat = *v;
            } else if (key == "clearcoat_roughness") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.clearcoat_roughness = *v;
            } else if (key == "sheen") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.sheen = *v;
            } else if (key == "sheen_color") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                mat.sheen_color = *v;
            } else if (key == "subsurface") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.subsurface = *v;
            } else if (key == "subsurface_color") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                mat.subsurface_color = *v;
            } else if (key == "alpha_mode") {
                skip_ws_and_comments();
                if (peek() >= '0' && peek() <= '9') {
                    auto v = parse_u32();
                    if (!v || *v > 2u) return fail("alpha_mode must be opaque|mask|blend or 0..2");
                    mat.alpha_mode = static_cast<uint8_t>(*v);
                } else {
                    auto v = parse_string_or_ident();
                    if (!v) return std::unexpected(v.error());
                    if (*v == "opaque" || *v == "OPAQUE") mat.alpha_mode = 0u;
                    else if (*v == "mask" || *v == "MASK") mat.alpha_mode = 1u;
                    else if (*v == "blend" || *v == "BLEND") mat.alpha_mode = 2u;
                    else return fail("Unknown alpha_mode: " + *v);
                }
            } else if (key == "alpha_cutoff") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                mat.alpha_cutoff = *v;
            } else {
                return fail("Unknown material field: " + key);
            }
            return {};
        });
    }

    Status parse_skeleton(SceneSkeleton& sk) {
        skip_ws_and_comments();
        if (peek() == '"') {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            sk.uri = std::move(*v);
            return {};
        }
        return parse_block([&](const std::string& key) -> Status {
            if (key == "uri" || key == "path") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                sk.uri = std::move(*v);
            } else if (key == "anim_graph") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                sk.anim_graph_uri = std::move(*v);
            } else if (key == "clip") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                sk.clip = static_cast<uint32_t>(std::max(0.0, *v));
            } else if (key == "speed") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                sk.speed = *v;
            } else if (key == "playing") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                sk.playing = *v;
            } else if (key == "looping") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                sk.looping = *v;
            } else {
                return fail("Unknown skeleton field: " + key);
            }
            return {};
        });
    }

    Status parse_audio(SceneAudio& au) {
        skip_ws_and_comments();
        if (peek() == '"') {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            au.uri = std::move(*v);
            return {};
        }
        return parse_block([&](const std::string& key) -> Status {
            if (key == "uri" || key == "clip" || key == "path") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                au.uri = std::move(*v);
            } else if (key == "volume") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                au.volume = *v;
            } else if (key == "pitch") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                au.pitch = *v;
            } else if (key == "min_distance") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                au.min_distance = *v;
            } else if (key == "max_distance") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                au.max_distance = *v;
            } else if (key == "looping") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                au.looping = *v;
            } else if (key == "spatial") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                au.spatial = *v;
            } else if (key == "playing") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                au.playing = *v;
            } else if (key == "streamed") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                au.streamed = *v;
            } else {
                return fail("Unknown audio field: " + key);
            }
            return {};
        });
    }

    Status parse_script(SceneScript& sc) {
        skip_ws_and_comments();
        if (peek() == '"') {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            sc.uri = std::move(*v);
            return {};
        }
        return parse_block([&](const std::string& key) -> Status {
            if (key == "uri" || key == "path" || key == "module") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                sc.uri = std::move(*v);
                if (key == "module" && sc.kind.empty()) {
                    sc.kind = "module";
                }
            } else if (key == "kind" || key == "type") {
                auto v = parse_string_or_ident();
                if (!v) return std::unexpected(v.error());
                sc.kind = std::move(*v);
            } else if (key == "enabled") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                sc.enabled = *v;
            } else {
                return fail("Unknown script field: " + key);
            }
            return {};
        });
    }

    Status parse_network(SceneNetwork& net) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "net_id") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                net.net_id = static_cast<uint32_t>(std::max(0.0, *v));
            } else if (key == "owner_client_id") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                net.owner_client_id = static_cast<uint32_t>(std::max(0.0, *v));
            } else if (key == "interest_radius") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                net.interest_radius = *v;
            } else if (key == "authority") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                net.authority = static_cast<uint8_t>(std::clamp(*v, 0.0, 255.0));
            } else if (key == "replicated") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                net.replicated = *v;
            } else {
                return fail("Unknown network field: " + key);
            }
            return {};
        });
    }

    Status parse_physics(ScenePhysics& phys) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "body") {
                auto s = parse_string_or_ident();
                if (!s) return std::unexpected(s.error());
                auto bt = body_type_from_string(*s);
                if (!bt) return std::unexpected(bt.error());
                phys.body = *bt;
            } else if (key == "shape") {
                auto s = parse_string_or_ident();
                if (!s) return std::unexpected(s.error());
                auto st = shape_type_from_string(*s);
                if (!st) return std::unexpected(st.error());
                phys.shape = *st;
            } else if (key == "mass") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.mass = *v;
            } else if (key == "restitution") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.restitution = *v;
            } else if (key == "friction") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.friction = *v;
            } else if (key == "linear_damping") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.linear_damping = *v;
            } else if (key == "angular_damping") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.angular_damping = *v;
            } else if (key == "half_extents") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                phys.half_extents = *v;
            } else if (key == "radius") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.radius = *v;
            } else if (key == "half_height") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.half_height = *v;
            } else if (key == "plane_normal") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                phys.plane_normal = *v;
            } else if (key == "plane_offset") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                phys.plane_offset = *v;
            } else if (key == "collision_layer") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                phys.collision_layer = *v;
            } else if (key == "collision_mask") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                phys.collision_mask = *v;
            } else if (key == "is_trigger") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                phys.is_trigger = *v;
            } else if (key == "enable_ccd") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                phys.enable_ccd = *v;
            } else {
                return fail("Unknown physics field: " + key);
            }
            return {};
        });
    }

    Status parse_character_controller(SceneCharacterController& cc) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "radius") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cc.radius = *v;
            } else if (key == "half_height") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cc.half_height = *v;
            } else if (key == "max_slope_deg") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cc.max_slope_deg = *v;
            } else if (key == "step_height") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cc.step_height = *v;
            } else if (key == "skin_width") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                cc.skin_width = *v;
            } else if (key == "collision_layer") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                cc.collision_layer = *v;
            } else if (key == "collision_mask") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                cc.collision_mask = *v;
            } else {
                return fail("Unknown character_controller field: " + key);
            }
            return {};
        });
    }

    Status parse_nav_agent(SceneNavAgent& na) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "radius") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                na.radius = *v;
            } else if (key == "height") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                na.height = *v;
            } else if (key == "max_speed") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                na.max_speed = *v;
            } else if (key == "max_acceleration") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                na.max_acceleration = *v;
            } else if (key == "target") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                na.target = *v;
                na.has_target = true;
            } else if (key == "has_target") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                na.has_target = *v;
            } else if (key == "enabled") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                na.enabled = *v;
            } else {
                return fail("Unknown nav_agent field: " + key);
            }
            return {};
        });
    }

    Status parse_ai_agent(SceneAiAgent& ai) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "behavior_tree") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                ai.behavior_tree_uri = std::move(*v);
            } else if (key == "sight_range") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                ai.sight_range = *v;
            } else if (key == "fov_deg") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                ai.fov_deg = *v;
            } else if (key == "eye_height") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                ai.eye_height = *v;
            } else if (key == "hearing_range") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                ai.hearing_range = *v;
            } else if (key == "hearing_threshold") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                ai.hearing_threshold = *v;
            } else if (key == "memory_duration") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                ai.memory_duration_sec = *v;
            } else if (key == "los_mask") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                ai.los_collision_mask = *v;
            } else if (key == "team") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                ai.team_id = *v;
            } else if (key == "patrol_a") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                ai.patrol_a = *v;
                ai.has_patrol = true;
            } else if (key == "patrol_b") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                ai.patrol_b = *v;
                ai.has_patrol = true;
            } else if (key == "has_patrol") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                ai.has_patrol = *v;
            } else if (key == "enabled") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                ai.enabled = *v;
            } else {
                return fail("Unknown ai_agent field: " + key);
            }
            return {};
        });
    }

    Status parse_cloth(SceneCloth& cl) {
        bool has_bottom_width = false;
        Status st = parse_block([&](const std::string& key) -> Status {
            if (key == "cols") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); cl.cols = *v; }
            else if (key == "rows") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); cl.rows = *v; }
            else if (key == "width") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.width = *v; }
            else if (key == "height") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.height = *v; }
            else if (key == "bottom_width") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.bottom_width = *v; has_bottom_width = true; }
            else if (key == "pin_mode") {
                std::string s;
                if (peek() == '"') { auto sv = parse_string(); if (!sv) return std::unexpected(sv.error()); s = std::move(*sv); }
                else { auto iv = parse_ident(); if (!iv) return std::unexpected(iv.error()); s = std::move(*iv); }
                auto pm = cloth_pin_mode_from_string(s);
                if (!pm) return std::unexpected(pm.error());
                cl.pin_mode = *pm;
            }
            else if (key == "stretch_compliance") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.stretch_compliance = *v; }
            else if (key == "shear_compliance") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.shear_compliance = *v; }
            else if (key == "bend_compliance") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.bend_compliance = *v; }
            else if (key == "tether_max_stretch") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.tether_max_stretch = *v; }
            else if (key == "damping") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.damping = *v; }
            else if (key == "drag_coeff") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.drag_coeff = *v; }
            else if (key == "lift_coeff") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.lift_coeff = *v; }
            else if (key == "wind_velocity") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); cl.wind_velocity = *v; }
            else if (key == "wind_turbulence") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.wind_turbulence = *v; }
            else if (key == "gravity_scale") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.gravity_scale = *v; }
            else if (key == "friction") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.friction = *v; }
            else if (key == "half_thickness") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.half_thickness = *v; }
            else if (key == "substeps") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); cl.substeps = *v; }
            else if (key == "solver_iterations") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); cl.solver_iterations = *v; }
            else if (key == "enable_self_collision") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.enable_self_collision = *v; }
            else if (key == "self_collision_thickness") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.self_collision_thickness = *v; }
            else if (key == "enable_tearing") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.enable_tearing = *v; }
            else if (key == "tear_strain_threshold") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.tear_strain_threshold = *v; }
            else if (key == "skeleton_entity") { auto v = parse_string(); if (!v) return std::unexpected(v.error()); cl.skeleton_entity = std::move(*v); }
            else if (key == "attach_bone") { auto v = parse_string(); if (!v) return std::unexpected(v.error()); cl.attach_bone = std::move(*v); }
            else if (key == "attach_offset") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); cl.attach_offset = *v; }
            else if (key == "collide_with_physics_world") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.collide_with_physics_world = *v; }
            else if (key == "collide_with_ground") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.collide_with_ground = *v; }
            else if (key == "ground_y") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.ground_y = *v; }
            else if (key == "has_body_capsule") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.has_body_capsule = *v; }
            else if (key == "capsule_entity") { auto v = parse_string(); if (!v) return std::unexpected(v.error()); cl.capsule_entity = std::move(*v); }
            else if (key == "capsule_a") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); cl.capsule_a = *v; cl.has_body_capsule = true; }
            else if (key == "capsule_b") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); cl.capsule_b = *v; cl.has_body_capsule = true; }
            else if (key == "capsule_radius") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); cl.capsule_radius = *v; }
            else if (key == "use_gpu_compute") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.use_gpu_compute = *v; }
            else if (key == "visible") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.visible = *v; }
            else if (key == "cast_shadows") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.cast_shadows = *v; }
            else if (key == "enabled") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); cl.enabled = *v; }
            else { return fail("Unknown cloth field: " + key); }
            return {};
        });
        if (st && !has_bottom_width) {
            cl.bottom_width = cl.width;
        }
        return st;
    }

    Status parse_hair(SceneHair& hr) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "guide_strand_count") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.guide_strand_count = *v; }
            else if (key == "points_per_strand") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.points_per_strand = *v; }
            else if (key == "child_strands_per_guide") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.child_strands_per_guide = *v; }
            else if (key == "spline_subdivisions") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.spline_subdivisions = *v; }
            else if (key == "strand_length") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.strand_length = *v; }
            else if (key == "root_width") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.root_width = *v; }
            else if (key == "tip_width") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.tip_width = *v; }
            else if (key == "scalp_radius") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.scalp_radius = *v; }
            else if (key == "clump_radius") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.clump_radius = *v; }
            else if (key == "frizz_amplitude") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.frizz_amplitude = *v; }
            else if (key == "stretch_compliance") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.stretch_compliance = *v; }
            else if (key == "bend_compliance") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.bend_compliance = *v; }
            else if (key == "lra_max_stretch") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.lra_max_stretch = *v; }
            else if (key == "damping") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.damping = *v; }
            else if (key == "friction") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.friction = *v; }
            else if (key == "wind_velocity") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.wind_velocity = *v; }
            else if (key == "wind_turbulence") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.wind_turbulence = *v; }
            else if (key == "gravity_scale") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.gravity_scale = *v; }
            else if (key == "substeps") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.substeps = *v; }
            else if (key == "solver_iterations") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.solver_iterations = *v; }
            else if (key == "seed") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); hr.seed = *v; }
            else if (key == "root_color") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.root_color = *v; }
            else if (key == "tip_color") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.tip_color = *v; }
            else if (key == "roughness") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.roughness = *v; }
            else if (key == "azimuthal_roughness") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.azimuthal_roughness = *v; }
            else if (key == "shift_deg") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.shift_deg = *v; }
            else if (key == "specular_intensity") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.specular_intensity = *v; }
            else if (key == "secondary_specular_intensity") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.secondary_specular_intensity = *v; }
            else if (key == "transmission_intensity") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.transmission_intensity = *v; }
            else if (key == "root_ao") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.root_ao = *v; }
            else if (key == "skeleton_entity") { auto v = parse_string(); if (!v) return std::unexpected(v.error()); hr.skeleton_entity = std::move(*v); }
            else if (key == "scalp_bone") { auto v = parse_string(); if (!v) return std::unexpected(v.error()); hr.scalp_bone = std::move(*v); }
            else if (key == "scalp_offset") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.scalp_offset = *v; }
            else if (key == "has_head_capsule") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); hr.has_head_capsule = *v; }
            else if (key == "head_capsule_a") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.head_capsule_a = *v; }
            else if (key == "head_capsule_b") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.head_capsule_b = *v; }
            else if (key == "head_capsule_radius") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.head_capsule_radius = *v; }
            else if (key == "has_shoulder_capsule") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); hr.has_shoulder_capsule = *v; }
            else if (key == "shoulder_capsule_a") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.shoulder_capsule_a = *v; hr.has_shoulder_capsule = true; }
            else if (key == "shoulder_capsule_b") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); hr.shoulder_capsule_b = *v; hr.has_shoulder_capsule = true; }
            else if (key == "shoulder_capsule_radius") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); hr.shoulder_capsule_radius = *v; }
            else if (key == "use_gpu_compute") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); hr.use_gpu_compute = *v; }
            else if (key == "visible") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); hr.visible = *v; }
            else if (key == "cast_shadows") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); hr.cast_shadows = *v; }
            else if (key == "enabled") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); hr.enabled = *v; }
            else { return fail("Unknown hair field: " + key); }
            return {};
        });
    }

    Status parse_atmosphere(SceneAtmosphere& at) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "planet_radius_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.planet_radius_km = *v; }
            else if (key == "atmosphere_height_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.atmosphere_height_km = *v; }
            else if (key == "rayleigh_scattering_km") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); at.rayleigh_scattering_km = *v; }
            else if (key == "rayleigh_scale_height_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.rayleigh_scale_height_km = *v; }
            else if (key == "mie_scattering_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.mie_scattering_km = *v; }
            else if (key == "mie_absorption_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.mie_absorption_km = *v; }
            else if (key == "mie_scale_height_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.mie_scale_height_km = *v; }
            else if (key == "mie_anisotropy") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.mie_anisotropy = *v; }
            else if (key == "ozone_absorption_km") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); at.ozone_absorption_km = *v; }
            else if (key == "ozone_center_altitude_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.ozone_center_altitude_km = *v; }
            else if (key == "ozone_half_width_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.ozone_half_width_km = *v; }
            else if (key == "ground_albedo") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); at.ground_albedo = *v; }
            else if (key == "sun_angular_radius_deg") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.sun_angular_radius_deg = *v; }
            else if (key == "sun_illuminance") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.sun_illuminance = *v; }
            else if (key == "aerial_perspective_strength") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.aerial_perspective_strength = *v; }
            else if (key == "multi_scattering_factor") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.multi_scattering_factor = *v; }
            else if (key == "aerial_max_distance_km") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.aerial_max_distance_km = *v; }
            else if (key == "sun_elevation_deg") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.sun_elevation_deg = *v; }
            else if (key == "sun_azimuth_deg") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); at.sun_azimuth_deg = *v; }
            else if (key == "drive_directional_sun") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); at.drive_directional_sun = *v; }
            else if (key == "enabled") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); at.enabled = *v; }
            else { return fail("Unknown atmosphere field: " + key); }
            return {};
        });
    }

    Status parse_volumetric_clouds(SceneVolumetricClouds& vc) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "altitude_bottom_m") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.altitude_bottom_m = *v; }
            else if (key == "altitude_top_m") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.altitude_top_m = *v; }
            else if (key == "coverage") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.coverage = *v; }
            else if (key == "density") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.density = *v; }
            else if (key == "silver_lining_g0") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.silver_lining_g0 = *v; }
            else if (key == "silver_lining_g1") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.silver_lining_g1 = *v; }
            else if (key == "phase_blend") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.phase_blend = *v; }
            else if (key == "powder_strength") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.powder_strength = *v; }
            else if (key == "multi_scatter_atten") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.multi_scatter_atten = *v; }
            else if (key == "multi_scatter_contrib") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.multi_scatter_contrib = *v; }
            else if (key == "multi_scatter_eccen") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.multi_scatter_eccen = *v; }
            else if (key == "wind_velocity") { auto v = parse_float3(); if (!v) return std::unexpected(v.error()); vc.wind_velocity = *v; }
            else if (key == "shadow_strength") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.shadow_strength = *v; }
            else if (key == "shape_scale") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.shape_scale = *v; }
            else if (key == "detail_scale") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.detail_scale = *v; }
            else if (key == "weather_scale") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.weather_scale = *v; }
            else if (key == "temporal_blend") { auto v = parse_float(); if (!v) return std::unexpected(v.error()); vc.temporal_blend = *v; }
            else if (key == "noise_seed") { auto v = parse_u32(); if (!v) return std::unexpected(v.error()); vc.noise_seed = *v; }
            else if (key == "enabled") { auto v = parse_bool(); if (!v) return std::unexpected(v.error()); vc.enabled = *v; }
            else { return fail("Unknown volumetric_clouds field: " + key); }
            return {};
        });
    }

    Status parse_nav_obstacle(SceneNavObstacle& no) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "shape") {
                std::string s;
                if (peek() == '"') {
                    auto r = parse_string();
                    if (!r) return std::unexpected(r.error());
                    s = std::move(*r);
                } else {
                    auto r = parse_ident();
                    if (!r) return std::unexpected(r.error());
                    s = std::move(*r);
                }
                if (s == "box") no.shape = 0u;
                else if (s == "cylinder") no.shape = 1u;
                else return fail("Invalid nav_obstacle.shape (expected box|cylinder): " + s);
            } else if (key == "half_extents") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                no.half_extents = *v;
            } else if (key == "radius") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                no.radius = *v;
            } else if (key == "height") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                no.height = *v;
            } else if (key == "carve") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                no.carve = *v;
            } else {
                return fail("Unknown nav_obstacle field: " + key);
            }
            return {};
        });
    }

    Status parse_particle_emitter(SceneParticleEmitter& pe) {
        bool explicit_color_times = false;
        bool explicit_size_times = false;
        uint32_t color_times_count = 0u;
        uint32_t size_times_count = 0u;
        Status st = parse_block([&](const std::string& key) -> Status {
            if (key == "seed") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                pe.seed = *v;
            } else if (key == "max_particles") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                pe.max_particles = *v;
            } else if (key == "spawn_rate" || key == "rate") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.spawn_rate = *v;
            } else if (key == "burst_count" || key == "burst") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                pe.burst_count = *v;
            } else if (key == "burst_interval") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.burst_interval = *v;
            } else if (key == "lifetime_min") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.lifetime_min = *v;
            } else if (key == "lifetime_max") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.lifetime_max = *v;
            } else if (key == "shape") {
                auto s = parse_string_or_ident();
                if (!s) return std::unexpected(s.error());
                auto sh = particle_shape_from_string(*s);
                if (!sh) return std::unexpected(sh.error());
                pe.shape = *sh;
            } else if (key == "shape_radius") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.shape_radius = *v;
            } else if (key == "cone_angle_deg" || key == "cone_angle") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.cone_angle_deg = *v;
            } else if (key == "box_extents") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                pe.box_extents = *v;
            } else if (key == "emit_direction" || key == "direction") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                pe.emit_direction = *v;
            } else if (key == "speed_min") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.speed_min = *v;
            } else if (key == "speed_max") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.speed_max = *v;
            } else if (key == "spread_deg" || key == "spread") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.spread_deg = *v;
            } else if (key == "gravity_scale") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.gravity_scale = *v;
            } else if (key == "drag") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.drag = *v;
            } else if (key == "angular_vel_min") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.angular_vel_min = *v;
            } else if (key == "angular_vel_max") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.angular_vel_max = *v;
            } else if (key == "space") {
                auto s = parse_string_or_ident();
                if (!s) return std::unexpected(s.error());
                auto sp = particle_space_from_string(*s);
                if (!sp) return std::unexpected(sp.error());
                pe.space = *sp;
            } else if (key == "blend_mode") {
                auto s = parse_string_or_ident();
                if (!s) return std::unexpected(s.error());
                auto bm = particle_blend_from_string(*s);
                if (!bm) return std::unexpected(bm.error());
                pe.blend_mode = *bm;
            } else if (key == "soft_fade_dist") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.soft_fade_dist = *v;
            } else if (key == "color_curve") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for particle_emitter.color_curve");
                uint32_t cnt = 0u;
                while (true) {
                    skip_ws_and_comments();
                    if (consume(']')) break;
                    if (consume(',')) continue;
                    auto c = parse_color4();
                    if (!c) return std::unexpected(c.error());
                    if (cnt < 4u) pe.color_keys[cnt] = *c;
                    ++cnt;
                }
                if (cnt == 0u || cnt > 4u) return fail("particle_emitter.color_curve must have 1..4 color keys");
                pe.color_key_count = cnt;
            } else if (key == "color_times") {
                auto arr = parse_float_array(1, 4);
                if (!arr) return std::unexpected(arr.error());
                for (size_t i = 0; i < arr->size(); ++i) pe.color_times[i] = (*arr)[i];
                color_times_count = static_cast<uint32_t>(arr->size());
                explicit_color_times = true;
            } else if (key == "size_curve") {
                auto arr = parse_float_array(1, 4);
                if (!arr) return std::unexpected(arr.error());
                for (size_t i = 0; i < arr->size(); ++i) pe.size_keys[i] = (*arr)[i];
                pe.size_key_count = static_cast<uint32_t>(arr->size());
            } else if (key == "size_times") {
                auto arr = parse_float_array(1, 4);
                if (!arr) return std::unexpected(arr.error());
                for (size_t i = 0; i < arr->size(); ++i) pe.size_times[i] = (*arr)[i];
                size_times_count = static_cast<uint32_t>(arr->size());
                explicit_size_times = true;
            } else if (key == "sub_emitter_trigger") {
                auto s = parse_string_or_ident();
                if (!s) return std::unexpected(s.error());
                auto tr = sub_trigger_from_string(*s);
                if (!tr) return std::unexpected(tr.error());
                pe.sub_emitter_trigger = *tr;
            } else if (key == "sub_emitter_count") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_count = *v;
            } else if (key == "sub_emitter_speed_min") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_speed_min = *v;
            } else if (key == "sub_emitter_speed_max") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_speed_max = *v;
            } else if (key == "sub_emitter_lifetime_min") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_lifetime_min = *v;
            } else if (key == "sub_emitter_lifetime_max") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_lifetime_max = *v;
            } else if (key == "sub_emitter_size_start") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_size_start = *v;
            } else if (key == "sub_emitter_size_end") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_size_end = *v;
            } else if (key == "sub_emitter_color_start") {
                auto v = parse_color4();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_color_start = *v;
            } else if (key == "sub_emitter_color_end") {
                auto v = parse_color4();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_color_end = *v;
            } else if (key == "sub_emitter_gravity_scale") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_gravity_scale = *v;
            } else if (key == "sub_emitter_drag") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_drag = *v;
            } else if (key == "sub_emitter_target") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                pe.sub_emitter_target = std::move(*v);
            } else if (key == "ribbon_enabled" || key == "ribbon_trail") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_enabled = *v;
            } else if (key == "ribbon_max_points") {
                auto v = parse_u32();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_max_points = *v;
            } else if (key == "ribbon_lifetime") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_lifetime = *v;
            } else if (key == "ribbon_min_dist") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_min_dist = *v;
            } else if (key == "ribbon_width_start") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_width_start = *v;
            } else if (key == "ribbon_width_end") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_width_end = *v;
            } else if (key == "ribbon_color_start") {
                auto v = parse_color4();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_color_start = *v;
            } else if (key == "ribbon_color_end") {
                auto v = parse_color4();
                if (!v) return std::unexpected(v.error());
                pe.ribbon_color_end = *v;
            } else if (key == "texture_uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                pe.texture_uri = std::move(*v);
            } else if (key == "vfx_uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                pe.vfx_uri = std::move(*v);
            } else if (key == "looping") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                pe.looping = *v;
            } else if (key == "enabled") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                pe.enabled = *v;
            } else if (key == "use_gpu_compute") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                pe.use_gpu_compute = *v;
            } else {
                return fail("Unknown particle_emitter field: " + key);
            }
            return {};
        });
        if (!st) return st;
        if (explicit_color_times && color_times_count != pe.color_key_count) {
            return fail("particle_emitter.color_times length must match color_curve length");
        }
        if (explicit_size_times && size_times_count != pe.size_key_count) {
            return fail("particle_emitter.size_times length must match size_curve length");
        }
        if (!explicit_color_times) {
            if (pe.color_key_count == 1u) {
                pe.color_times[0] = 0.0f;
            } else if (pe.color_key_count >= 2u) {
                for (uint32_t i = 0u; i < pe.color_key_count; ++i) {
                    pe.color_times[i] = static_cast<float>(i) / static_cast<float>(pe.color_key_count - 1u);
                }
            }
        }
        if (!explicit_size_times) {
            if (pe.size_key_count == 1u) {
                pe.size_times[0] = 0.0f;
            } else if (pe.size_key_count >= 2u) {
                for (uint32_t i = 0u; i < pe.size_key_count; ++i) {
                    pe.size_times[i] = static_cast<float>(i) / static_cast<float>(pe.size_key_count - 1u);
                }
            }
        }
        return {};
    }

    Status parse_terrain(SceneTerrain& t) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "heightmap_uri" || key == "heightmap") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                t.heightmap_uri = std::move(*v);
            } else if (key == "width") {
                auto v = parse_number();
                if (!v || *v < 2.0 || *v > 4096.0) return fail("Invalid terrain.width");
                t.width = static_cast<uint32_t>(*v);
            } else if (key == "depth") {
                auto v = parse_number();
                if (!v || *v < 2.0 || *v > 4096.0) return fail("Invalid terrain.depth");
                t.depth = static_cast<uint32_t>(*v);
            } else if (key == "world_size_x") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.world_size_x = static_cast<float>(*v);
            } else if (key == "world_size_z") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.world_size_z = static_cast<float>(*v);
            } else if (key == "height_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.height_scale = static_cast<float>(*v);
            } else if (key == "procedural_seed" || key == "seed") {
                auto v = parse_number();
                if (!v || *v < 0.0) return fail("Invalid terrain.procedural_seed");
                t.procedural_seed = static_cast<uint32_t>(*v);
            } else if (key == "procedural_octaves" || key == "octaves") {
                auto v = parse_number();
                if (!v || *v < 1.0 || *v > 10.0) return fail("Invalid terrain.procedural_octaves");
                t.procedural_octaves = static_cast<uint32_t>(*v);
            } else if (key == "procedural_frequency" || key == "frequency") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.procedural_frequency = static_cast<float>(*v);
            } else if (key == "procedural_lacunarity") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.procedural_lacunarity = static_cast<float>(*v);
            } else if (key == "procedural_gain") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.procedural_gain = static_cast<float>(*v);
            } else if (key == "procedural_ridge" || key == "ridge_weight") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.procedural_ridge = static_cast<float>(*v);
            } else if (key == "flat_center_radius") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.flat_center_radius = static_cast<float>(*v);
            } else if (key == "flat_center_blend") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.flat_center_blend = static_cast<float>(*v);
            } else if (key == "flat_center_height") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.flat_center_height = static_cast<float>(*v);
            } else if (key == "flat_center_xz") {
                auto v = parse_float2();
                if (!v) return std::unexpected(v.error());
                t.flat_center_xz = *v;
            } else if (key == "rock_slope_deg") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.rock_slope_deg = static_cast<float>(*v);
            } else if (key == "snow_height_frac") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.snow_height_frac = static_cast<float>(*v);
            } else if (key == "dirt_height_frac") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.dirt_height_frac = static_cast<float>(*v);
            } else if (key == "layer_albedo") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for terrain.layer_albedo");
                for (uint32_t i = 0u; i < 4u; ++i) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    if (i > 0u) {
                        (void)consume(',');
                        skip_ws_and_comments();
                    }
                    auto c = parse_float3();
                    if (!c) return std::unexpected(c.error());
                    t.layer_albedo[i] = *c;
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                }
                skip_ws_and_comments();
                if (!consume(']')) return fail("Expected ']' for terrain.layer_albedo");
            } else if (key == "layer_roughness") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for terrain.layer_roughness");
                for (uint32_t i = 0u; i < 4u; ++i) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    if (i > 0u) {
                        (void)consume(',');
                        skip_ws_and_comments();
                    }
                    auto n = parse_number();
                    if (!n) return std::unexpected(n.error());
                    t.layer_roughness[i] = static_cast<float>(*n);
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                }
                skip_ws_and_comments();
                if (!consume(']')) return fail("Expected ']' for terrain.layer_roughness");
            } else if (key == "layer_metallic") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for terrain.layer_metallic");
                for (uint32_t i = 0u; i < 4u; ++i) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    if (i > 0u) {
                        (void)consume(',');
                        skip_ws_and_comments();
                    }
                    auto n = parse_number();
                    if (!n) return std::unexpected(n.error());
                    t.layer_metallic[i] = static_cast<float>(*n);
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                }
                skip_ws_and_comments();
                if (!consume(']')) return fail("Expected ']' for terrain.layer_metallic");
            } else if (key == "layer_tiling") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for terrain.layer_tiling");
                for (uint32_t i = 0u; i < 4u; ++i) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    if (i > 0u) {
                        (void)consume(',');
                        skip_ws_and_comments();
                    }
                    auto n = parse_number();
                    if (!n) return std::unexpected(n.error());
                    t.layer_tiling[i] = static_cast<float>(*n);
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                }
                skip_ws_and_comments();
                if (!consume(']')) return fail("Expected ']' for terrain.layer_tiling");
            } else if (key == "layer_albedo_uri") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for terrain.layer_albedo_uri");
                for (uint32_t i = 0u; i < 4u; ++i) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    if (i > 0u) {
                        (void)consume(',');
                        skip_ws_and_comments();
                    }
                    auto s = parse_string();
                    if (!s) return std::unexpected(s.error());
                    t.layer_albedo_uri[i] = std::move(*s);
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                }
                skip_ws_and_comments();
                if (!consume(']')) return fail("Expected ']' for terrain.layer_albedo_uri");
            } else if (key == "lod_max_depth") {
                auto v = parse_number();
                if (!v || *v < 1.0 || *v > 6.0) return fail("Invalid terrain.lod_max_depth");
                t.lod_max_depth = static_cast<uint32_t>(*v);
            } else if (key == "leaf_grid_cells") {
                auto v = parse_number();
                if (!v || *v < 4.0 || *v > 256.0) return fail("Invalid terrain.leaf_grid_cells");
                t.leaf_grid_cells = static_cast<uint32_t>(*v);
            } else if (key == "lod_distance_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.lod_distance_scale = static_cast<float>(*v);
            } else if (key == "geometric_error_threshold") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.geometric_error_threshold = static_cast<float>(*v);
            } else if (key == "skirt_depth") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                t.skirt_depth = static_cast<float>(*v);
            } else if (key == "visible") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                t.visible = *v;
            } else if (key == "cast_shadows") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                t.cast_shadows = *v;
            } else if (key == "enable_collider") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                t.enable_collider = *v;
            } else {
                return fail("Unknown terrain field: " + key);
            }
            return {};
        });
    }

    Status parse_foliage_layer(SceneFoliageLayer& l) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "name") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                l.name = std::move(*v);
            } else if (key == "mesh" || key == "mesh_uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                l.mesh = std::move(*v);
            } else if (key == "albedo_tex" || key == "texture" || key == "texture_uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                l.albedo_tex = std::move(*v);
            } else if (key == "albedo") {
                auto v = parse_color4();
                if (!v) return std::unexpected(v.error());
                l.albedo = *v;
            } else if (key == "roughness") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.roughness = static_cast<float>(*v);
            } else if (key == "metallic") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.metallic = static_cast<float>(*v);
            } else if (key == "alpha_cutoff") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.alpha_cutoff = static_cast<float>(*v);
            } else if (key == "placement_mode") {
                auto v = parse_string_or_ident();
                if (!v) return std::unexpected(v.error());
                if (*v == "poisson" || *v == "poisson_disk" || *v == "PoissonDisk") {
                    l.placement_mode = 0u;
                } else if (*v == "grid" || *v == "jittered_grid" || *v == "JitteredGrid") {
                    l.placement_mode = 1u;
                } else {
                    return fail("Invalid foliage.placement_mode: " + *v);
                }
            } else if (key == "min_spacing" || key == "min_spacing_m") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.min_spacing = static_cast<float>(*v);
            } else if (key == "density_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.density_scale = static_cast<float>(*v);
            } else if (key == "min_height") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.min_height = static_cast<float>(*v);
            } else if (key == "max_height") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.max_height = static_cast<float>(*v);
            } else if (key == "max_slope_deg") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.max_slope_deg = static_cast<float>(*v);
            } else if (key == "splat_layer" || key == "splat_layer_index") {
                auto v = parse_number();
                if (!v || !std::isfinite(*v) || *v < -1.0 || *v > 3.0) {
                    return fail("Invalid foliage.splat_layer");
                }
                l.splat_layer = static_cast<int32_t>(std::lround(*v));
            } else if (key == "min_splat_weight") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.min_splat_weight = static_cast<float>(*v);
            } else if (key == "min_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.min_scale = static_cast<float>(*v);
            } else if (key == "max_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.max_scale = static_cast<float>(*v);
            } else if (key == "align_to_normal" || key == "align_to_normal_weight") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.align_to_normal = static_cast<float>(*v);
            } else if (key == "wind_strength") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.wind_strength = static_cast<float>(*v);
            } else if (key == "wind_frequency") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.wind_frequency = static_cast<float>(*v);
            } else if (key == "cull_distance" || key == "cull_distance_m") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                l.cull_distance = static_cast<float>(*v);
            } else if (key == "seed") {
                auto v = parse_number();
                if (!v || !std::isfinite(*v) || *v < 0.0 || *v > static_cast<double>(UINT32_MAX)) {
                    return fail("Invalid foliage.seed");
                }
                l.seed = static_cast<uint32_t>(*v);
            } else if (key == "max_instances") {
                auto v = parse_number();
                if (!v || !std::isfinite(*v) || *v < 1.0 || *v > 262144.0) {
                    return fail("Invalid foliage.max_instances");
                }
                l.max_instances = static_cast<uint32_t>(*v);
            } else if (key == "cast_shadows") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                l.cast_shadows = *v;
            } else if (key == "double_sided") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                l.double_sided = *v;
            } else if (key == "visible") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                l.visible = *v;
            } else if (key == "exclusion_boxes") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for foliage.exclusion_boxes");
                l.exclusion_boxes.clear();
                while (true) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    SceneFoliageExclusionBox box{};
                    auto bst = parse_block([&](const std::string& bk) -> Status {
                        if (bk == "min") {
                            auto v = parse_float3();
                            if (!v) return std::unexpected(v.error());
                            box.min = *v;
                        } else if (bk == "max") {
                            auto v = parse_float3();
                            if (!v) return std::unexpected(v.error());
                            box.max = *v;
                        } else {
                            return fail("Unknown exclusion_box field: " + bk);
                        }
                        return {};
                    });
                    if (!bst) return bst;
                    l.exclusion_boxes.push_back(box);
                    skip_ws_and_comments();
                    (void)consume(',');
                }
                if (!consume(']')) return fail("Expected ']' for foliage.exclusion_boxes");
            } else if (key == "density_map_width") {
                auto v = parse_number();
                if (!v || !std::isfinite(*v) || *v < 0.0 || *v > 4096.0) return fail("Invalid foliage.density_map_width");
                l.density_map_width = static_cast<uint32_t>(*v);
            } else if (key == "density_map_height") {
                auto v = parse_number();
                if (!v || !std::isfinite(*v) || *v < 0.0 || *v > 4096.0) return fail("Invalid foliage.density_map_height");
                l.density_map_height = static_cast<uint32_t>(*v);
            } else if (key == "density_map_values") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for foliage.density_map_values");
                l.density_map_values.clear();
                while (true) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    auto v = parse_number();
                    if (!v) return std::unexpected(v.error());
                    l.density_map_values.push_back(static_cast<float>(*v));
                    skip_ws_and_comments();
                    (void)consume(',');
                }
                if (!consume(']')) return fail("Expected ']' for foliage.density_map_values");
            } else {
                return fail("Unknown foliage layer field: " + key);
            }
            return {};
        });
    }

    Status parse_foliage(SceneFoliage& f) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "foliage_uri" || key == "uri") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                f.foliage_uri = std::move(*v);
            } else if (key == "terrain_entity" || key == "terrain") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                f.terrain_entity = std::move(*v);
            } else if (key == "visible") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                f.visible = *v;
            } else if (key == "cast_shadows") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                f.cast_shadows = *v;
            } else if (key == "global_wind_strength" || key == "wind_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                f.global_wind_strength = static_cast<float>(*v);
            } else if (key == "global_cull_scale" || key == "cull_scale") {
                auto v = parse_number();
                if (!v) return std::unexpected(v.error());
                f.global_cull_scale = static_cast<float>(*v);
            } else if (key == "layers") {
                skip_ws_and_comments();
                if (!consume('[')) return fail("Expected '[' for foliage.layers");
                f.layers.clear();
                while (true) {
                    skip_ws_and_comments();
                    if (peek() == ']') break;
                    SceneFoliageLayer layer{};
                    if (auto st = parse_foliage_layer(layer); !st) return st;
                    f.layers.push_back(std::move(layer));
                    skip_ws_and_comments();
                    (void)consume(',');
                }
                if (!consume(']')) return fail("Expected ']' for foliage.layers");
            } else {
                return fail("Unknown foliage field: " + key);
            }
            return {};
        });
    }

    Result<uint32_t> parse_schema_version() {
        auto d = parse_number();
        if (!d) return std::unexpected(d.error());
        const double rounded = std::round(*d);
        if (*d < 0.0 || std::abs(*d - rounded) > 1e-6 || rounded > 1e9) {
            return fail("Schema version must be a positive integer");
        }
        const uint32_t ver = static_cast<uint32_t>(rounded);
        if (ver == 0u) {
            return fail("Schema version cannot be 0");
        }
        if (ver > kCurrentSceneSchemaVersion) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                std::format("Unsupported schema version {} (engine supports up to version {})",
                            ver, kCurrentSceneSchemaVersion)));
        }
        return ver;
    }

    Result<JsonValue> parse_dsl_json_value() {
        skip_ws_and_comments();
        if (pos_ >= src_.size()) {
            return fail("Expected value");
        }
        const char c = peek();
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            return JsonValue(std::move(*s));
        }
        if (c == '[') {
            advance();
            JsonValue arr = JsonValue::make_array();
            skip_ws_and_comments();
            if (consume(']')) {
                return arr;
            }
            while (true) {
                auto elem = parse_dsl_json_value();
                if (!elem) return std::unexpected(elem.error());
                arr.push_back(std::move(*elem));
                skip_ws_and_comments();
                if (consume(']')) break;
                if (!consume(',')) {
                    return fail("Expected ',' or ']' in array value");
                }
            }
            return arr;
        }
        if (c == '{') {
            advance();
            JsonValue obj = JsonValue::make_object();
            while (true) {
                skip_ws_and_comments();
                if (pos_ >= src_.size()) {
                    return fail("Unterminated object literal");
                }
                if (consume('}')) break;
                if (consume(',')) continue;
                auto k = parse_string_or_ident();
                if (!k) return std::unexpected(k.error());
                if (auto st = expect_colon(); !st) return std::unexpected(st.error());
                auto v = parse_dsl_json_value();
                if (!v) return std::unexpected(v.error());
                obj.set(*k, std::move(*v));
            }
            return obj;
        }
        if (c == '-' || c == '+' || std::isdigit(static_cast<unsigned char>(c))) {
            auto n = parse_number();
            if (!n) return std::unexpected(n.error());
            return JsonValue(*n);
        }
        auto id = parse_ident();
        if (!id) return std::unexpected(id.error());
        if (*id == "true") return JsonValue(true);
        if (*id == "false") return JsonValue(false);
        if (*id == "null") return JsonValue::make_null();
        return JsonValue(std::move(*id));
    }

    Status parse_override(PrefabOverride& ov) {
        return parse_block([&](const std::string& key) -> Status {
            if (key == "target_id" || key == "target_local_id") {
                auto s = parse_string();
                if (!s) return std::unexpected(s.error());
                if (!s->empty()) {
                    auto id_res = EntityId::parse(*s);
                    if (!id_res) return std::unexpected(id_res.error());
                    ov.target_local_id = *id_res;
                }
            } else if (key == "target" || key == "target_path") {
                auto s = parse_string();
                if (!s) return std::unexpected(s.error());
                ov.target_path = std::move(*s);
            } else if (key == "field" || key == "field_path") {
                auto s = parse_string();
                if (!s) return std::unexpected(s.error());
                ov.field_path = std::move(*s);
            } else if (key == "value") {
                auto v = parse_dsl_json_value();
                if (!v) return std::unexpected(v.error());
                ov.value = std::move(*v);
            } else if (key == "remove" || key == "remove_component") {
                auto b = parse_bool();
                if (!b) return std::unexpected(b.error());
                ov.remove_component = *b;
            } else {
                return fail("Unknown override field: " + key);
            }
            return {};
        });
    }

    Status parse_prefab_instance(ScenePrefabInstance& pi) {
        skip_ws_and_comments();
        auto name = parse_string();
        if (!name) return std::unexpected(name.error());
        pi.name = std::move(*name);

        skip_ws_and_comments();
        if (!consume('{')) {
            return fail("Expected '{' after prefab_instance name");
        }
        while (true) {
            skip_ws_and_comments();
            if (pos_ >= src_.size()) {
                return fail("Unexpected end of file inside prefab_instance block");
            }
            if (consume('}')) {
                return {};
            }
            if (consume(',')) {
                continue;
            }
            auto key = parse_ident();
            if (!key) return std::unexpected(key.error());

            if (*key == "override") {
                skip_ws_and_comments();
                (void)consume(':');
                PrefabOverride ov;
                if (auto st = parse_override(ov); !st) return st;
                pi.overrides.push_back(std::move(ov));
                continue;
            }

            if (auto st = expect_colon(); !st) return st;

            if (*key == "id" || *key == "instance_id") {
                auto s = parse_string();
                if (!s) return std::unexpected(s.error());
                if (!s->empty()) {
                    auto id_res = EntityId::parse(*s);
                    if (!id_res) return std::unexpected(id_res.error());
                    pi.instance_id = *id_res;
                }
            } else if (*key == "prefab" || *key == "prefab_uri") {
                auto s = parse_string();
                if (!s) return std::unexpected(s.error());
                pi.prefab_uri = std::move(*s);
            } else if (*key == "parent") {
                auto s = parse_string();
                if (!s) return std::unexpected(s.error());
                pi.parent = std::move(*s);
            } else if (*key == "pos") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                pi.pos = *v;
            } else if (*key == "rot") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                pi.rot = *v;
            } else if (*key == "scale") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                pi.scale = *v;
            } else if (*key == "overrides") {
                skip_ws_and_comments();
                if (!consume('[')) {
                    return fail("Expected '[' after 'overrides:'");
                }
                while (true) {
                    skip_ws_and_comments();
                    if (consume(']')) break;
                    if (consume(',')) continue;
                    PrefabOverride ov;
                    if (auto st = parse_override(ov); !st) return st;
                    pi.overrides.push_back(std::move(ov));
                }
            } else {
                return fail("Unknown prefab_instance field: " + *key);
            }
        }
    }

    Status parse_entity(SceneEntity& ent) {
        skip_ws_and_comments();
        auto name = parse_string();
        if (!name) return std::unexpected(name.error());
        ent.name = std::move(*name);

        return parse_block([&](const std::string& key) -> Status {
            if (key == "id") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                if (!v->empty()) {
                    auto id_res = EntityId::parse(*v);
                    if (!id_res) return std::unexpected(id_res.error());
                    ent.id = *id_res;
                }
            } else if (key == "parent") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                ent.parent = std::move(*v);
            } else if (key == "pos") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                ent.pos = *v;
            } else if (key == "rot") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                ent.rot = *v;
            } else if (key == "scale") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                ent.scale = *v;
            } else if (key == "mesh") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                ent.mesh = std::move(*v);
            } else if (key == "material_graph") {
                auto v = parse_string();
                if (!v) return std::unexpected(v.error());
                ent.material_graph_uri = std::move(*v);
            } else if (key == "visible") {
                auto v = parse_bool();
                if (!v) return std::unexpected(v.error());
                ent.visible = *v;
            } else if (key == "material") {
                SceneMaterial mat;
                if (auto st = parse_material(mat); !st) return st;
                ent.material = mat;
            } else if (key == "physics") {
                ScenePhysics phys;
                if (auto st = parse_physics(phys); !st) return st;
                ent.physics = phys;
            } else if (key == "character_controller") {
                SceneCharacterController cc;
                if (auto st = parse_character_controller(cc); !st) return st;
                ent.character_controller = cc;
            } else if (key == "nav_agent") {
                SceneNavAgent na;
                if (auto st = parse_nav_agent(na); !st) return st;
                ent.nav_agent = na;
            } else if (key == "ai_agent") {
                SceneAiAgent ai;
                if (auto st = parse_ai_agent(ai); !st) return st;
                ent.ai_agent = std::move(ai);
            } else if (key == "cloth") {
                SceneCloth cl;
                if (auto st = parse_cloth(cl); !st) return st;
                ent.cloth = std::move(cl);
            } else if (key == "hair") {
                SceneHair hr;
                if (auto st = parse_hair(hr); !st) return st;
                ent.hair = std::move(hr);
            } else if (key == "atmosphere") {
                SceneAtmosphere at;
                if (auto st = parse_atmosphere(at); !st) return st;
                ent.atmosphere = at;
            } else if (key == "volumetric_clouds") {
                SceneVolumetricClouds vc;
                if (auto st = parse_volumetric_clouds(vc); !st) return st;
                ent.volumetric_clouds = vc;
            } else if (key == "nav_obstacle") {
                SceneNavObstacle no;
                if (auto st = parse_nav_obstacle(no); !st) return st;
                ent.nav_obstacle = no;
            } else if (key == "particle_emitter") {
                SceneParticleEmitter pe;
                if (auto st = parse_particle_emitter(pe); !st) return st;
                ent.particle_emitter = std::move(pe);
            } else if (key == "terrain") {
                SceneTerrain tr;
                if (auto st = parse_terrain(tr); !st) return st;
                ent.terrain = std::move(tr);
            } else if (key == "foliage") {
                SceneFoliage fl;
                if (auto st = parse_foliage(fl); !st) return st;
                ent.foliage = std::move(fl);
            } else if (key == "skeleton") {
                SceneSkeleton sk;
                if (auto st = parse_skeleton(sk); !st) return st;
                ent.skeleton = std::move(sk);
            } else if (key == "audio") {
                SceneAudio au;
                if (auto st = parse_audio(au); !st) return st;
                ent.audio = std::move(au);
            } else if (key == "script") {
                SceneScript sc;
                if (auto st = parse_script(sc); !st) return st;
                ent.script = std::move(sc);
            } else if (key == "network") {
                SceneNetwork net;
                if (auto st = parse_network(net); !st) return st;
                ent.network = net;
            } else if (key == "custom_components") {
                auto cc_val = parse_dsl_json_value();
                if (!cc_val) return std::unexpected(cc_val.error());
                if (!cc_val->is_object()) {
                    return fail("custom_components must be an object mapping component names to property objects");
                }
                for (auto& [cname, cprops] : cc_val->object_val) {
                    if (!cprops.is_object()) {
                        return fail("custom_components entry '" + cname + "' must be an object");
                    }
                    ent.set_custom_component(cname, std::move(cprops));
                }
            } else {
                return fail("Unknown entity field: " + key);
            }
            return {};
        });
    }

    std::string_view src_;
    size_t pos_ = 0;
    size_t line_ = 1;
    size_t col_ = 1;
};

std::string format_float(float f) {
    if (f == 0.0f) return "0";
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), f);
    if (ec == std::errc{}) {
        return std::string(buf, static_cast<size_t>(ptr - buf));
    }
    return "0";
}

std::string format_f3(Float3 v) {
    return std::format("[{}, {}, {}]", format_float(v.x), format_float(v.y), format_float(v.z));
}

std::string format_f4(Float4 v) {
    if (std::abs(v.w - 1.0f) < 1e-6f) {
        return format_f3({v.x, v.y, v.z});
    }
    return std::format("[{}, {}, {}, {}]",
                       format_float(v.x), format_float(v.y),
                       format_float(v.z), format_float(v.w));
}

std::string escape_st_string(std::string_view s) {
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

JsonValue f3_to_json(Float3 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(v.x);
    arr.push_back(v.y);
    arr.push_back(v.z);
    return arr;
}

JsonValue f2_to_json(Float2 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(v.x);
    arr.push_back(v.y);
    return arr;
}

Result<Float2> json_to_f2(const JsonValue* val, std::string_view field) {
    if (!val || !val->is_array() || val->array_val.size() != 2) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Expected [x, y] array for field: " + std::string(field)));
    }
    if (!val->array_val[0].is_number() || !val->array_val[1].is_number()) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Expected numeric element in " + std::string(field)));
    }
    Float2 out{
        static_cast<float>(val->array_val[0].number_val),
        static_cast<float>(val->array_val[1].number_val)
    };
    if (!std::isfinite(out.x) || !std::isfinite(out.y)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Non-finite float element in " + std::string(field)));
    }
    return out;
}

const char* alpha_mode_to_string(uint8_t mode) noexcept {
    switch (mode) {
        case 1u: return "mask";
        case 2u: return "blend";
        default: return "opaque";
    }
}

Result<uint8_t> json_to_alpha_mode(const JsonValue* v) {
    if (!v) return uint8_t{0};
    if (v->is_number()) {
        const double d = v->number_val;
        if (!std::isfinite(d) || std::floor(d) != d || d < 0.0 || d > 2.0) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "alpha_mode must be 0, 1, or 2"));
        }
        return static_cast<uint8_t>(d);
    }
    if (v->is_string()) {
        if (v->string_val == "opaque" || v->string_val == "OPAQUE") return uint8_t{0};
        if (v->string_val == "mask" || v->string_val == "MASK") return uint8_t{1};
        if (v->string_val == "blend" || v->string_val == "BLEND") return uint8_t{2};
    }
    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid material.alpha_mode (expected opaque|mask|blend or 0..2)"));
}

JsonValue f4_to_json(Float4 v) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back(v.x);
    arr.push_back(v.y);
    arr.push_back(v.z);
    arr.push_back(v.w);
    return arr;
}

Result<float> json_to_f1(const JsonValue* val, std::string_view field) {
    if (!val || !val->is_number()) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Expected finite number for field: " + std::string(field)));
    }
    const float f = static_cast<float>(val->number_val);
    if (!std::isfinite(f)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Non-finite float value in field: " + std::string(field)));
    }
    return f;
}

Result<Float3> json_to_f3(const JsonValue* val, std::string_view field) {
    if (!val || !val->is_array() || val->array_val.size() != 3) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Expected [x, y, z] array for field: " + std::string(field)));
    }
    Float3 out{};
    for (size_t i = 0; i < 3; ++i) {
        if (!val->array_val[i].is_number()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Expected numeric element in " + std::string(field)));
        }
    }
    out.x = static_cast<float>(val->array_val[0].number_val);
    out.y = static_cast<float>(val->array_val[1].number_val);
    out.z = static_cast<float>(val->array_val[2].number_val);
    if (!std::isfinite(out.x) || !std::isfinite(out.y) || !std::isfinite(out.z)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Non-finite float element in " + std::string(field)));
    }
    return out;
}

Result<Float4> json_to_f4(const JsonValue* val, std::string_view field) {
    if (!val || !val->is_array() || (val->array_val.size() != 3 && val->array_val.size() != 4)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Expected 3 or 4 element array for field: " + std::string(field)));
    }
    for (const auto& elem : val->array_val) {
        if (!elem.is_number()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Expected numeric element in " + std::string(field)));
        }
    }
    Float4 out{
        static_cast<float>(val->array_val[0].number_val),
        static_cast<float>(val->array_val[1].number_val),
        static_cast<float>(val->array_val[2].number_val),
        val->array_val.size() == 4 ? static_cast<float>(val->array_val[3].number_val) : 1.0f
    };
    if (!std::isfinite(out.x) || !std::isfinite(out.y) || !std::isfinite(out.z) || !std::isfinite(out.w)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Non-finite float element in " + std::string(field)));
    }
    return out;
}

std::string format_dsl_json_value(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Type::Null:
            return "null";
        case JsonValue::Type::Bool:
            return v.bool_val ? "true" : "false";
        case JsonValue::Type::Number: {
            if (!std::isfinite(v.number_val)) return "null";
            if (v.number_val == 0.0) return "0";
            char buf[48];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.number_val);
            if (ec == std::errc{}) {
                return std::string(buf, static_cast<size_t>(ptr - buf));
            }
            return "0";
        }
        case JsonValue::Type::String:
            return escape_st_string(v.string_val);
        case JsonValue::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.array_val.size(); ++i) {
                if (i > 0) out += ", ";
                out += format_dsl_json_value(v.array_val[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonValue::Type::Object: {
            std::string out = "{ ";
            for (size_t i = 0; i < v.object_val.size(); ++i) {
                if (i > 0) out += ", ";
                out += escape_st_string(v.object_val[i].first);
                out += ": ";
                out += format_dsl_json_value(v.object_val[i].second);
            }
            out += " }";
            return out;
        }
    }
    return "null";
}

void write_override_dsl(std::ostringstream& out, const PrefabOverride& ov, std::string_view indent) {
    out << indent << "override { ";
    bool first = true;
    auto sep = [&]() {
        if (!first) out << ", ";
        first = false;
    };
    if (ov.target_local_id.is_valid()) {
        sep();
        out << "target_id: " << escape_st_string(ov.target_local_id.to_string());
    }
    if (!ov.target_path.empty()) {
        sep();
        out << "target: " << escape_st_string(ov.target_path);
    }
    sep();
    out << "field: " << escape_st_string(ov.field_path);
    if (ov.remove_component) {
        sep();
        out << "remove: true";
    } else {
        sep();
        out << "value: " << format_dsl_json_value(ov.value);
    }
    out << " }\n";
}

void write_entity_dsl(std::ostringstream& out, const SceneEntity& e, std::string_view indent) {
    const std::string ind(indent);
    const std::string inner = ind + "  ";
    out << ind << "entity " << escape_st_string(e.name) << " {\n";
    if (e.id.is_valid()) {
        out << inner << "id: " << escape_st_string(e.id.to_string()) << "\n";
    }
    if (!e.parent.empty()) {
        out << inner << "parent: " << escape_st_string(e.parent) << "\n";
    }
    out << inner << "pos: " << format_f3(e.pos)
        << ", rot: " << format_f3(e.rot)
        << ", scale: " << format_f3(e.scale) << "\n";
    if (!e.mesh.empty()) {
        out << inner << "mesh: " << escape_st_string(e.mesh) << "\n";
    }
    if (!e.material_graph_uri.empty()) {
        out << inner << "material_graph: " << escape_st_string(e.material_graph_uri) << "\n";
    }
    if (!e.visible) {
        out << inner << "visible: false\n";
    }
    if (e.material) {
        const SceneMaterial& m = *e.material;
        out << inner << "material: { albedo: " << format_f4(m.albedo)
            << ", roughness: " << format_float(m.roughness)
            << ", metallic: " << format_float(m.metallic)
            << ", emissive: " << format_float(m.emissive);
        if (m.flags != 0) {
            out << ", flags: " << m.flags;
        }
        if (!m.albedo_tex.empty()) {
            out << ", albedo_tex: " << escape_st_string(m.albedo_tex);
        }
        if (!m.normal_tex.empty()) {
            out << ", normal_tex: " << escape_st_string(m.normal_tex);
        }
        if (!m.orm_tex.empty()) {
            out << ", orm_tex: " << escape_st_string(m.orm_tex);
        }
        if (!m.emissive_tex.empty()) {
            out << ", emissive_tex: " << escape_st_string(m.emissive_tex);
        }
        if (!m.virtual_tex.empty()) {
            out << ", virtual_tex: " << escape_st_string(m.virtual_tex);
        }
        if (m.clearcoat > 0.0f) {
            out << ", clearcoat: " << format_float(m.clearcoat);
        }
        if (std::abs(m.clearcoat_roughness - 0.1f) > 1e-6f) {
            out << ", clearcoat_roughness: " << format_float(m.clearcoat_roughness);
        }
        if (m.sheen > 0.0f) {
            out << ", sheen: " << format_float(m.sheen);
        }
        if (m.sheen_color != Float3{1.0f, 1.0f, 1.0f}) {
            out << ", sheen_color: " << format_f3(m.sheen_color);
        }
        if (m.subsurface > 0.0f) {
            out << ", subsurface: " << format_float(m.subsurface);
        }
        if (m.subsurface_color != Float3{1.0f, 0.35f, 0.25f}) {
            out << ", subsurface_color: " << format_f3(m.subsurface_color);
        }
        if (m.alpha_mode != 0u) {
            out << ", alpha_mode: " << alpha_mode_to_string(m.alpha_mode);
        }
        if (std::abs(m.alpha_cutoff - 0.5f) > 1e-6f) {
            out << ", alpha_cutoff: " << format_float(m.alpha_cutoff);
        }
        if (m.emissive_color != Float3{0.0f, 0.0f, 0.0f}) {
            out << ", emissive_color: " << format_f3(m.emissive_color);
        }
        out << " }\n";
    }
    if (e.physics) {
        const ScenePhysics& p = *e.physics;
        out << inner << "physics: { body: " << body_type_to_string(p.body)
            << ", mass: " << format_float(p.mass)
            << ", shape: " << shape_type_to_string(p.shape);
        if (p.shape == ecs::ShapeType::Box) {
            out << ", half_extents: " << format_f3(p.half_extents);
        } else if (p.shape == ecs::ShapeType::Sphere) {
            out << ", radius: " << format_float(p.radius);
        } else if (p.shape == ecs::ShapeType::Capsule) {
            out << ", radius: " << format_float(p.radius)
                << ", half_height: " << format_float(p.half_height);
        } else if (p.shape == ecs::ShapeType::Plane) {
            out << ", plane_normal: " << format_f3(p.plane_normal)
                << ", plane_offset: " << format_float(p.plane_offset);
        }
        out << ", restitution: " << format_float(p.restitution)
            << ", friction: " << format_float(p.friction);
        if (std::abs(p.linear_damping - 0.05f) > 1e-6f) {
            out << ", linear_damping: " << format_float(p.linear_damping);
        }
        if (std::abs(p.angular_damping - 0.05f) > 1e-6f) {
            out << ", angular_damping: " << format_float(p.angular_damping);
        }
        if (p.collision_layer != 1u) {
            out << ", collision_layer: " << p.collision_layer;
        }
        if (p.collision_mask != 0xFFFFFFFFu) {
            out << ", collision_mask: " << p.collision_mask;
        }
        if (p.is_trigger) {
            out << ", is_trigger: true";
        }
        if (p.enable_ccd) {
            out << ", enable_ccd: true";
        }
        out << " }\n";
    }
    if (e.character_controller) {
        const SceneCharacterController& cc = *e.character_controller;
        out << inner << "character_controller: { radius: " << format_float(cc.radius)
            << ", half_height: " << format_float(cc.half_height)
            << ", max_slope_deg: " << format_float(cc.max_slope_deg)
            << ", step_height: " << format_float(cc.step_height)
            << ", skin_width: " << format_float(cc.skin_width);
        if (cc.collision_layer != 1u) {
            out << ", collision_layer: " << cc.collision_layer;
        }
        if (cc.collision_mask != 0xFFFFFFFFu) {
            out << ", collision_mask: " << cc.collision_mask;
        }
        out << " }\n";
    }
    if (e.nav_agent) {
        const SceneNavAgent& na = *e.nav_agent;
        out << inner << "nav_agent: { radius: " << format_float(na.radius)
            << ", height: " << format_float(na.height)
            << ", max_speed: " << format_float(na.max_speed)
            << ", max_acceleration: " << format_float(na.max_acceleration);
        if (na.has_target) {
            out << ", target: [" << format_float(na.target.x) << ", "
                << format_float(na.target.y) << ", " << format_float(na.target.z) << "]";
        }
        if (!na.enabled) {
            out << ", enabled: false";
        }
        out << " }\n";
    }
    if (e.ai_agent) {
        const SceneAiAgent& ai = *e.ai_agent;
        out << inner << "ai_agent: { ";
        bool first = true;
        auto sep = [&]() {
            if (!first) out << ", ";
            first = false;
        };
        if (!ai.behavior_tree_uri.empty()) {
            sep();
            out << "behavior_tree: " << escape_st_string(ai.behavior_tree_uri);
        }
        sep(); out << "sight_range: " << format_float(ai.sight_range);
        sep(); out << "fov_deg: " << format_float(ai.fov_deg);
        sep(); out << "eye_height: " << format_float(ai.eye_height);
        sep(); out << "hearing_range: " << format_float(ai.hearing_range);
        sep(); out << "hearing_threshold: " << format_float(ai.hearing_threshold);
        sep(); out << "memory_duration: " << format_float(ai.memory_duration_sec);
        if (ai.los_collision_mask != 1u) {
            sep(); out << "los_mask: " << ai.los_collision_mask;
        }
        if (ai.team_id != 1u) {
            sep(); out << "team: " << ai.team_id;
        }
        if (ai.has_patrol) {
            sep(); out << "patrol_a: [" << format_float(ai.patrol_a.x) << ", "
                       << format_float(ai.patrol_a.y) << ", " << format_float(ai.patrol_a.z) << "]";
            sep(); out << "patrol_b: [" << format_float(ai.patrol_b.x) << ", "
                       << format_float(ai.patrol_b.y) << ", " << format_float(ai.patrol_b.z) << "]";
        }
        if (!ai.enabled) {
            sep(); out << "enabled: false";
        }
        out << " }\n";
    }
    if (e.cloth) {
        const SceneCloth& cl = *e.cloth;
        out << inner << "cloth: { cols: " << cl.cols << ", rows: " << cl.rows
            << ", width: " << format_float(cl.width)
            << ", height: " << format_float(cl.height)
            << ", bottom_width: " << format_float(cl.bottom_width)
            << ", pin_mode: " << cloth_pin_mode_to_string(cl.pin_mode)
            << ", stretch_compliance: " << format_float(cl.stretch_compliance)
            << ", shear_compliance: " << format_float(cl.shear_compliance)
            << ", bend_compliance: " << format_float(cl.bend_compliance)
            << ", tether_max_stretch: " << format_float(cl.tether_max_stretch)
            << ", damping: " << format_float(cl.damping)
            << ", drag_coeff: " << format_float(cl.drag_coeff)
            << ", lift_coeff: " << format_float(cl.lift_coeff)
            << ", wind_velocity: [" << format_float(cl.wind_velocity.x) << ", "
            << format_float(cl.wind_velocity.y) << ", " << format_float(cl.wind_velocity.z) << "]"
            << ", wind_turbulence: " << format_float(cl.wind_turbulence)
            << ", gravity_scale: " << format_float(cl.gravity_scale)
            << ", friction: " << format_float(cl.friction)
            << ", half_thickness: " << format_float(cl.half_thickness)
            << ", substeps: " << cl.substeps
            << ", solver_iterations: " << cl.solver_iterations
            << ", enable_self_collision: " << (cl.enable_self_collision ? "true" : "false")
            << ", self_collision_thickness: " << format_float(cl.self_collision_thickness)
            << ", enable_tearing: " << (cl.enable_tearing ? "true" : "false")
            << ", tear_strain_threshold: " << format_float(cl.tear_strain_threshold);
        if (!cl.skeleton_entity.empty()) out << ", skeleton_entity: " << escape_st_string(cl.skeleton_entity);
        if (!cl.attach_bone.empty()) out << ", attach_bone: " << escape_st_string(cl.attach_bone);
        out << ", attach_offset: [" << format_float(cl.attach_offset.x) << ", "
            << format_float(cl.attach_offset.y) << ", " << format_float(cl.attach_offset.z) << "]"
            << ", collide_with_physics_world: " << (cl.collide_with_physics_world ? "true" : "false")
            << ", collide_with_ground: " << (cl.collide_with_ground ? "true" : "false")
            << ", ground_y: " << format_float(cl.ground_y)
            << ", has_body_capsule: " << (cl.has_body_capsule ? "true" : "false");
        if (!cl.capsule_entity.empty()) out << ", capsule_entity: " << escape_st_string(cl.capsule_entity);
        if (cl.has_body_capsule) {
            out << ", capsule_a: [" << format_float(cl.capsule_a.x) << ", " << format_float(cl.capsule_a.y) << ", " << format_float(cl.capsule_a.z) << "]"
                << ", capsule_b: [" << format_float(cl.capsule_b.x) << ", " << format_float(cl.capsule_b.y) << ", " << format_float(cl.capsule_b.z) << "]"
                << ", capsule_radius: " << format_float(cl.capsule_radius);
        }
        out << ", use_gpu_compute: " << (cl.use_gpu_compute ? "true" : "false")
            << ", visible: " << (cl.visible ? "true" : "false")
            << ", cast_shadows: " << (cl.cast_shadows ? "true" : "false")
            << ", enabled: " << (cl.enabled ? "true" : "false") << " }\n";
    }
    if (e.hair) {
        const SceneHair& hr = *e.hair;
        out << inner << "hair: { guide_strand_count: " << hr.guide_strand_count
            << ", points_per_strand: " << hr.points_per_strand
            << ", child_strands_per_guide: " << hr.child_strands_per_guide
            << ", spline_subdivisions: " << hr.spline_subdivisions
            << ", strand_length: " << format_float(hr.strand_length)
            << ", root_width: " << format_float(hr.root_width)
            << ", tip_width: " << format_float(hr.tip_width)
            << ", scalp_radius: " << format_float(hr.scalp_radius)
            << ", clump_radius: " << format_float(hr.clump_radius)
            << ", frizz_amplitude: " << format_float(hr.frizz_amplitude)
            << ", stretch_compliance: " << format_float(hr.stretch_compliance)
            << ", bend_compliance: " << format_float(hr.bend_compliance)
            << ", lra_max_stretch: " << format_float(hr.lra_max_stretch)
            << ", damping: " << format_float(hr.damping)
            << ", friction: " << format_float(hr.friction)
            << ", wind_velocity: [" << format_float(hr.wind_velocity.x) << ", "
            << format_float(hr.wind_velocity.y) << ", " << format_float(hr.wind_velocity.z) << "]"
            << ", wind_turbulence: " << format_float(hr.wind_turbulence)
            << ", gravity_scale: " << format_float(hr.gravity_scale)
            << ", substeps: " << hr.substeps
            << ", solver_iterations: " << hr.solver_iterations
            << ", seed: " << hr.seed
            << ", root_color: [" << format_float(hr.root_color.x) << ", " << format_float(hr.root_color.y) << ", " << format_float(hr.root_color.z) << "]"
            << ", tip_color: [" << format_float(hr.tip_color.x) << ", " << format_float(hr.tip_color.y) << ", " << format_float(hr.tip_color.z) << "]"
            << ", roughness: " << format_float(hr.roughness)
            << ", azimuthal_roughness: " << format_float(hr.azimuthal_roughness)
            << ", shift_deg: " << format_float(hr.shift_deg)
            << ", specular_intensity: " << format_float(hr.specular_intensity)
            << ", secondary_specular_intensity: " << format_float(hr.secondary_specular_intensity)
            << ", transmission_intensity: " << format_float(hr.transmission_intensity)
            << ", root_ao: " << format_float(hr.root_ao);
        if (!hr.skeleton_entity.empty()) out << ", skeleton_entity: " << escape_st_string(hr.skeleton_entity);
        if (!hr.scalp_bone.empty()) out << ", scalp_bone: " << escape_st_string(hr.scalp_bone);
        out << ", scalp_offset: [" << format_float(hr.scalp_offset.x) << ", "
            << format_float(hr.scalp_offset.y) << ", " << format_float(hr.scalp_offset.z) << "]"
            << ", has_head_capsule: " << (hr.has_head_capsule ? "true" : "false")
            << ", head_capsule_a: [" << format_float(hr.head_capsule_a.x) << ", " << format_float(hr.head_capsule_a.y) << ", " << format_float(hr.head_capsule_a.z) << "]"
            << ", head_capsule_b: [" << format_float(hr.head_capsule_b.x) << ", " << format_float(hr.head_capsule_b.y) << ", " << format_float(hr.head_capsule_b.z) << "]"
            << ", head_capsule_radius: " << format_float(hr.head_capsule_radius)
            << ", has_shoulder_capsule: " << (hr.has_shoulder_capsule ? "true" : "false");
        if (hr.has_shoulder_capsule) {
            out << ", shoulder_capsule_a: [" << format_float(hr.shoulder_capsule_a.x) << ", " << format_float(hr.shoulder_capsule_a.y) << ", " << format_float(hr.shoulder_capsule_a.z) << "]"
                << ", shoulder_capsule_b: [" << format_float(hr.shoulder_capsule_b.x) << ", " << format_float(hr.shoulder_capsule_b.y) << ", " << format_float(hr.shoulder_capsule_b.z) << "]"
                << ", shoulder_capsule_radius: " << format_float(hr.shoulder_capsule_radius);
        }
        out << ", use_gpu_compute: " << (hr.use_gpu_compute ? "true" : "false")
            << ", visible: " << (hr.visible ? "true" : "false")
            << ", cast_shadows: " << (hr.cast_shadows ? "true" : "false")
            << ", enabled: " << (hr.enabled ? "true" : "false") << " }\n";
    }
    if (e.atmosphere) {
        const SceneAtmosphere& at = *e.atmosphere;
        out << inner << "atmosphere: { planet_radius_km: " << format_float(at.planet_radius_km)
            << ", atmosphere_height_km: " << format_float(at.atmosphere_height_km)
            << ", rayleigh_scattering_km: [" << format_float(at.rayleigh_scattering_km.x) << ", "
            << format_float(at.rayleigh_scattering_km.y) << ", " << format_float(at.rayleigh_scattering_km.z) << "]"
            << ", rayleigh_scale_height_km: " << format_float(at.rayleigh_scale_height_km)
            << ", mie_scattering_km: " << format_float(at.mie_scattering_km)
            << ", mie_absorption_km: " << format_float(at.mie_absorption_km)
            << ", mie_scale_height_km: " << format_float(at.mie_scale_height_km)
            << ", mie_anisotropy: " << format_float(at.mie_anisotropy)
            << ", ozone_absorption_km: [" << format_float(at.ozone_absorption_km.x) << ", "
            << format_float(at.ozone_absorption_km.y) << ", " << format_float(at.ozone_absorption_km.z) << "]"
            << ", ozone_center_altitude_km: " << format_float(at.ozone_center_altitude_km)
            << ", ozone_half_width_km: " << format_float(at.ozone_half_width_km)
            << ", ground_albedo: [" << format_float(at.ground_albedo.x) << ", "
            << format_float(at.ground_albedo.y) << ", " << format_float(at.ground_albedo.z) << "]"
            << ", sun_angular_radius_deg: " << format_float(at.sun_angular_radius_deg)
            << ", sun_illuminance: " << format_float(at.sun_illuminance)
            << ", aerial_perspective_strength: " << format_float(at.aerial_perspective_strength)
            << ", multi_scattering_factor: " << format_float(at.multi_scattering_factor)
            << ", aerial_max_distance_km: " << format_float(at.aerial_max_distance_km)
            << ", sun_elevation_deg: " << format_float(at.sun_elevation_deg)
            << ", sun_azimuth_deg: " << format_float(at.sun_azimuth_deg)
            << ", drive_directional_sun: " << (at.drive_directional_sun ? "true" : "false")
            << ", enabled: " << (at.enabled ? "true" : "false") << " }\n";
    }
    if (e.volumetric_clouds) {
        const SceneVolumetricClouds& vc = *e.volumetric_clouds;
        out << inner << "volumetric_clouds: { altitude_bottom_m: " << format_float(vc.altitude_bottom_m)
            << ", altitude_top_m: " << format_float(vc.altitude_top_m)
            << ", coverage: " << format_float(vc.coverage)
            << ", density: " << format_float(vc.density)
            << ", silver_lining_g0: " << format_float(vc.silver_lining_g0)
            << ", silver_lining_g1: " << format_float(vc.silver_lining_g1)
            << ", phase_blend: " << format_float(vc.phase_blend)
            << ", powder_strength: " << format_float(vc.powder_strength)
            << ", multi_scatter_atten: " << format_float(vc.multi_scatter_atten)
            << ", multi_scatter_contrib: " << format_float(vc.multi_scatter_contrib)
            << ", multi_scatter_eccen: " << format_float(vc.multi_scatter_eccen)
            << ", wind_velocity: [" << format_float(vc.wind_velocity.x) << ", "
            << format_float(vc.wind_velocity.y) << ", " << format_float(vc.wind_velocity.z) << "]"
            << ", shadow_strength: " << format_float(vc.shadow_strength)
            << ", shape_scale: " << format_float(vc.shape_scale)
            << ", detail_scale: " << format_float(vc.detail_scale)
            << ", weather_scale: " << format_float(vc.weather_scale)
            << ", temporal_blend: " << format_float(vc.temporal_blend)
            << ", noise_seed: " << vc.noise_seed
            << ", enabled: " << (vc.enabled ? "true" : "false") << " }\n";
    }
    if (e.nav_obstacle) {
        const SceneNavObstacle& no = *e.nav_obstacle;
        out << inner << "nav_obstacle: { shape: " << (no.shape == 1u ? "cylinder" : "box");
        if (no.shape == 1u) {
            out << ", radius: " << format_float(no.radius)
                << ", height: " << format_float(no.height);
        } else {
            out << ", half_extents: [" << format_float(no.half_extents.x) << ", "
                << format_float(no.half_extents.y) << ", " << format_float(no.half_extents.z) << "]";
        }
        out << ", carve: " << (no.carve ? "true" : "false") << " }\n";
    }
    if (e.particle_emitter) {
        const SceneParticleEmitter& pe = *e.particle_emitter;
        out << inner << "particle_emitter: { seed: " << pe.seed
            << ", max_particles: " << pe.max_particles
            << ", spawn_rate: " << format_float(pe.spawn_rate)
            << ", burst_count: " << pe.burst_count
            << ", burst_interval: " << format_float(pe.burst_interval)
            << ", lifetime_min: " << format_float(pe.lifetime_min)
            << ", lifetime_max: " << format_float(pe.lifetime_max)
            << ", shape: " << particle_shape_to_string(pe.shape)
            << ", shape_radius: " << format_float(pe.shape_radius)
            << ", cone_angle_deg: " << format_float(pe.cone_angle_deg)
            << ", box_extents: " << format_f3(pe.box_extents)
            << ", emit_direction: " << format_f3(pe.emit_direction)
            << ", speed_min: " << format_float(pe.speed_min)
            << ", speed_max: " << format_float(pe.speed_max)
            << ", spread_deg: " << format_float(pe.spread_deg)
            << ", gravity_scale: " << format_float(pe.gravity_scale)
            << ", drag: " << format_float(pe.drag)
            << ", angular_vel_min: " << format_float(pe.angular_vel_min)
            << ", angular_vel_max: " << format_float(pe.angular_vel_max)
            << ", space: " << particle_space_to_string(pe.space)
            << ", blend_mode: " << particle_blend_to_string(pe.blend_mode)
            << ", soft_fade_dist: " << format_float(pe.soft_fade_dist);
        out << ", color_curve: [";
        const uint32_t ck = std::clamp(pe.color_key_count, 1u, 4u);
        for (uint32_t i = 0u; i < ck; ++i) {
            if (i > 0u) out << ", ";
            out << format_f4(pe.color_keys[i]);
        }
        out << "], color_times: [";
        for (uint32_t i = 0u; i < ck; ++i) {
            if (i > 0u) out << ", ";
            out << format_float(pe.color_times[i]);
        }
        out << "], size_curve: [";
        const uint32_t sk = std::clamp(pe.size_key_count, 1u, 4u);
        for (uint32_t i = 0u; i < sk; ++i) {
            if (i > 0u) out << ", ";
            out << format_float(pe.size_keys[i]);
        }
        out << "], size_times: [";
        for (uint32_t i = 0u; i < sk; ++i) {
            if (i > 0u) out << ", ";
            out << format_float(pe.size_times[i]);
        }
        out << "]";
        const SceneParticleEmitter def{};
        const bool has_non_default_sub =
            pe.sub_emitter_trigger != 0u ||
            pe.sub_emitter_count != def.sub_emitter_count ||
            pe.sub_emitter_speed_min != def.sub_emitter_speed_min ||
            pe.sub_emitter_speed_max != def.sub_emitter_speed_max ||
            pe.sub_emitter_lifetime_min != def.sub_emitter_lifetime_min ||
            pe.sub_emitter_lifetime_max != def.sub_emitter_lifetime_max ||
            pe.sub_emitter_size_start != def.sub_emitter_size_start ||
            pe.sub_emitter_size_end != def.sub_emitter_size_end ||
            pe.sub_emitter_color_start != def.sub_emitter_color_start ||
            pe.sub_emitter_color_end != def.sub_emitter_color_end ||
            pe.sub_emitter_gravity_scale != def.sub_emitter_gravity_scale ||
            pe.sub_emitter_drag != def.sub_emitter_drag ||
            !pe.sub_emitter_target.empty();
        if (has_non_default_sub) {
            out << ", sub_emitter_trigger: " << sub_trigger_to_string(pe.sub_emitter_trigger)
                << ", sub_emitter_count: " << pe.sub_emitter_count
                << ", sub_emitter_speed_min: " << format_float(pe.sub_emitter_speed_min)
                << ", sub_emitter_speed_max: " << format_float(pe.sub_emitter_speed_max)
                << ", sub_emitter_lifetime_min: " << format_float(pe.sub_emitter_lifetime_min)
                << ", sub_emitter_lifetime_max: " << format_float(pe.sub_emitter_lifetime_max)
                << ", sub_emitter_size_start: " << format_float(pe.sub_emitter_size_start)
                << ", sub_emitter_size_end: " << format_float(pe.sub_emitter_size_end)
                << ", sub_emitter_color_start: " << format_f4(pe.sub_emitter_color_start)
                << ", sub_emitter_color_end: " << format_f4(pe.sub_emitter_color_end)
                << ", sub_emitter_gravity_scale: " << format_float(pe.sub_emitter_gravity_scale)
                << ", sub_emitter_drag: " << format_float(pe.sub_emitter_drag);
            if (!pe.sub_emitter_target.empty()) {
                out << ", sub_emitter_target: " << escape_st_string(pe.sub_emitter_target);
            }
        }
        const bool has_non_default_ribbon =
            pe.ribbon_enabled ||
            pe.ribbon_max_points != def.ribbon_max_points ||
            pe.ribbon_lifetime != def.ribbon_lifetime ||
            pe.ribbon_min_dist != def.ribbon_min_dist ||
            pe.ribbon_width_start != def.ribbon_width_start ||
            pe.ribbon_width_end != def.ribbon_width_end ||
            pe.ribbon_color_start != def.ribbon_color_start ||
            pe.ribbon_color_end != def.ribbon_color_end;
        if (has_non_default_ribbon) {
            out << ", ribbon_enabled: " << (pe.ribbon_enabled ? "true" : "false")
                << ", ribbon_max_points: " << pe.ribbon_max_points
                << ", ribbon_lifetime: " << format_float(pe.ribbon_lifetime)
                << ", ribbon_min_dist: " << format_float(pe.ribbon_min_dist)
                << ", ribbon_width_start: " << format_float(pe.ribbon_width_start)
                << ", ribbon_width_end: " << format_float(pe.ribbon_width_end)
                << ", ribbon_color_start: " << format_f4(pe.ribbon_color_start)
                << ", ribbon_color_end: " << format_f4(pe.ribbon_color_end);
        }
        if (!pe.texture_uri.empty()) {
            out << ", texture_uri: " << escape_st_string(pe.texture_uri);
        }
        if (!pe.vfx_uri.empty()) {
            out << ", vfx_uri: " << escape_st_string(pe.vfx_uri);
        }
        if (!pe.looping) out << ", looping: false";
        if (!pe.enabled) out << ", enabled: false";
        if (!pe.use_gpu_compute) out << ", use_gpu_compute: false";
        out << " }\n";
    }
    if (e.terrain) {
        const SceneTerrain& tr = *e.terrain;
        out << inner << "terrain: { ";
        if (!tr.heightmap_uri.empty()) {
            out << "heightmap_uri: " << escape_st_string(tr.heightmap_uri) << ", ";
        }
        out << "width: " << tr.width
            << ", depth: " << tr.depth
            << ", world_size_x: " << format_float(tr.world_size_x)
            << ", world_size_z: " << format_float(tr.world_size_z)
            << ", height_scale: " << format_float(tr.height_scale)
            << ", procedural_seed: " << tr.procedural_seed
            << ", procedural_octaves: " << tr.procedural_octaves
            << ", procedural_frequency: " << format_float(tr.procedural_frequency)
            << ", procedural_lacunarity: " << format_float(tr.procedural_lacunarity)
            << ", procedural_gain: " << format_float(tr.procedural_gain)
            << ", procedural_ridge: " << format_float(tr.procedural_ridge);
        if (tr.flat_center_radius > 0.0f || tr.flat_center_blend > 0.0f ||
            tr.flat_center_height != 0.0f ||
            tr.flat_center_xz.x != 0.0f || tr.flat_center_xz.y != 0.0f) {
            out << ", flat_center_radius: " << format_float(tr.flat_center_radius)
                << ", flat_center_blend: " << format_float(tr.flat_center_blend)
                << ", flat_center_height: " << format_float(tr.flat_center_height)
                << ", flat_center_xz: [" << format_float(tr.flat_center_xz.x) << ", "
                << format_float(tr.flat_center_xz.y) << "]";
        }
        out << ", rock_slope_deg: " << format_float(tr.rock_slope_deg)
            << ", snow_height_frac: " << format_float(tr.snow_height_frac)
            << ", dirt_height_frac: " << format_float(tr.dirt_height_frac)
            << ", layer_albedo: [" << format_f3(tr.layer_albedo[0]) << ", "
            << format_f3(tr.layer_albedo[1]) << ", " << format_f3(tr.layer_albedo[2]) << ", "
            << format_f3(tr.layer_albedo[3]) << "]"
            << ", layer_roughness: [" << format_float(tr.layer_roughness[0]) << ", "
            << format_float(tr.layer_roughness[1]) << ", " << format_float(tr.layer_roughness[2]) << ", "
            << format_float(tr.layer_roughness[3]) << "]"
            << ", layer_metallic: [" << format_float(tr.layer_metallic[0]) << ", "
            << format_float(tr.layer_metallic[1]) << ", " << format_float(tr.layer_metallic[2]) << ", "
            << format_float(tr.layer_metallic[3]) << "]"
            << ", layer_tiling: [" << format_float(tr.layer_tiling[0]) << ", "
            << format_float(tr.layer_tiling[1]) << ", " << format_float(tr.layer_tiling[2]) << ", "
            << format_float(tr.layer_tiling[3]) << "]";
        if (!tr.layer_albedo_uri[0].empty() || !tr.layer_albedo_uri[1].empty() ||
            !tr.layer_albedo_uri[2].empty() || !tr.layer_albedo_uri[3].empty()) {
            out << ", layer_albedo_uri: ["
                << escape_st_string(tr.layer_albedo_uri[0]) << ", "
                << escape_st_string(tr.layer_albedo_uri[1]) << ", "
                << escape_st_string(tr.layer_albedo_uri[2]) << ", "
                << escape_st_string(tr.layer_albedo_uri[3]) << "]";
        }
        out << ", lod_max_depth: " << tr.lod_max_depth
            << ", leaf_grid_cells: " << tr.leaf_grid_cells
            << ", lod_distance_scale: " << format_float(tr.lod_distance_scale)
            << ", geometric_error_threshold: " << format_float(tr.geometric_error_threshold)
            << ", skirt_depth: " << format_float(tr.skirt_depth)
            << ", visible: " << (tr.visible ? "true" : "false")
            << ", cast_shadows: " << (tr.cast_shadows ? "true" : "false")
            << ", enable_collider: " << (tr.enable_collider ? "true" : "false")
            << " }\n";
    }
    if (e.foliage) {
        const SceneFoliage& fl = *e.foliage;
        out << inner << "foliage: { ";
        if (!fl.foliage_uri.empty()) {
            out << "foliage_uri: " << escape_st_string(fl.foliage_uri) << ", ";
        }
        if (!fl.terrain_entity.empty()) {
            out << "terrain_entity: " << escape_st_string(fl.terrain_entity) << ", ";
        }
        out << "visible: " << (fl.visible ? "true" : "false")
            << ", cast_shadows: " << (fl.cast_shadows ? "true" : "false")
            << ", global_wind_strength: " << format_float(fl.global_wind_strength)
            << ", global_cull_scale: " << format_float(fl.global_cull_scale)
            << ", layers: [";
        for (size_t li = 0u; li < fl.layers.size(); ++li) {
            const SceneFoliageLayer& l = fl.layers[li];
            if (li > 0u) out << ", ";
            out << "{ name: " << escape_st_string(l.name)
                << ", mesh: " << escape_st_string(l.mesh)
                << ", albedo: " << format_f4(l.albedo)
                << ", roughness: " << format_float(l.roughness)
                << ", metallic: " << format_float(l.metallic)
                << ", alpha_cutoff: " << format_float(l.alpha_cutoff);
            if (!l.albedo_tex.empty()) {
                out << ", albedo_tex: " << escape_st_string(l.albedo_tex);
            }
            out << ", placement_mode: " << (l.placement_mode == 1u ? "\"jittered_grid\"" : "\"poisson_disk\"")
                << ", min_spacing: " << format_float(l.min_spacing)
                << ", density_scale: " << format_float(l.density_scale)
                << ", min_height: " << format_float(l.min_height)
                << ", max_height: " << format_float(l.max_height)
                << ", max_slope_deg: " << format_float(l.max_slope_deg)
                << ", splat_layer: " << l.splat_layer
                << ", min_splat_weight: " << format_float(l.min_splat_weight)
                << ", min_scale: " << format_float(l.min_scale)
                << ", max_scale: " << format_float(l.max_scale)
                << ", align_to_normal: " << format_float(l.align_to_normal)
                << ", wind_strength: " << format_float(l.wind_strength)
                << ", wind_frequency: " << format_float(l.wind_frequency)
                << ", cull_distance: " << format_float(l.cull_distance)
                << ", seed: " << l.seed
                << ", max_instances: " << l.max_instances
                << ", cast_shadows: " << (l.cast_shadows ? "true" : "false")
                << ", double_sided: " << (l.double_sided ? "true" : "false")
                << ", visible: " << (l.visible ? "true" : "false");
            if (!l.exclusion_boxes.empty()) {
                out << ", exclusion_boxes: [";
                for (size_t bi = 0u; bi < l.exclusion_boxes.size(); ++bi) {
                    if (bi > 0u) out << ", ";
                    out << "{ min: " << format_f3(l.exclusion_boxes[bi].min)
                        << ", max: " << format_f3(l.exclusion_boxes[bi].max) << " }";
                }
                out << "]";
            }
            if (l.density_map_width > 0u && l.density_map_height > 0u &&
                !l.density_map_values.empty()) {
                out << ", density_map_width: " << l.density_map_width
                    << ", density_map_height: " << l.density_map_height
                    << ", density_map_values: [";
                for (size_t di = 0u; di < l.density_map_values.size(); ++di) {
                    if (di > 0u) out << ", ";
                    out << format_float(l.density_map_values[di]);
                }
                out << "]";
            }
            out << " }";
        }
        out << "] }\n";
    }
    if (e.skeleton) {
        const SceneSkeleton& sk = *e.skeleton;
        out << inner << "skeleton: { uri: " << escape_st_string(sk.uri);
        if (!sk.anim_graph_uri.empty()) {
            out << ", anim_graph: " << escape_st_string(sk.anim_graph_uri);
        }
        out << ", clip: " << sk.clip
            << ", speed: " << format_float(sk.speed)
            << ", playing: " << (sk.playing ? "true" : "false")
            << ", looping: " << (sk.looping ? "true" : "false")
            << " }\n";
    }
    if (e.audio) {
        const SceneAudio& au = *e.audio;
        out << inner << "audio: { uri: " << escape_st_string(au.uri)
            << ", volume: " << format_float(au.volume)
            << ", pitch: " << format_float(au.pitch)
            << ", min_distance: " << format_float(au.min_distance)
            << ", max_distance: " << format_float(au.max_distance)
            << ", looping: " << (au.looping ? "true" : "false")
            << ", spatial: " << (au.spatial ? "true" : "false")
            << ", playing: " << (au.playing ? "true" : "false")
            << ", streamed: " << (au.streamed ? "true" : "false")
            << " }\n";
    }
    if (e.script) {
        const SceneScript& sc = *e.script;
        out << inner << "script: { uri: " << escape_st_string(sc.uri);
        if (!sc.kind.empty()) {
            out << ", kind: " << escape_st_string(sc.kind);
        }
        out << ", enabled: " << (sc.enabled ? "true" : "false")
            << " }\n";
    }
    if (e.network) {
        const SceneNetwork& net = *e.network;
        out << inner << "network: { net_id: " << net.net_id
            << ", owner_client_id: " << net.owner_client_id
            << ", interest_radius: " << format_float(net.interest_radius)
            << ", authority: " << static_cast<unsigned>(net.authority)
            << ", replicated: " << (net.replicated ? "true" : "false")
            << " }\n";
    }
    if (!e.custom_components.empty()) {
        JsonValue cc_obj = JsonValue::make_object();
        for (const auto& [cname, cprops] : e.custom_components) {
            cc_obj.set(cname, cprops);
        }
        out << inner << "custom_components: " << dump_json(cc_obj, 0) << "\n";
    }
    out << ind << "}\n";
}

void write_prefab_instance_dsl(std::ostringstream& out,
                               const ScenePrefabInstance& pi,
                               std::string_view indent) {
    const std::string ind(indent);
    const std::string inner = ind + "  ";
    out << ind << "prefab_instance " << escape_st_string(pi.name) << " {\n";
    if (pi.instance_id.is_valid()) {
        out << inner << "id: " << escape_st_string(pi.instance_id.to_string()) << "\n";
    }
    out << inner << "prefab: " << escape_st_string(pi.prefab_uri) << "\n";
    if (!pi.parent.empty()) {
        out << inner << "parent: " << escape_st_string(pi.parent) << "\n";
    }
    out << inner << "pos: " << format_f3(pi.pos)
        << ", rot: " << format_f3(pi.rot)
        << ", scale: " << format_f3(pi.scale) << "\n";
    for (const PrefabOverride& ov : pi.overrides) {
        write_override_dsl(out, ov, inner);
    }
    out << ind << "}\n";
}

} // namespace

Result<SceneDocument> parse_stscene(std::string_view src) {
    StSceneParser parser(src);
    return parser.parse();
}

Result<PrefabDocument> parse_stprefab(std::string_view src) {
    StSceneParser parser(src);
    return parser.parse_prefab();
}

Result<SceneDocument> load_stscene(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
#if defined(_WIN32)
    for (int attempt = 0; !ifs.is_open() && attempt < 15; ++attempt) {
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ifs.clear();
        ifs.open(path, std::ios::binary);
    }
#endif
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open scene file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close(); // on Windows, nobody can replace the file while it is open
    auto doc = parse_stscene(oss.str());
    if (!doc) {
        return std::unexpected(doc.error());
    }
    if (auto mst = migrate_scene_document(*doc); !mst) {
        return std::unexpected(mst.error());
    }
    return doc;
}

std::string format_stprefab(const PrefabDocument& doc) {
    std::ostringstream out;
    out << "prefab " << escape_st_string(doc.name) << " {\n";
    if (doc.schema_version >= 2u) {
        out << "  version: " << doc.schema_version << "\n";
    }
    if (!doc.base_uri.empty()) {
        out << "  base: " << escape_st_string(doc.base_uri) << "\n";
    }
    for (const PrefabOverride& ov : doc.base_overrides) {
        write_override_dsl(out, ov, "  ");
    }
    for (const SceneEntity& e : doc.entities) {
        write_entity_dsl(out, e, "  ");
    }
    for (const ScenePrefabInstance& pi : doc.prefab_instances) {
        write_prefab_instance_dsl(out, pi, "  ");
    }
    out << "}\n";
    return out.str();
}

std::string format_stscene(const SceneDocument& doc) {
    std::ostringstream out;
    out << "scene " << escape_st_string(doc.name) << " {\n";
    if (doc.schema_version >= 2u) {
        out << "  version: " << doc.schema_version << "\n";
    }
    out << "  settings { gravity: " << format_f3(doc.settings.gravity)
        << ", ambient: " << format_f3(doc.settings.ambient);
    if (!doc.settings.sky_hdr.empty()) {
        out << ", sky_hdr: " << escape_st_string(doc.settings.sky_hdr);
    }
    if (std::abs(doc.settings.ibl_intensity - 1.0f) > 1e-6f) {
        out << ", ibl_intensity: " << format_float(doc.settings.ibl_intensity);
    }
    if (doc.settings.fog_density > 0.0f) {
        out << ", fog_density: " << format_float(doc.settings.fog_density);
    }
    if (std::abs(doc.settings.fog_height_falloff - 0.15f) > 1e-6f) {
        out << ", fog_height_falloff: " << format_float(doc.settings.fog_height_falloff);
    }
    if (doc.settings.fog_start > 0.0f) {
        out << ", fog_start: " << format_float(doc.settings.fog_start);
    }
    if (doc.settings.fog_color != Float3{0.55f, 0.65f, 0.78f}) {
        out << ", fog_color: " << format_f3(doc.settings.fog_color);
    }
    if (!doc.settings.intro_sequence.empty()) {
        out << ", intro_sequence: " << escape_st_string(doc.settings.intro_sequence);
    }
    out << " }\n";

    for (const SceneCamera& cam : doc.cameras) {
        out << "  camera " << escape_st_string(cam.name)
            << " { pos: " << format_f3(cam.pos)
            << ", look_at: " << format_f3(cam.look_at)
            << ", fov: " << format_float(cam.fov)
            << ", near: " << format_float(cam.near_z)
            << ", far: " << format_float(cam.far_z)
            << ", primary: " << (cam.primary ? "true" : "false")
            << " }\n";
    }

    for (const SceneLight& l : doc.lights) {
        out << "  light " << escape_st_string(l.name)
            << " { type: " << l.type
            << ", dir: " << format_f3(l.dir);
        if (l.type != "directional" ||
            std::abs(l.pos.x) > 1e-6f || std::abs(l.pos.y) > 1e-6f || std::abs(l.pos.z) > 1e-6f) {
            out << ", pos: " << format_f3(l.pos);
        }
        out << ", color: " << format_f3(l.color)
            << ", intensity: " << format_float(l.intensity);
        if (l.range > 0.0f) {
            out << ", range: " << format_float(l.range);
        }
        if (l.type == "spot") {
            out << ", inner_cone: " << format_float(l.inner_cone_deg)
                << ", outer_cone: " << format_float(l.outer_cone_deg);
        }
        if (l.type == "area") {
            out << ", size: [" << format_float(l.size.x) << ", " << format_float(l.size.y) << "]";
            if (l.right != Float3{1.0f, 0.0f, 0.0f}) {
                out << ", right: " << format_f3(l.right);
            }
            if (l.up != Float3{0.0f, 1.0f, 0.0f}) {
                out << ", up: " << format_f3(l.up);
            }
        }
        if (l.type == "directional") {
            if (!l.cast_shadows) {
                out << ", cast_shadows: false";
            }
        } else if (l.cast_shadows) {
            out << ", cast_shadows: true";
        }
        out << " }\n";
    }

    for (const SceneEntity& e : doc.entities) {
        write_entity_dsl(out, e, "  ");
    }

    for (const ScenePrefabInstance& pi : doc.prefab_instances) {
        write_prefab_instance_dsl(out, pi, "  ");
    }

    out << "}\n";
    return out.str();
}

Status save_stscene(const std::filesystem::path& path, const SceneDocument& doc) {
    return save_stscene_atomic(path, doc, {}, nullptr, nullptr);
}

JsonValue entity_to_json(const SceneEntity& e) {
    JsonValue ej = JsonValue::make_object();
    if (e.id.is_valid()) {
        ej.set("id", e.id.to_string());
    }
    ej.set("name", e.name);
    if (!e.parent.empty()) {
        ej.set("parent", e.parent);
    }
    ej.set("pos", f3_to_json(e.pos));
    ej.set("rot", f3_to_json(e.rot));
    ej.set("scale", f3_to_json(e.scale));
    if (!e.mesh.empty()) {
        ej.set("mesh", e.mesh);
    }
    if (!e.material_graph_uri.empty()) {
        ej.set("material_graph", e.material_graph_uri);
    }
    ej.set("visible", e.visible);

    if (e.material) {
        JsonValue mj = JsonValue::make_object();
        mj.set("albedo", f4_to_json(e.material->albedo));
        mj.set("roughness", e.material->roughness);
        mj.set("metallic", e.material->metallic);
        mj.set("emissive", e.material->emissive);
        mj.set("flags", e.material->flags);
        if (!e.material->albedo_tex.empty()) mj.set("albedo_tex", e.material->albedo_tex);
        if (!e.material->normal_tex.empty()) mj.set("normal_tex", e.material->normal_tex);
        if (!e.material->orm_tex.empty()) mj.set("orm_tex", e.material->orm_tex);
        if (!e.material->emissive_tex.empty()) mj.set("emissive_tex", e.material->emissive_tex);
        if (!e.material->virtual_tex.empty()) mj.set("virtual_tex", e.material->virtual_tex);
        if (e.material->clearcoat > 0.0f) mj.set("clearcoat", e.material->clearcoat);
        if (std::abs(e.material->clearcoat_roughness - 0.1f) > 1e-6f) mj.set("clearcoat_roughness", e.material->clearcoat_roughness);
        if (e.material->sheen > 0.0f) mj.set("sheen", e.material->sheen);
        if (e.material->sheen_color != Float3{1.0f, 1.0f, 1.0f}) mj.set("sheen_color", f3_to_json(e.material->sheen_color));
        if (e.material->subsurface > 0.0f) mj.set("subsurface", e.material->subsurface);
        if (e.material->subsurface_color != Float3{1.0f, 0.35f, 0.25f}) mj.set("subsurface_color", f3_to_json(e.material->subsurface_color));
        if (e.material->alpha_mode != 0u) mj.set("alpha_mode", alpha_mode_to_string(e.material->alpha_mode));
        if (std::abs(e.material->alpha_cutoff - 0.5f) > 1e-6f) mj.set("alpha_cutoff", e.material->alpha_cutoff);
        if (e.material->emissive_color != Float3{0.0f, 0.0f, 0.0f}) mj.set("emissive_color", f3_to_json(e.material->emissive_color));
        ej.set("material", std::move(mj));
    }

    if (e.physics) {
        JsonValue pj = JsonValue::make_object();
        pj.set("body", body_type_to_string(e.physics->body));
        pj.set("mass", e.physics->mass);
        pj.set("shape", shape_type_to_string(e.physics->shape));
        pj.set("half_extents", f3_to_json(e.physics->half_extents));
        pj.set("radius", e.physics->radius);
        pj.set("half_height", e.physics->half_height);
        pj.set("plane_normal", f3_to_json(e.physics->plane_normal));
        pj.set("plane_offset", e.physics->plane_offset);
        pj.set("restitution", e.physics->restitution);
        pj.set("friction", e.physics->friction);
        pj.set("linear_damping", e.physics->linear_damping);
        pj.set("angular_damping", e.physics->angular_damping);
        pj.set("collision_layer", e.physics->collision_layer);
        pj.set("collision_mask", e.physics->collision_mask);
        pj.set("is_trigger", e.physics->is_trigger);
        pj.set("enable_ccd", e.physics->enable_ccd);
        ej.set("physics", std::move(pj));
    }
    if (e.character_controller) {
        JsonValue ccj = JsonValue::make_object();
        ccj.set("radius", e.character_controller->radius);
        ccj.set("half_height", e.character_controller->half_height);
        ccj.set("max_slope_deg", e.character_controller->max_slope_deg);
        ccj.set("step_height", e.character_controller->step_height);
        ccj.set("skin_width", e.character_controller->skin_width);
        ccj.set("collision_layer", e.character_controller->collision_layer);
        ccj.set("collision_mask", e.character_controller->collision_mask);
        ej.set("character_controller", std::move(ccj));
    }
    if (e.nav_agent) {
        JsonValue naj = JsonValue::make_object();
        naj.set("radius", e.nav_agent->radius);
        naj.set("height", e.nav_agent->height);
        naj.set("max_speed", e.nav_agent->max_speed);
        naj.set("max_acceleration", e.nav_agent->max_acceleration);
        naj.set("target", f3_to_json(e.nav_agent->target));
        naj.set("has_target", e.nav_agent->has_target);
        naj.set("enabled", e.nav_agent->enabled);
        ej.set("nav_agent", std::move(naj));
    }
    if (e.ai_agent) {
        JsonValue aij = JsonValue::make_object();
        if (!e.ai_agent->behavior_tree_uri.empty()) {
            aij.set("behavior_tree", e.ai_agent->behavior_tree_uri);
        }
        aij.set("sight_range", e.ai_agent->sight_range);
        aij.set("fov_deg", e.ai_agent->fov_deg);
        aij.set("eye_height", e.ai_agent->eye_height);
        aij.set("hearing_range", e.ai_agent->hearing_range);
        aij.set("hearing_threshold", e.ai_agent->hearing_threshold);
        aij.set("memory_duration", e.ai_agent->memory_duration_sec);
        aij.set("los_mask", e.ai_agent->los_collision_mask);
        aij.set("team", e.ai_agent->team_id);
        aij.set("patrol_a", f3_to_json(e.ai_agent->patrol_a));
        aij.set("patrol_b", f3_to_json(e.ai_agent->patrol_b));
        aij.set("has_patrol", e.ai_agent->has_patrol);
        aij.set("enabled", e.ai_agent->enabled);
        ej.set("ai_agent", std::move(aij));
    }
    if (e.cloth) {
        const SceneCloth& cl = *e.cloth;
        JsonValue clj = JsonValue::make_object();
        clj.set("cols", cl.cols);
        clj.set("rows", cl.rows);
        clj.set("width", cl.width);
        clj.set("height", cl.height);
        clj.set("bottom_width", cl.bottom_width);
        clj.set("pin_mode", cloth_pin_mode_to_string(cl.pin_mode));
        clj.set("stretch_compliance", cl.stretch_compliance);
        clj.set("shear_compliance", cl.shear_compliance);
        clj.set("bend_compliance", cl.bend_compliance);
        clj.set("tether_max_stretch", cl.tether_max_stretch);
        clj.set("damping", cl.damping);
        clj.set("drag_coeff", cl.drag_coeff);
        clj.set("lift_coeff", cl.lift_coeff);
        clj.set("wind_velocity", f3_to_json(cl.wind_velocity));
        clj.set("wind_turbulence", cl.wind_turbulence);
        clj.set("gravity_scale", cl.gravity_scale);
        clj.set("friction", cl.friction);
        clj.set("half_thickness", cl.half_thickness);
        clj.set("substeps", cl.substeps);
        clj.set("solver_iterations", cl.solver_iterations);
        clj.set("enable_self_collision", cl.enable_self_collision);
        clj.set("self_collision_thickness", cl.self_collision_thickness);
        clj.set("enable_tearing", cl.enable_tearing);
        clj.set("tear_strain_threshold", cl.tear_strain_threshold);
        if (!cl.skeleton_entity.empty()) clj.set("skeleton_entity", cl.skeleton_entity);
        if (!cl.attach_bone.empty()) clj.set("attach_bone", cl.attach_bone);
        clj.set("attach_offset", f3_to_json(cl.attach_offset));
        clj.set("collide_with_physics_world", cl.collide_with_physics_world);
        clj.set("collide_with_ground", cl.collide_with_ground);
        clj.set("ground_y", cl.ground_y);
        clj.set("has_body_capsule", cl.has_body_capsule);
        if (!cl.capsule_entity.empty()) clj.set("capsule_entity", cl.capsule_entity);
        clj.set("capsule_a", f3_to_json(cl.capsule_a));
        clj.set("capsule_b", f3_to_json(cl.capsule_b));
        clj.set("capsule_radius", cl.capsule_radius);
        clj.set("use_gpu_compute", cl.use_gpu_compute);
        clj.set("visible", cl.visible);
        clj.set("cast_shadows", cl.cast_shadows);
        clj.set("enabled", cl.enabled);
        ej.set("cloth", std::move(clj));
    }
    if (e.hair) {
        const SceneHair& hr = *e.hair;
        JsonValue hrj = JsonValue::make_object();
        hrj.set("guide_strand_count", hr.guide_strand_count);
        hrj.set("points_per_strand", hr.points_per_strand);
        hrj.set("child_strands_per_guide", hr.child_strands_per_guide);
        hrj.set("spline_subdivisions", hr.spline_subdivisions);
        hrj.set("strand_length", hr.strand_length);
        hrj.set("root_width", hr.root_width);
        hrj.set("tip_width", hr.tip_width);
        hrj.set("scalp_radius", hr.scalp_radius);
        hrj.set("clump_radius", hr.clump_radius);
        hrj.set("frizz_amplitude", hr.frizz_amplitude);
        hrj.set("stretch_compliance", hr.stretch_compliance);
        hrj.set("bend_compliance", hr.bend_compliance);
        hrj.set("lra_max_stretch", hr.lra_max_stretch);
        hrj.set("damping", hr.damping);
        hrj.set("friction", hr.friction);
        hrj.set("wind_velocity", f3_to_json(hr.wind_velocity));
        hrj.set("wind_turbulence", hr.wind_turbulence);
        hrj.set("gravity_scale", hr.gravity_scale);
        hrj.set("substeps", hr.substeps);
        hrj.set("solver_iterations", hr.solver_iterations);
        hrj.set("seed", hr.seed);
        hrj.set("root_color", f3_to_json(hr.root_color));
        hrj.set("tip_color", f3_to_json(hr.tip_color));
        hrj.set("roughness", hr.roughness);
        hrj.set("azimuthal_roughness", hr.azimuthal_roughness);
        hrj.set("shift_deg", hr.shift_deg);
        hrj.set("specular_intensity", hr.specular_intensity);
        hrj.set("secondary_specular_intensity", hr.secondary_specular_intensity);
        hrj.set("transmission_intensity", hr.transmission_intensity);
        hrj.set("root_ao", hr.root_ao);
        if (!hr.skeleton_entity.empty()) hrj.set("skeleton_entity", hr.skeleton_entity);
        if (!hr.scalp_bone.empty()) hrj.set("scalp_bone", hr.scalp_bone);
        hrj.set("scalp_offset", f3_to_json(hr.scalp_offset));
        hrj.set("has_head_capsule", hr.has_head_capsule);
        hrj.set("head_capsule_a", f3_to_json(hr.head_capsule_a));
        hrj.set("head_capsule_b", f3_to_json(hr.head_capsule_b));
        hrj.set("head_capsule_radius", hr.head_capsule_radius);
        hrj.set("has_shoulder_capsule", hr.has_shoulder_capsule);
        hrj.set("shoulder_capsule_a", f3_to_json(hr.shoulder_capsule_a));
        hrj.set("shoulder_capsule_b", f3_to_json(hr.shoulder_capsule_b));
        hrj.set("shoulder_capsule_radius", hr.shoulder_capsule_radius);
        hrj.set("use_gpu_compute", hr.use_gpu_compute);
        hrj.set("visible", hr.visible);
        hrj.set("cast_shadows", hr.cast_shadows);
        hrj.set("enabled", hr.enabled);
        ej.set("hair", std::move(hrj));
    }
    if (e.atmosphere) {
        const SceneAtmosphere& at = *e.atmosphere;
        JsonValue atj = JsonValue::make_object();
        atj.set("planet_radius_km", at.planet_radius_km);
        atj.set("atmosphere_height_km", at.atmosphere_height_km);
        atj.set("rayleigh_scattering_km", f3_to_json(at.rayleigh_scattering_km));
        atj.set("rayleigh_scale_height_km", at.rayleigh_scale_height_km);
        atj.set("mie_scattering_km", at.mie_scattering_km);
        atj.set("mie_absorption_km", at.mie_absorption_km);
        atj.set("mie_scale_height_km", at.mie_scale_height_km);
        atj.set("mie_anisotropy", at.mie_anisotropy);
        atj.set("ozone_absorption_km", f3_to_json(at.ozone_absorption_km));
        atj.set("ozone_center_altitude_km", at.ozone_center_altitude_km);
        atj.set("ozone_half_width_km", at.ozone_half_width_km);
        atj.set("ground_albedo", f3_to_json(at.ground_albedo));
        atj.set("sun_angular_radius_deg", at.sun_angular_radius_deg);
        atj.set("sun_illuminance", at.sun_illuminance);
        atj.set("aerial_perspective_strength", at.aerial_perspective_strength);
        atj.set("multi_scattering_factor", at.multi_scattering_factor);
        atj.set("aerial_max_distance_km", at.aerial_max_distance_km);
        atj.set("sun_elevation_deg", at.sun_elevation_deg);
        atj.set("sun_azimuth_deg", at.sun_azimuth_deg);
        atj.set("drive_directional_sun", at.drive_directional_sun);
        atj.set("enabled", at.enabled);
        ej.set("atmosphere", std::move(atj));
    }
    if (e.volumetric_clouds) {
        const SceneVolumetricClouds& vc = *e.volumetric_clouds;
        JsonValue vcj = JsonValue::make_object();
        vcj.set("altitude_bottom_m", vc.altitude_bottom_m);
        vcj.set("altitude_top_m", vc.altitude_top_m);
        vcj.set("coverage", vc.coverage);
        vcj.set("density", vc.density);
        vcj.set("silver_lining_g0", vc.silver_lining_g0);
        vcj.set("silver_lining_g1", vc.silver_lining_g1);
        vcj.set("phase_blend", vc.phase_blend);
        vcj.set("powder_strength", vc.powder_strength);
        vcj.set("multi_scatter_atten", vc.multi_scatter_atten);
        vcj.set("multi_scatter_contrib", vc.multi_scatter_contrib);
        vcj.set("multi_scatter_eccen", vc.multi_scatter_eccen);
        vcj.set("wind_velocity", f3_to_json(vc.wind_velocity));
        vcj.set("shadow_strength", vc.shadow_strength);
        vcj.set("shape_scale", vc.shape_scale);
        vcj.set("detail_scale", vc.detail_scale);
        vcj.set("weather_scale", vc.weather_scale);
        vcj.set("temporal_blend", vc.temporal_blend);
        vcj.set("noise_seed", vc.noise_seed);
        vcj.set("enabled", vc.enabled);
        ej.set("volumetric_clouds", std::move(vcj));
    }
    if (e.nav_obstacle) {
        JsonValue noj = JsonValue::make_object();
        noj.set("shape", e.nav_obstacle->shape == 1u ? "cylinder" : "box");
        noj.set("half_extents", f3_to_json(e.nav_obstacle->half_extents));
        noj.set("radius", e.nav_obstacle->radius);
        noj.set("height", e.nav_obstacle->height);
        noj.set("carve", e.nav_obstacle->carve);
        ej.set("nav_obstacle", std::move(noj));
    }
    if (e.particle_emitter) {
        const SceneParticleEmitter& pe = *e.particle_emitter;
        JsonValue pej = JsonValue::make_object();
        pej.set("seed", pe.seed);
        pej.set("max_particles", pe.max_particles);
        pej.set("spawn_rate", pe.spawn_rate);
        pej.set("burst_count", pe.burst_count);
        pej.set("burst_interval", pe.burst_interval);
        pej.set("lifetime_min", pe.lifetime_min);
        pej.set("lifetime_max", pe.lifetime_max);
        pej.set("shape", particle_shape_to_string(pe.shape));
        pej.set("shape_radius", pe.shape_radius);
        pej.set("cone_angle_deg", pe.cone_angle_deg);
        pej.set("box_extents", f3_to_json(pe.box_extents));
        pej.set("emit_direction", f3_to_json(pe.emit_direction));
        pej.set("speed_min", pe.speed_min);
        pej.set("speed_max", pe.speed_max);
        pej.set("spread_deg", pe.spread_deg);
        pej.set("gravity_scale", pe.gravity_scale);
        pej.set("drag", pe.drag);
        pej.set("angular_vel_min", pe.angular_vel_min);
        pej.set("angular_vel_max", pe.angular_vel_max);
        pej.set("space", particle_space_to_string(pe.space));
        pej.set("blend_mode", particle_blend_to_string(pe.blend_mode));
        pej.set("soft_fade_dist", pe.soft_fade_dist);

        const uint32_t ck = std::clamp(pe.color_key_count, 1u, 4u);
        JsonValue cc = JsonValue::make_array();
        JsonValue ct = JsonValue::make_array();
        for (uint32_t i = 0u; i < ck; ++i) {
            cc.push_back(f4_to_json(pe.color_keys[i]));
            ct.push_back(pe.color_times[i]);
        }
        pej.set("color_curve", std::move(cc));
        pej.set("color_times", std::move(ct));

        const uint32_t sk = std::clamp(pe.size_key_count, 1u, 4u);
        JsonValue sc = JsonValue::make_array();
        JsonValue st_arr = JsonValue::make_array();
        for (uint32_t i = 0u; i < sk; ++i) {
            sc.push_back(pe.size_keys[i]);
            st_arr.push_back(pe.size_times[i]);
        }
        pej.set("size_curve", std::move(sc));
        pej.set("size_times", std::move(st_arr));

        pej.set("sub_emitter_trigger", sub_trigger_to_string(pe.sub_emitter_trigger));
        pej.set("sub_emitter_count", pe.sub_emitter_count);
        pej.set("sub_emitter_speed_min", pe.sub_emitter_speed_min);
        pej.set("sub_emitter_speed_max", pe.sub_emitter_speed_max);
        pej.set("sub_emitter_lifetime_min", pe.sub_emitter_lifetime_min);
        pej.set("sub_emitter_lifetime_max", pe.sub_emitter_lifetime_max);
        pej.set("sub_emitter_size_start", pe.sub_emitter_size_start);
        pej.set("sub_emitter_size_end", pe.sub_emitter_size_end);
        pej.set("sub_emitter_color_start", f4_to_json(pe.sub_emitter_color_start));
        pej.set("sub_emitter_color_end", f4_to_json(pe.sub_emitter_color_end));
        pej.set("sub_emitter_gravity_scale", pe.sub_emitter_gravity_scale);
        pej.set("sub_emitter_drag", pe.sub_emitter_drag);
        if (!pe.sub_emitter_target.empty()) pej.set("sub_emitter_target", pe.sub_emitter_target);

        pej.set("ribbon_enabled", pe.ribbon_enabled);
        pej.set("ribbon_max_points", pe.ribbon_max_points);
        pej.set("ribbon_lifetime", pe.ribbon_lifetime);
        pej.set("ribbon_min_dist", pe.ribbon_min_dist);
        pej.set("ribbon_width_start", pe.ribbon_width_start);
        pej.set("ribbon_width_end", pe.ribbon_width_end);
        pej.set("ribbon_color_start", f4_to_json(pe.ribbon_color_start));
        pej.set("ribbon_color_end", f4_to_json(pe.ribbon_color_end));

        if (!pe.texture_uri.empty()) pej.set("texture_uri", pe.texture_uri);
        if (!pe.vfx_uri.empty()) pej.set("vfx_uri", pe.vfx_uri);
        pej.set("looping", pe.looping);
        pej.set("enabled", pe.enabled);
        pej.set("use_gpu_compute", pe.use_gpu_compute);
        ej.set("particle_emitter", std::move(pej));
    }
    if (e.terrain) {
        const SceneTerrain& tr = *e.terrain;
        JsonValue tj = JsonValue::make_object();
        if (!tr.heightmap_uri.empty()) tj.set("heightmap_uri", tr.heightmap_uri);
        tj.set("width", tr.width);
        tj.set("depth", tr.depth);
        tj.set("world_size_x", tr.world_size_x);
        tj.set("world_size_z", tr.world_size_z);
        tj.set("height_scale", tr.height_scale);
        tj.set("procedural_seed", tr.procedural_seed);
        tj.set("procedural_octaves", tr.procedural_octaves);
        tj.set("procedural_frequency", tr.procedural_frequency);
        tj.set("procedural_lacunarity", tr.procedural_lacunarity);
        tj.set("procedural_gain", tr.procedural_gain);
        tj.set("procedural_ridge", tr.procedural_ridge);
        tj.set("flat_center_radius", tr.flat_center_radius);
        tj.set("flat_center_blend", tr.flat_center_blend);
        tj.set("flat_center_height", tr.flat_center_height);
        tj.set("flat_center_xz", f2_to_json(tr.flat_center_xz));
        tj.set("rock_slope_deg", tr.rock_slope_deg);
        tj.set("snow_height_frac", tr.snow_height_frac);
        tj.set("dirt_height_frac", tr.dirt_height_frac);
        JsonValue la = JsonValue::make_array();
        JsonValue lr = JsonValue::make_array();
        JsonValue lm = JsonValue::make_array();
        JsonValue lt = JsonValue::make_array();
        JsonValue lu = JsonValue::make_array();
        for (uint32_t i = 0u; i < 4u; ++i) {
            la.push_back(f3_to_json(tr.layer_albedo[i]));
            lr.push_back(tr.layer_roughness[i]);
            lm.push_back(tr.layer_metallic[i]);
            lt.push_back(tr.layer_tiling[i]);
            lu.push_back(tr.layer_albedo_uri[i]);
        }
        tj.set("layer_albedo", std::move(la));
        tj.set("layer_roughness", std::move(lr));
        tj.set("layer_metallic", std::move(lm));
        tj.set("layer_tiling", std::move(lt));
        tj.set("layer_albedo_uri", std::move(lu));
        tj.set("lod_max_depth", tr.lod_max_depth);
        tj.set("leaf_grid_cells", tr.leaf_grid_cells);
        tj.set("lod_distance_scale", tr.lod_distance_scale);
        tj.set("geometric_error_threshold", tr.geometric_error_threshold);
        tj.set("skirt_depth", tr.skirt_depth);
        tj.set("visible", tr.visible);
        tj.set("cast_shadows", tr.cast_shadows);
        tj.set("enable_collider", tr.enable_collider);
        ej.set("terrain", std::move(tj));
    }
    if (e.foliage) {
        const SceneFoliage& fl = *e.foliage;
        JsonValue fj = JsonValue::make_object();
        if (!fl.foliage_uri.empty()) fj.set("foliage_uri", fl.foliage_uri);
        if (!fl.terrain_entity.empty()) fj.set("terrain_entity", fl.terrain_entity);
        fj.set("visible", fl.visible);
        fj.set("cast_shadows", fl.cast_shadows);
        fj.set("global_wind_strength", fl.global_wind_strength);
        fj.set("global_cull_scale", fl.global_cull_scale);
        JsonValue layers_arr = JsonValue::make_array();
        for (const SceneFoliageLayer& l : fl.layers) {
            JsonValue lj = JsonValue::make_object();
            lj.set("name", l.name);
            lj.set("mesh", l.mesh);
            lj.set("albedo", f4_to_json(l.albedo));
            lj.set("roughness", l.roughness);
            lj.set("metallic", l.metallic);
            lj.set("alpha_cutoff", l.alpha_cutoff);
            if (!l.albedo_tex.empty()) lj.set("albedo_tex", l.albedo_tex);
            lj.set("placement_mode", l.placement_mode == 1u ? "jittered_grid" : "poisson_disk");
            lj.set("min_spacing", l.min_spacing);
            lj.set("density_scale", l.density_scale);
            lj.set("min_height", l.min_height);
            lj.set("max_height", l.max_height);
            lj.set("max_slope_deg", l.max_slope_deg);
            lj.set("splat_layer", static_cast<int64_t>(l.splat_layer));
            lj.set("min_splat_weight", l.min_splat_weight);
            lj.set("min_scale", l.min_scale);
            lj.set("max_scale", l.max_scale);
            lj.set("align_to_normal", l.align_to_normal);
            lj.set("wind_strength", l.wind_strength);
            lj.set("wind_frequency", l.wind_frequency);
            lj.set("cull_distance", l.cull_distance);
            lj.set("seed", l.seed);
            lj.set("max_instances", l.max_instances);
            lj.set("cast_shadows", l.cast_shadows);
            lj.set("double_sided", l.double_sided);
            lj.set("visible", l.visible);
            if (!l.exclusion_boxes.empty()) {
                JsonValue ex_arr = JsonValue::make_array();
                for (const auto& b : l.exclusion_boxes) {
                    JsonValue bj = JsonValue::make_object();
                    bj.set("min", f3_to_json(b.min));
                    bj.set("max", f3_to_json(b.max));
                    ex_arr.push_back(std::move(bj));
                }
                lj.set("exclusion_boxes", std::move(ex_arr));
            }
            if (l.density_map_width > 0u && l.density_map_height > 0u &&
                !l.density_map_values.empty()) {
                lj.set("density_map_width", l.density_map_width);
                lj.set("density_map_height", l.density_map_height);
                JsonValue dvals = JsonValue::make_array();
                for (float dv : l.density_map_values) {
                    dvals.push_back(dv);
                }
                lj.set("density_map_values", std::move(dvals));
            }
            layers_arr.push_back(std::move(lj));
        }
        fj.set("layers", std::move(layers_arr));
        ej.set("foliage", std::move(fj));
    }
    if (e.skeleton) {
        JsonValue skj = JsonValue::make_object();
        skj.set("uri", e.skeleton->uri);
        if (!e.skeleton->anim_graph_uri.empty()) {
            skj.set("anim_graph", e.skeleton->anim_graph_uri);
        }
        skj.set("clip", e.skeleton->clip);
        skj.set("speed", e.skeleton->speed);
        skj.set("playing", e.skeleton->playing);
        skj.set("looping", e.skeleton->looping);
        ej.set("skeleton", std::move(skj));
    }
    if (e.audio) {
        JsonValue auj = JsonValue::make_object();
        auj.set("uri", e.audio->uri);
        auj.set("volume", e.audio->volume);
        auj.set("pitch", e.audio->pitch);
        auj.set("min_distance", e.audio->min_distance);
        auj.set("max_distance", e.audio->max_distance);
        auj.set("looping", e.audio->looping);
        auj.set("spatial", e.audio->spatial);
        auj.set("playing", e.audio->playing);
        auj.set("streamed", e.audio->streamed);
        ej.set("audio", std::move(auj));
    }
    if (e.script) {
        JsonValue scj = JsonValue::make_object();
        scj.set("uri", e.script->uri);
        if (!e.script->kind.empty()) scj.set("kind", e.script->kind);
        scj.set("enabled", e.script->enabled);
        ej.set("script", std::move(scj));
    }
    if (e.network) {
        JsonValue nj = JsonValue::make_object();
        nj.set("net_id", e.network->net_id);
        nj.set("owner_client_id", e.network->owner_client_id);
        nj.set("interest_radius", e.network->interest_radius);
        nj.set("authority", static_cast<uint32_t>(e.network->authority));
        nj.set("replicated", e.network->replicated);
        ej.set("network", std::move(nj));
    }
    if (!e.custom_components.empty()) {
        JsonValue ccj = JsonValue::make_object();
        for (const auto& [cname, cprops] : e.custom_components) {
            ccj.set(cname, cprops);
        }
        ej.set("custom_components", std::move(ccj));
    }
    return ej;
}

Result<SceneEntity> entity_from_json(const JsonValue& ej) {
    if (!ej.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Entity JSON entry must be object"));
    }
    SceneEntity e;
    if (const auto* v = ej.find("id"); v && v->is_string() && !v->string_val.empty()) {
        auto id_res = EntityId::parse(v->string_val);
        if (!id_res) return std::unexpected(id_res.error());
        e.id = *id_res;
    }
    if (const auto* v = ej.find("name"); v && v->is_string()) e.name = v->string_val;
    if (const auto* v = ej.find("parent"); v && v->is_string()) e.parent = v->string_val;
    if (const auto* v = ej.find("pos")) {
        auto r = json_to_f3(v, "entity.pos");
        if (!r) return std::unexpected(r.error());
        e.pos = *r;
    }
    if (const auto* v = ej.find("rot")) {
        auto r = json_to_f3(v, "entity.rot");
        if (!r) return std::unexpected(r.error());
        e.rot = *r;
    }
    if (const auto* v = ej.find("scale")) {
        auto r = json_to_f3(v, "entity.scale");
        if (!r) return std::unexpected(r.error());
        e.scale = *r;
    }
    if (const auto* v = ej.find("mesh"); v && v->is_string()) e.mesh = v->string_val;
    if (const auto* v = ej.find("material_graph"); v && v->is_string()) e.material_graph_uri = v->string_val;
    if (const auto* v = ej.find("visible"); v && v->is_bool()) e.visible = v->bool_val;

    if (const auto* mj = ej.find("material"); mj && mj->is_object()) {
        SceneMaterial m;
        if (const auto* v = mj->find("albedo")) {
            auto r = json_to_f4(v, "material.albedo");
            if (!r) return std::unexpected(r.error());
            m.albedo = *r;
        }
        if (const auto* v = mj->find("roughness"); v) {
            auto r = json_to_f1(v, "material.roughness");
            if (!r) return std::unexpected(r.error());
            m.roughness = *r;
        }
        if (const auto* v = mj->find("metallic"); v) {
            auto r = json_to_f1(v, "material.metallic");
            if (!r) return std::unexpected(r.error());
            m.metallic = *r;
        }
        if (const auto* v = mj->find("emissive"); v) {
            auto r = json_to_f1(v, "material.emissive");
            if (!r) return std::unexpected(r.error());
            m.emissive = *r;
        }
        if (const auto* v = mj->find("flags"); v && v->is_number()) {
            m.flags = static_cast<uint32_t>(v->number_val);
        }
        if (const auto* v = mj->find("albedo_tex"); v && v->is_string()) m.albedo_tex = v->string_val;
        if (const auto* v = mj->find("normal_tex"); v && v->is_string()) m.normal_tex = v->string_val;
        if (const auto* v = mj->find("orm_tex"); v && v->is_string()) m.orm_tex = v->string_val;
        if (const auto* v = mj->find("emissive_tex"); v && v->is_string()) m.emissive_tex = v->string_val;
        if (const auto* v = mj->find("virtual_tex"); v && v->is_string()) m.virtual_tex = v->string_val;
        if (const auto* v = mj->find("clearcoat"); v) {
            auto r = json_to_f1(v, "material.clearcoat");
            if (!r) return std::unexpected(r.error());
            m.clearcoat = *r;
        }
        if (const auto* v = mj->find("clearcoat_roughness"); v) {
            auto r = json_to_f1(v, "material.clearcoat_roughness");
            if (!r) return std::unexpected(r.error());
            m.clearcoat_roughness = *r;
        }
        if (const auto* v = mj->find("sheen"); v) {
            auto r = json_to_f1(v, "material.sheen");
            if (!r) return std::unexpected(r.error());
            m.sheen = *r;
        }
        if (const auto* v = mj->find("sheen_color"); v) {
            auto r = json_to_f3(v, "material.sheen_color");
            if (!r) return std::unexpected(r.error());
            m.sheen_color = *r;
        }
        if (const auto* v = mj->find("subsurface"); v) {
            auto r = json_to_f1(v, "material.subsurface");
            if (!r) return std::unexpected(r.error());
            m.subsurface = *r;
        }
        if (const auto* v = mj->find("subsurface_color"); v) {
            auto r = json_to_f3(v, "material.subsurface_color");
            if (!r) return std::unexpected(r.error());
            m.subsurface_color = *r;
        }
        if (const auto* v = mj->find("alpha_mode"); v) {
            auto r = json_to_alpha_mode(v);
            if (!r) return std::unexpected(r.error());
            m.alpha_mode = *r;
        }
        if (const auto* v = mj->find("alpha_cutoff"); v) {
            auto r = json_to_f1(v, "material.alpha_cutoff");
            if (!r) return std::unexpected(r.error());
            m.alpha_cutoff = *r;
        }
        if (const auto* v = mj->find("emissive_color"); v) {
            auto r = json_to_f3(v, "material.emissive_color");
            if (!r) return std::unexpected(r.error());
            m.emissive_color = *r;
        }
        e.material = m;
    }

    if (const auto* pj = ej.find("physics"); pj && pj->is_object()) {
        ScenePhysics p;
        if (const auto* v = pj->find("body"); v && v->is_string()) {
            auto bt = body_type_from_string(v->string_val);
            if (!bt) return std::unexpected(bt.error());
            p.body = *bt;
        }
        if (const auto* v = pj->find("shape"); v && v->is_string()) {
            auto st = shape_type_from_string(v->string_val);
            if (!st) return std::unexpected(st.error());
            p.shape = *st;
        }
        if (const auto* v = pj->find("mass"); v) {
            auto r = json_to_f1(v, "physics.mass");
            if (!r) return std::unexpected(r.error());
            p.mass = *r;
        }
        if (const auto* v = pj->find("restitution"); v) {
            auto r = json_to_f1(v, "physics.restitution");
            if (!r) return std::unexpected(r.error());
            p.restitution = *r;
        }
        if (const auto* v = pj->find("friction"); v) {
            auto r = json_to_f1(v, "physics.friction");
            if (!r) return std::unexpected(r.error());
            p.friction = *r;
        }
        if (const auto* v = pj->find("linear_damping"); v) {
            auto r = json_to_f1(v, "physics.linear_damping");
            if (!r) return std::unexpected(r.error());
            p.linear_damping = *r;
        }
        if (const auto* v = pj->find("angular_damping"); v) {
            auto r = json_to_f1(v, "physics.angular_damping");
            if (!r) return std::unexpected(r.error());
            p.angular_damping = *r;
        }
        if (const auto* v = pj->find("half_extents")) {
            auto r = json_to_f3(v, "physics.half_extents");
            if (!r) return std::unexpected(r.error());
            p.half_extents = *r;
        }
        if (const auto* v = pj->find("radius"); v) {
            auto r = json_to_f1(v, "physics.radius");
            if (!r) return std::unexpected(r.error());
            p.radius = *r;
        }
        if (const auto* v = pj->find("half_height"); v) {
            auto r = json_to_f1(v, "physics.half_height");
            if (!r) return std::unexpected(r.error());
            p.half_height = *r;
        }
        if (const auto* v = pj->find("plane_normal")) {
            auto r = json_to_f3(v, "physics.plane_normal");
            if (!r) return std::unexpected(r.error());
            p.plane_normal = *r;
        }
        if (const auto* v = pj->find("plane_offset"); v) {
            auto r = json_to_f1(v, "physics.plane_offset");
            if (!r) return std::unexpected(r.error());
            p.plane_offset = *r;
        }
        if (const auto* v = pj->find("collision_layer"); v && v->is_number()) {
            p.collision_layer = static_cast<uint32_t>(std::clamp(v->number_val, 0.0, 4294967295.0));
        }
        if (const auto* v = pj->find("collision_mask"); v && v->is_number()) {
            p.collision_mask = static_cast<uint32_t>(std::clamp(v->number_val, 0.0, 4294967295.0));
        }
        if (const auto* v = pj->find("is_trigger"); v && v->is_bool()) {
            p.is_trigger = v->bool_val;
        }
        if (const auto* v = pj->find("enable_ccd"); v && v->is_bool()) {
            p.enable_ccd = v->bool_val;
        }
        e.physics = p;
    }
    if (const auto* ccj = ej.find("character_controller"); ccj && ccj->is_object()) {
        SceneCharacterController cc;
        if (const auto* v = ccj->find("radius"); v) {
            auto r = json_to_f1(v, "character_controller.radius");
            if (!r) return std::unexpected(r.error());
            cc.radius = *r;
        }
        if (const auto* v = ccj->find("half_height"); v) {
            auto r = json_to_f1(v, "character_controller.half_height");
            if (!r) return std::unexpected(r.error());
            cc.half_height = *r;
        }
        if (const auto* v = ccj->find("max_slope_deg"); v) {
            auto r = json_to_f1(v, "character_controller.max_slope_deg");
            if (!r) return std::unexpected(r.error());
            cc.max_slope_deg = *r;
        }
        if (const auto* v = ccj->find("step_height"); v) {
            auto r = json_to_f1(v, "character_controller.step_height");
            if (!r) return std::unexpected(r.error());
            cc.step_height = *r;
        }
        if (const auto* v = ccj->find("skin_width"); v) {
            auto r = json_to_f1(v, "character_controller.skin_width");
            if (!r) return std::unexpected(r.error());
            cc.skin_width = *r;
        }
        if (const auto* v = ccj->find("collision_layer"); v && v->is_number()) {
            cc.collision_layer = static_cast<uint32_t>(std::clamp(v->number_val, 0.0, 4294967295.0));
        }
        if (const auto* v = ccj->find("collision_mask"); v && v->is_number()) {
            cc.collision_mask = static_cast<uint32_t>(std::clamp(v->number_val, 0.0, 4294967295.0));
        }
        e.character_controller = cc;
    }
    if (const auto* naj = ej.find("nav_agent"); naj && naj->is_object()) {
        SceneNavAgent na;
        if (const auto* v = naj->find("radius"); v) {
            auto r = json_to_f1(v, "nav_agent.radius");
            if (!r) return std::unexpected(r.error());
            na.radius = *r;
        }
        if (const auto* v = naj->find("height"); v) {
            auto r = json_to_f1(v, "nav_agent.height");
            if (!r) return std::unexpected(r.error());
            na.height = *r;
        }
        if (const auto* v = naj->find("max_speed"); v) {
            auto r = json_to_f1(v, "nav_agent.max_speed");
            if (!r) return std::unexpected(r.error());
            na.max_speed = *r;
        }
        if (const auto* v = naj->find("max_acceleration"); v) {
            auto r = json_to_f1(v, "nav_agent.max_acceleration");
            if (!r) return std::unexpected(r.error());
            na.max_acceleration = *r;
        }
        if (const auto* v = naj->find("target"); v) {
            auto r = json_to_f3(v, "nav_agent.target");
            if (!r) return std::unexpected(r.error());
            na.target = *r;
            na.has_target = true;
        }
        if (const auto* v = naj->find("has_target"); v && v->is_bool()) {
            na.has_target = v->bool_val;
        }
        if (const auto* v = naj->find("enabled"); v && v->is_bool()) {
            na.enabled = v->bool_val;
        }
        e.nav_agent = na;
    }
    if (const auto* aij = ej.find("ai_agent"); aij && aij->is_object()) {
        SceneAiAgent ai;
        if (const auto* v = aij->find("behavior_tree"); v && v->is_string()) {
            ai.behavior_tree_uri = v->string_val;
        }
        if (const auto* v = aij->find("sight_range"); v) {
            auto r = json_to_f1(v, "ai_agent.sight_range");
            if (!r) return std::unexpected(r.error());
            ai.sight_range = *r;
        }
        if (const auto* v = aij->find("fov_deg"); v) {
            auto r = json_to_f1(v, "ai_agent.fov_deg");
            if (!r) return std::unexpected(r.error());
            ai.fov_deg = *r;
        }
        if (const auto* v = aij->find("eye_height"); v) {
            auto r = json_to_f1(v, "ai_agent.eye_height");
            if (!r) return std::unexpected(r.error());
            ai.eye_height = *r;
        }
        if (const auto* v = aij->find("hearing_range"); v) {
            auto r = json_to_f1(v, "ai_agent.hearing_range");
            if (!r) return std::unexpected(r.error());
            ai.hearing_range = *r;
        }
        if (const auto* v = aij->find("hearing_threshold"); v) {
            auto r = json_to_f1(v, "ai_agent.hearing_threshold");
            if (!r) return std::unexpected(r.error());
            ai.hearing_threshold = *r;
        }
        if (const auto* v = aij->find("memory_duration"); v) {
            auto r = json_to_f1(v, "ai_agent.memory_duration");
            if (!r) return std::unexpected(r.error());
            ai.memory_duration_sec = *r;
        }
        if (const auto* v = aij->find("los_mask"); v) {
            if (!v->is_number() || !std::isfinite(v->number_val) ||
                v->number_val < 0.0 ||
                v->number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
                std::floor(v->number_val) != v->number_val) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid uint32 ai_agent.los_mask"));
            }
            ai.los_collision_mask = static_cast<uint32_t>(v->number_val);
        }
        if (const auto* v = aij->find("team"); v) {
            if (!v->is_number() || !std::isfinite(v->number_val) ||
                v->number_val < 0.0 ||
                v->number_val > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
                std::floor(v->number_val) != v->number_val) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid uint32 ai_agent.team"));
            }
            ai.team_id = static_cast<uint32_t>(v->number_val);
        }
        if (const auto* v = aij->find("patrol_a"); v) {
            auto r = json_to_f3(v, "ai_agent.patrol_a");
            if (!r) return std::unexpected(r.error());
            ai.patrol_a = *r;
            ai.has_patrol = true;
        }
        if (const auto* v = aij->find("patrol_b"); v) {
            auto r = json_to_f3(v, "ai_agent.patrol_b");
            if (!r) return std::unexpected(r.error());
            ai.patrol_b = *r;
            ai.has_patrol = true;
        }
        if (const auto* v = aij->find("has_patrol"); v && v->is_bool()) {
            ai.has_patrol = v->bool_val;
        }
        if (const auto* v = aij->find("enabled"); v && v->is_bool()) {
            ai.enabled = v->bool_val;
        }
        e.ai_agent = std::move(ai);
    }
    if (const auto* clj = ej.find("cloth"); clj && clj->is_object()) {
        SceneCloth cl;
        auto read_u32 = [&](const char* k, uint32_t& dst) -> Status {
            if (const auto* v = clj->find(k)) {
                if (!v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0) {
                    return std::unexpected(make_error(ErrorCode::ParseError, std::string("Invalid cloth.") + k));
                }
                dst = static_cast<uint32_t>(v->number_val);
            }
            return {};
        };
        auto read_f = [&](const char* k, float& dst) -> Status {
            if (const auto* v = clj->find(k)) {
                auto r = json_to_f1(v, std::string("cloth.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        auto read_f3 = [&](const char* k, Float3& dst) -> Status {
            if (const auto* v = clj->find(k)) {
                auto r = json_to_f3(v, std::string("cloth.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        if (auto st = read_u32("cols", cl.cols); !st) return std::unexpected(st.error());
        if (auto st = read_u32("rows", cl.rows); !st) return std::unexpected(st.error());
        if (auto st = read_f("width", cl.width); !st) return std::unexpected(st.error());
        if (auto st = read_f("height", cl.height); !st) return std::unexpected(st.error());
        cl.bottom_width = cl.width;
        if (auto st = read_f("bottom_width", cl.bottom_width); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("pin_mode"); v && v->is_string()) {
            auto pm = cloth_pin_mode_from_string(v->string_val);
            if (!pm) return std::unexpected(pm.error());
            cl.pin_mode = *pm;
        }
        if (auto st = read_f("stretch_compliance", cl.stretch_compliance); !st) return std::unexpected(st.error());
        if (auto st = read_f("shear_compliance", cl.shear_compliance); !st) return std::unexpected(st.error());
        if (auto st = read_f("bend_compliance", cl.bend_compliance); !st) return std::unexpected(st.error());
        if (auto st = read_f("tether_max_stretch", cl.tether_max_stretch); !st) return std::unexpected(st.error());
        if (auto st = read_f("damping", cl.damping); !st) return std::unexpected(st.error());
        if (auto st = read_f("drag_coeff", cl.drag_coeff); !st) return std::unexpected(st.error());
        if (auto st = read_f("lift_coeff", cl.lift_coeff); !st) return std::unexpected(st.error());
        if (auto st = read_f3("wind_velocity", cl.wind_velocity); !st) return std::unexpected(st.error());
        if (auto st = read_f("wind_turbulence", cl.wind_turbulence); !st) return std::unexpected(st.error());
        if (auto st = read_f("gravity_scale", cl.gravity_scale); !st) return std::unexpected(st.error());
        if (auto st = read_f("friction", cl.friction); !st) return std::unexpected(st.error());
        if (auto st = read_f("half_thickness", cl.half_thickness); !st) return std::unexpected(st.error());
        if (auto st = read_u32("substeps", cl.substeps); !st) return std::unexpected(st.error());
        if (auto st = read_u32("solver_iterations", cl.solver_iterations); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("enable_self_collision"); v && v->is_bool()) cl.enable_self_collision = v->bool_val;
        if (auto st = read_f("self_collision_thickness", cl.self_collision_thickness); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("enable_tearing"); v && v->is_bool()) cl.enable_tearing = v->bool_val;
        if (auto st = read_f("tear_strain_threshold", cl.tear_strain_threshold); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("skeleton_entity"); v && v->is_string()) cl.skeleton_entity = v->string_val;
        if (const auto* v = clj->find("attach_bone"); v && v->is_string()) cl.attach_bone = v->string_val;
        if (auto st = read_f3("attach_offset", cl.attach_offset); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("collide_with_physics_world"); v && v->is_bool()) cl.collide_with_physics_world = v->bool_val;
        if (const auto* v = clj->find("collide_with_ground"); v && v->is_bool()) cl.collide_with_ground = v->bool_val;
        if (auto st = read_f("ground_y", cl.ground_y); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("has_body_capsule"); v && v->is_bool()) cl.has_body_capsule = v->bool_val;
        if (const auto* v = clj->find("capsule_entity"); v && v->is_string()) cl.capsule_entity = v->string_val;
        if (auto st = read_f3("capsule_a", cl.capsule_a); !st) return std::unexpected(st.error());
        if (auto st = read_f3("capsule_b", cl.capsule_b); !st) return std::unexpected(st.error());
        if (auto st = read_f("capsule_radius", cl.capsule_radius); !st) return std::unexpected(st.error());
        if (const auto* v = clj->find("use_gpu_compute"); v && v->is_bool()) cl.use_gpu_compute = v->bool_val;
        if (const auto* v = clj->find("visible"); v && v->is_bool()) cl.visible = v->bool_val;
        if (const auto* v = clj->find("cast_shadows"); v && v->is_bool()) cl.cast_shadows = v->bool_val;
        if (const auto* v = clj->find("enabled"); v && v->is_bool()) cl.enabled = v->bool_val;
        e.cloth = std::move(cl);
    }
    if (const auto* hrj = ej.find("hair"); hrj && hrj->is_object()) {
        SceneHair hr;
        auto read_u32 = [&](const char* k, uint32_t& dst) -> Status {
            if (const auto* v = hrj->find(k)) {
                if (!v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0) {
                    return std::unexpected(make_error(ErrorCode::ParseError, std::string("Invalid hair.") + k));
                }
                dst = static_cast<uint32_t>(v->number_val);
            }
            return {};
        };
        auto read_f = [&](const char* k, float& dst) -> Status {
            if (const auto* v = hrj->find(k)) {
                auto r = json_to_f1(v, std::string("hair.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        auto read_f3 = [&](const char* k, Float3& dst) -> Status {
            if (const auto* v = hrj->find(k)) {
                auto r = json_to_f3(v, std::string("hair.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        if (auto st = read_u32("guide_strand_count", hr.guide_strand_count); !st) return std::unexpected(st.error());
        if (auto st = read_u32("points_per_strand", hr.points_per_strand); !st) return std::unexpected(st.error());
        if (auto st = read_u32("child_strands_per_guide", hr.child_strands_per_guide); !st) return std::unexpected(st.error());
        if (auto st = read_u32("spline_subdivisions", hr.spline_subdivisions); !st) return std::unexpected(st.error());
        if (auto st = read_f("strand_length", hr.strand_length); !st) return std::unexpected(st.error());
        if (auto st = read_f("root_width", hr.root_width); !st) return std::unexpected(st.error());
        if (auto st = read_f("tip_width", hr.tip_width); !st) return std::unexpected(st.error());
        if (auto st = read_f("scalp_radius", hr.scalp_radius); !st) return std::unexpected(st.error());
        if (auto st = read_f("clump_radius", hr.clump_radius); !st) return std::unexpected(st.error());
        if (auto st = read_f("frizz_amplitude", hr.frizz_amplitude); !st) return std::unexpected(st.error());
        if (auto st = read_f("stretch_compliance", hr.stretch_compliance); !st) return std::unexpected(st.error());
        if (auto st = read_f("bend_compliance", hr.bend_compliance); !st) return std::unexpected(st.error());
        if (auto st = read_f("lra_max_stretch", hr.lra_max_stretch); !st) return std::unexpected(st.error());
        if (auto st = read_f("damping", hr.damping); !st) return std::unexpected(st.error());
        if (auto st = read_f("friction", hr.friction); !st) return std::unexpected(st.error());
        if (auto st = read_f3("wind_velocity", hr.wind_velocity); !st) return std::unexpected(st.error());
        if (auto st = read_f("wind_turbulence", hr.wind_turbulence); !st) return std::unexpected(st.error());
        if (auto st = read_f("gravity_scale", hr.gravity_scale); !st) return std::unexpected(st.error());
        if (auto st = read_u32("substeps", hr.substeps); !st) return std::unexpected(st.error());
        if (auto st = read_u32("solver_iterations", hr.solver_iterations); !st) return std::unexpected(st.error());
        if (auto st = read_u32("seed", hr.seed); !st) return std::unexpected(st.error());
        if (auto st = read_f3("root_color", hr.root_color); !st) return std::unexpected(st.error());
        if (auto st = read_f3("tip_color", hr.tip_color); !st) return std::unexpected(st.error());
        if (auto st = read_f("roughness", hr.roughness); !st) return std::unexpected(st.error());
        if (auto st = read_f("azimuthal_roughness", hr.azimuthal_roughness); !st) return std::unexpected(st.error());
        if (auto st = read_f("shift_deg", hr.shift_deg); !st) return std::unexpected(st.error());
        if (auto st = read_f("specular_intensity", hr.specular_intensity); !st) return std::unexpected(st.error());
        if (auto st = read_f("secondary_specular_intensity", hr.secondary_specular_intensity); !st) return std::unexpected(st.error());
        if (auto st = read_f("transmission_intensity", hr.transmission_intensity); !st) return std::unexpected(st.error());
        if (auto st = read_f("root_ao", hr.root_ao); !st) return std::unexpected(st.error());
        if (const auto* v = hrj->find("skeleton_entity"); v && v->is_string()) hr.skeleton_entity = v->string_val;
        if (const auto* v = hrj->find("scalp_bone"); v && v->is_string()) hr.scalp_bone = v->string_val;
        if (auto st = read_f3("scalp_offset", hr.scalp_offset); !st) return std::unexpected(st.error());
        if (const auto* v = hrj->find("has_head_capsule"); v && v->is_bool()) hr.has_head_capsule = v->bool_val;
        if (auto st = read_f3("head_capsule_a", hr.head_capsule_a); !st) return std::unexpected(st.error());
        if (auto st = read_f3("head_capsule_b", hr.head_capsule_b); !st) return std::unexpected(st.error());
        if (auto st = read_f("head_capsule_radius", hr.head_capsule_radius); !st) return std::unexpected(st.error());
        if (const auto* v = hrj->find("has_shoulder_capsule"); v && v->is_bool()) hr.has_shoulder_capsule = v->bool_val;
        if (auto st = read_f3("shoulder_capsule_a", hr.shoulder_capsule_a); !st) return std::unexpected(st.error());
        if (auto st = read_f3("shoulder_capsule_b", hr.shoulder_capsule_b); !st) return std::unexpected(st.error());
        if (auto st = read_f("shoulder_capsule_radius", hr.shoulder_capsule_radius); !st) return std::unexpected(st.error());
        if (const auto* v = hrj->find("use_gpu_compute"); v && v->is_bool()) hr.use_gpu_compute = v->bool_val;
        if (const auto* v = hrj->find("visible"); v && v->is_bool()) hr.visible = v->bool_val;
        if (const auto* v = hrj->find("cast_shadows"); v && v->is_bool()) hr.cast_shadows = v->bool_val;
        if (const auto* v = hrj->find("enabled"); v && v->is_bool()) hr.enabled = v->bool_val;
        e.hair = std::move(hr);
    }
    if (const auto* atj = ej.find("atmosphere"); atj && atj->is_object()) {
        SceneAtmosphere at{};
        auto read_f = [&](const char* k, float& dst) -> Status {
            if (const auto* v = atj->find(k)) {
                auto r = json_to_f1(v, std::string("atmosphere.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        auto read_f3 = [&](const char* k, Float3& dst) -> Status {
            if (const auto* v = atj->find(k)) {
                auto r = json_to_f3(v, std::string("atmosphere.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        if (auto st = read_f("planet_radius_km", at.planet_radius_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("atmosphere_height_km", at.atmosphere_height_km); !st) return std::unexpected(st.error());
        if (auto st = read_f3("rayleigh_scattering_km", at.rayleigh_scattering_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("rayleigh_scale_height_km", at.rayleigh_scale_height_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("mie_scattering_km", at.mie_scattering_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("mie_absorption_km", at.mie_absorption_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("mie_scale_height_km", at.mie_scale_height_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("mie_anisotropy", at.mie_anisotropy); !st) return std::unexpected(st.error());
        if (auto st = read_f3("ozone_absorption_km", at.ozone_absorption_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("ozone_center_altitude_km", at.ozone_center_altitude_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("ozone_half_width_km", at.ozone_half_width_km); !st) return std::unexpected(st.error());
        if (auto st = read_f3("ground_albedo", at.ground_albedo); !st) return std::unexpected(st.error());
        if (auto st = read_f("sun_angular_radius_deg", at.sun_angular_radius_deg); !st) return std::unexpected(st.error());
        if (auto st = read_f("sun_illuminance", at.sun_illuminance); !st) return std::unexpected(st.error());
        if (auto st = read_f("aerial_perspective_strength", at.aerial_perspective_strength); !st) return std::unexpected(st.error());
        if (auto st = read_f("multi_scattering_factor", at.multi_scattering_factor); !st) return std::unexpected(st.error());
        if (auto st = read_f("aerial_max_distance_km", at.aerial_max_distance_km); !st) return std::unexpected(st.error());
        if (auto st = read_f("sun_elevation_deg", at.sun_elevation_deg); !st) return std::unexpected(st.error());
        if (auto st = read_f("sun_azimuth_deg", at.sun_azimuth_deg); !st) return std::unexpected(st.error());
        if (const auto* v = atj->find("drive_directional_sun"); v && v->is_bool()) at.drive_directional_sun = v->bool_val;
        if (const auto* v = atj->find("enabled"); v && v->is_bool()) at.enabled = v->bool_val;
        e.atmosphere = at;
    }
    if (const auto* vcj = ej.find("volumetric_clouds"); vcj && vcj->is_object()) {
        SceneVolumetricClouds vc{};
        auto read_f = [&](const char* k, float& dst) -> Status {
            if (const auto* v = vcj->find(k)) {
                auto r = json_to_f1(v, std::string("volumetric_clouds.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        auto read_f3 = [&](const char* k, Float3& dst) -> Status {
            if (const auto* v = vcj->find(k)) {
                auto r = json_to_f3(v, std::string("volumetric_clouds.") + k);
                if (!r) return std::unexpected(r.error());
                dst = *r;
            }
            return {};
        };
        if (auto st = read_f("altitude_bottom_m", vc.altitude_bottom_m); !st) return std::unexpected(st.error());
        if (auto st = read_f("altitude_top_m", vc.altitude_top_m); !st) return std::unexpected(st.error());
        if (auto st = read_f("coverage", vc.coverage); !st) return std::unexpected(st.error());
        if (auto st = read_f("density", vc.density); !st) return std::unexpected(st.error());
        if (auto st = read_f("silver_lining_g0", vc.silver_lining_g0); !st) return std::unexpected(st.error());
        if (auto st = read_f("silver_lining_g1", vc.silver_lining_g1); !st) return std::unexpected(st.error());
        if (auto st = read_f("phase_blend", vc.phase_blend); !st) return std::unexpected(st.error());
        if (auto st = read_f("powder_strength", vc.powder_strength); !st) return std::unexpected(st.error());
        if (auto st = read_f("multi_scatter_atten", vc.multi_scatter_atten); !st) return std::unexpected(st.error());
        if (auto st = read_f("multi_scatter_contrib", vc.multi_scatter_contrib); !st) return std::unexpected(st.error());
        if (auto st = read_f("multi_scatter_eccen", vc.multi_scatter_eccen); !st) return std::unexpected(st.error());
        if (auto st = read_f3("wind_velocity", vc.wind_velocity); !st) return std::unexpected(st.error());
        if (auto st = read_f("shadow_strength", vc.shadow_strength); !st) return std::unexpected(st.error());
        if (auto st = read_f("shape_scale", vc.shape_scale); !st) return std::unexpected(st.error());
        if (auto st = read_f("detail_scale", vc.detail_scale); !st) return std::unexpected(st.error());
        if (auto st = read_f("weather_scale", vc.weather_scale); !st) return std::unexpected(st.error());
        if (auto st = read_f("temporal_blend", vc.temporal_blend); !st) return std::unexpected(st.error());
        if (const auto* v = vcj->find("noise_seed"); v && v->is_number() && v->number_val >= 0.0) {
            vc.noise_seed = static_cast<uint32_t>(v->number_val);
        }
        if (const auto* v = vcj->find("enabled"); v && v->is_bool()) vc.enabled = v->bool_val;
        e.volumetric_clouds = vc;
    }
    if (const auto* noj = ej.find("nav_obstacle"); noj && noj->is_object()) {
        SceneNavObstacle no;
        if (const auto* v = noj->find("shape"); v) {
            if (v->is_string()) {
                if (v->string_val == "box") no.shape = 0u;
                else if (v->string_val == "cylinder") no.shape = 1u;
                else return std::unexpected(make_error(ErrorCode::ParseError, "Invalid nav_obstacle.shape: " + v->string_val));
            } else if (v->is_number()) {
                no.shape = static_cast<uint8_t>(v->number_val == 1.0 ? 1u : 0u);
            }
        }
        if (const auto* v = noj->find("half_extents"); v) {
            auto r = json_to_f3(v, "nav_obstacle.half_extents");
            if (!r) return std::unexpected(r.error());
            no.half_extents = *r;
        }
        if (const auto* v = noj->find("radius"); v) {
            auto r = json_to_f1(v, "nav_obstacle.radius");
            if (!r) return std::unexpected(r.error());
            no.radius = *r;
        }
        if (const auto* v = noj->find("height"); v) {
            auto r = json_to_f1(v, "nav_obstacle.height");
            if (!r) return std::unexpected(r.error());
            no.height = *r;
        }
        if (const auto* v = noj->find("carve"); v && v->is_bool()) {
            no.carve = v->bool_val;
        }
        e.nav_obstacle = no;
    }
    if (const auto* pej = ej.find("particle_emitter"); pej && pej->is_object()) {
        SceneParticleEmitter pe;
        auto safe_u32 = [](const JsonValue* v) noexcept -> uint32_t {
            if (!v || !v->is_number() || !std::isfinite(v->number_val)) return 0u;
            return static_cast<uint32_t>(std::clamp(v->number_val, 0.0, 4294967295.0));
        };
        if (const auto* v = pej->find("seed"); v && v->is_number()) pe.seed = safe_u32(v);
        if (const auto* v = pej->find("max_particles"); v && v->is_number()) pe.max_particles = safe_u32(v);
        if (const auto* v = pej->find("spawn_rate"); v) { auto r = json_to_f1(v, "particle_emitter.spawn_rate"); if (!r) return std::unexpected(r.error()); pe.spawn_rate = *r; }
        if (const auto* v = pej->find("burst_count"); v && v->is_number()) pe.burst_count = safe_u32(v);
        if (const auto* v = pej->find("burst_interval"); v) { auto r = json_to_f1(v, "particle_emitter.burst_interval"); if (!r) return std::unexpected(r.error()); pe.burst_interval = *r; }
        if (const auto* v = pej->find("lifetime_min"); v) { auto r = json_to_f1(v, "particle_emitter.lifetime_min"); if (!r) return std::unexpected(r.error()); pe.lifetime_min = *r; }
        if (const auto* v = pej->find("lifetime_max"); v) { auto r = json_to_f1(v, "particle_emitter.lifetime_max"); if (!r) return std::unexpected(r.error()); pe.lifetime_max = *r; }
        if (const auto* v = pej->find("shape"); v) {
            if (v->is_string()) {
                auto sh = particle_shape_from_string(v->string_val);
                if (!sh) return std::unexpected(sh.error());
                pe.shape = *sh;
            } else if (v->is_number()) {
                pe.shape = static_cast<uint8_t>(std::clamp(v->number_val, 0.0, 4.0));
            }
        }
        if (const auto* v = pej->find("shape_radius"); v) { auto r = json_to_f1(v, "particle_emitter.shape_radius"); if (!r) return std::unexpected(r.error()); pe.shape_radius = *r; }
        if (const auto* v = pej->find("cone_angle_deg"); v) { auto r = json_to_f1(v, "particle_emitter.cone_angle_deg"); if (!r) return std::unexpected(r.error()); pe.cone_angle_deg = *r; }
        if (const auto* v = pej->find("box_extents"); v) { auto r = json_to_f3(v, "particle_emitter.box_extents"); if (!r) return std::unexpected(r.error()); pe.box_extents = *r; }
        if (const auto* v = pej->find("emit_direction"); v) { auto r = json_to_f3(v, "particle_emitter.emit_direction"); if (!r) return std::unexpected(r.error()); pe.emit_direction = *r; }
        if (const auto* v = pej->find("speed_min"); v) { auto r = json_to_f1(v, "particle_emitter.speed_min"); if (!r) return std::unexpected(r.error()); pe.speed_min = *r; }
        if (const auto* v = pej->find("speed_max"); v) { auto r = json_to_f1(v, "particle_emitter.speed_max"); if (!r) return std::unexpected(r.error()); pe.speed_max = *r; }
        if (const auto* v = pej->find("spread_deg"); v) { auto r = json_to_f1(v, "particle_emitter.spread_deg"); if (!r) return std::unexpected(r.error()); pe.spread_deg = *r; }
        if (const auto* v = pej->find("gravity_scale"); v) { auto r = json_to_f1(v, "particle_emitter.gravity_scale"); if (!r) return std::unexpected(r.error()); pe.gravity_scale = *r; }
        if (const auto* v = pej->find("drag"); v) { auto r = json_to_f1(v, "particle_emitter.drag"); if (!r) return std::unexpected(r.error()); pe.drag = *r; }
        if (const auto* v = pej->find("angular_vel_min"); v) { auto r = json_to_f1(v, "particle_emitter.angular_vel_min"); if (!r) return std::unexpected(r.error()); pe.angular_vel_min = *r; }
        if (const auto* v = pej->find("angular_vel_max"); v) { auto r = json_to_f1(v, "particle_emitter.angular_vel_max"); if (!r) return std::unexpected(r.error()); pe.angular_vel_max = *r; }
        if (const auto* v = pej->find("space"); v) {
            if (v->is_string()) {
                auto sp = particle_space_from_string(v->string_val);
                if (!sp) return std::unexpected(sp.error());
                pe.space = *sp;
            } else if (v->is_number()) {
                pe.space = (v->number_val == 1.0) ? 1u : 0u;
            }
        }
        if (const auto* v = pej->find("blend_mode"); v) {
            if (v->is_string()) {
                auto bm = particle_blend_from_string(v->string_val);
                if (!bm) return std::unexpected(bm.error());
                pe.blend_mode = *bm;
            } else if (v->is_number()) {
                pe.blend_mode = (v->number_val == 1.0) ? 1u : 0u;
            }
        }
        if (const auto* v = pej->find("soft_fade_dist"); v) { auto r = json_to_f1(v, "particle_emitter.soft_fade_dist"); if (!r) return std::unexpected(r.error()); pe.soft_fade_dist = *r; }
        if (const auto* v = pej->find("color_curve"); v) {
            if (!v->is_array() || v->array_val.empty() || v->array_val.size() > 4u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "particle_emitter.color_curve must be array of 1..4 colors"));
            }
            const size_t n = v->array_val.size();
            pe.color_key_count = static_cast<uint32_t>(n);
            for (size_t i = 0u; i < n; ++i) {
                auto c = json_to_f4(&v->array_val[i], "particle_emitter.color_curve");
                if (!c) return std::unexpected(c.error());
                pe.color_keys[i] = *c;
                pe.color_times[i] = (n > 1u) ? (static_cast<float>(i) / static_cast<float>(n - 1u)) : 0.0f;
            }
        }
        if (const auto* v = pej->find("color_times"); v) {
            if (!v->is_array() || v->array_val.size() != pe.color_key_count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "particle_emitter.color_times length must match color_curve length"));
            }
            for (size_t i = 0u; i < v->array_val.size(); ++i) {
                auto t = json_to_f1(&v->array_val[i], "particle_emitter.color_times");
                if (!t) return std::unexpected(t.error());
                pe.color_times[i] = *t;
            }
        }
        if (const auto* v = pej->find("size_curve"); v) {
            if (!v->is_array() || v->array_val.empty() || v->array_val.size() > 4u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "particle_emitter.size_curve must be array of 1..4 floats"));
            }
            const size_t n = v->array_val.size();
            pe.size_key_count = static_cast<uint32_t>(n);
            for (size_t i = 0u; i < n; ++i) {
                auto s = json_to_f1(&v->array_val[i], "particle_emitter.size_curve");
                if (!s) return std::unexpected(s.error());
                pe.size_keys[i] = *s;
                pe.size_times[i] = (n > 1u) ? (static_cast<float>(i) / static_cast<float>(n - 1u)) : 0.0f;
            }
        }
        if (const auto* v = pej->find("size_times"); v) {
            if (!v->is_array() || v->array_val.size() != pe.size_key_count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "particle_emitter.size_times length must match size_curve length"));
            }
            for (size_t i = 0u; i < v->array_val.size(); ++i) {
                auto t = json_to_f1(&v->array_val[i], "particle_emitter.size_times");
                if (!t) return std::unexpected(t.error());
                pe.size_times[i] = *t;
            }
        }
        if (const auto* v = pej->find("sub_emitter_trigger"); v) {
            if (v->is_string()) {
                auto tr = sub_trigger_from_string(v->string_val);
                if (!tr) return std::unexpected(tr.error());
                pe.sub_emitter_trigger = *tr;
            } else if (v->is_number()) {
                pe.sub_emitter_trigger = static_cast<uint8_t>(std::clamp(v->number_val, 0.0, 2.0));
            }
        }
        if (const auto* v = pej->find("sub_emitter_count"); v && v->is_number()) pe.sub_emitter_count = safe_u32(v);
        if (const auto* v = pej->find("sub_emitter_speed_min"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_speed_min"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_speed_min = *r; }
        if (const auto* v = pej->find("sub_emitter_speed_max"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_speed_max"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_speed_max = *r; }
        if (const auto* v = pej->find("sub_emitter_lifetime_min"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_lifetime_min"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_lifetime_min = *r; }
        if (const auto* v = pej->find("sub_emitter_lifetime_max"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_lifetime_max"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_lifetime_max = *r; }
        if (const auto* v = pej->find("sub_emitter_size_start"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_size_start"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_size_start = *r; }
        if (const auto* v = pej->find("sub_emitter_size_end"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_size_end"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_size_end = *r; }
        if (const auto* v = pej->find("sub_emitter_color_start"); v) { auto r = json_to_f4(v, "particle_emitter.sub_emitter_color_start"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_color_start = *r; }
        if (const auto* v = pej->find("sub_emitter_color_end"); v) { auto r = json_to_f4(v, "particle_emitter.sub_emitter_color_end"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_color_end = *r; }
        if (const auto* v = pej->find("sub_emitter_gravity_scale"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_gravity_scale"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_gravity_scale = *r; }
        if (const auto* v = pej->find("sub_emitter_drag"); v) { auto r = json_to_f1(v, "particle_emitter.sub_emitter_drag"); if (!r) return std::unexpected(r.error()); pe.sub_emitter_drag = *r; }
        if (const auto* v = pej->find("sub_emitter_target"); v && v->is_string()) pe.sub_emitter_target = v->string_val;
        if (const auto* v = pej->find("ribbon_enabled"); v && v->is_bool()) pe.ribbon_enabled = v->bool_val;
        if (const auto* v = pej->find("ribbon_max_points"); v && v->is_number()) pe.ribbon_max_points = safe_u32(v);
        if (const auto* v = pej->find("ribbon_lifetime"); v) { auto r = json_to_f1(v, "particle_emitter.ribbon_lifetime"); if (!r) return std::unexpected(r.error()); pe.ribbon_lifetime = *r; }
        if (const auto* v = pej->find("ribbon_min_dist"); v) { auto r = json_to_f1(v, "particle_emitter.ribbon_min_dist"); if (!r) return std::unexpected(r.error()); pe.ribbon_min_dist = *r; }
        if (const auto* v = pej->find("ribbon_width_start"); v) { auto r = json_to_f1(v, "particle_emitter.ribbon_width_start"); if (!r) return std::unexpected(r.error()); pe.ribbon_width_start = *r; }
        if (const auto* v = pej->find("ribbon_width_end"); v) { auto r = json_to_f1(v, "particle_emitter.ribbon_width_end"); if (!r) return std::unexpected(r.error()); pe.ribbon_width_end = *r; }
        if (const auto* v = pej->find("ribbon_color_start"); v) { auto r = json_to_f4(v, "particle_emitter.ribbon_color_start"); if (!r) return std::unexpected(r.error()); pe.ribbon_color_start = *r; }
        if (const auto* v = pej->find("ribbon_color_end"); v) { auto r = json_to_f4(v, "particle_emitter.ribbon_color_end"); if (!r) return std::unexpected(r.error()); pe.ribbon_color_end = *r; }
        if (const auto* v = pej->find("texture_uri"); v && v->is_string()) pe.texture_uri = v->string_val;
        if (const auto* v = pej->find("vfx_uri"); v && v->is_string()) pe.vfx_uri = v->string_val;
        if (const auto* v = pej->find("looping"); v && v->is_bool()) pe.looping = v->bool_val;
        if (const auto* v = pej->find("enabled"); v && v->is_bool()) pe.enabled = v->bool_val;
        if (const auto* v = pej->find("use_gpu_compute"); v && v->is_bool()) pe.use_gpu_compute = v->bool_val;
        e.particle_emitter = std::move(pe);
    }
    if (const auto* tj = ej.find("terrain"); tj && tj->is_object()) {
        SceneTerrain tr{};
        auto safe_u32 = [](const JsonValue* v) -> uint32_t {
            if (!v || !v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0) return 0u;
            const double d = std::min(v->number_val, static_cast<double>(UINT32_MAX));
            return static_cast<uint32_t>(d);
        };
        if (const auto* v = tj->find("heightmap_uri"); v && v->is_string()) tr.heightmap_uri = v->string_val;
        if (const auto* v = tj->find("width"); v && v->is_number()) tr.width = safe_u32(v);
        if (const auto* v = tj->find("depth"); v && v->is_number()) tr.depth = safe_u32(v);
        if (const auto* v = tj->find("world_size_x"); v) { auto r = json_to_f1(v, "terrain.world_size_x"); if (!r) return std::unexpected(r.error()); tr.world_size_x = *r; }
        if (const auto* v = tj->find("world_size_z"); v) { auto r = json_to_f1(v, "terrain.world_size_z"); if (!r) return std::unexpected(r.error()); tr.world_size_z = *r; }
        if (const auto* v = tj->find("height_scale"); v) { auto r = json_to_f1(v, "terrain.height_scale"); if (!r) return std::unexpected(r.error()); tr.height_scale = *r; }
        if (const auto* v = tj->find("procedural_seed"); v && v->is_number()) tr.procedural_seed = safe_u32(v);
        if (const auto* v = tj->find("procedural_octaves"); v && v->is_number()) tr.procedural_octaves = safe_u32(v);
        if (const auto* v = tj->find("procedural_frequency"); v) { auto r = json_to_f1(v, "terrain.procedural_frequency"); if (!r) return std::unexpected(r.error()); tr.procedural_frequency = *r; }
        if (const auto* v = tj->find("procedural_lacunarity"); v) { auto r = json_to_f1(v, "terrain.procedural_lacunarity"); if (!r) return std::unexpected(r.error()); tr.procedural_lacunarity = *r; }
        if (const auto* v = tj->find("procedural_gain"); v) { auto r = json_to_f1(v, "terrain.procedural_gain"); if (!r) return std::unexpected(r.error()); tr.procedural_gain = *r; }
        if (const auto* v = tj->find("procedural_ridge"); v) { auto r = json_to_f1(v, "terrain.procedural_ridge"); if (!r) return std::unexpected(r.error()); tr.procedural_ridge = *r; }
        if (const auto* v = tj->find("flat_center_radius"); v) { auto r = json_to_f1(v, "terrain.flat_center_radius"); if (!r) return std::unexpected(r.error()); tr.flat_center_radius = *r; }
        if (const auto* v = tj->find("flat_center_blend"); v) { auto r = json_to_f1(v, "terrain.flat_center_blend"); if (!r) return std::unexpected(r.error()); tr.flat_center_blend = *r; }
        if (const auto* v = tj->find("flat_center_height"); v) { auto r = json_to_f1(v, "terrain.flat_center_height"); if (!r) return std::unexpected(r.error()); tr.flat_center_height = *r; }
        if (const auto* v = tj->find("flat_center_xz"); v) { auto r = json_to_f2(v, "terrain.flat_center_xz"); if (!r) return std::unexpected(r.error()); tr.flat_center_xz = *r; }
        if (const auto* v = tj->find("rock_slope_deg"); v) { auto r = json_to_f1(v, "terrain.rock_slope_deg"); if (!r) return std::unexpected(r.error()); tr.rock_slope_deg = *r; }
        if (const auto* v = tj->find("snow_height_frac"); v) { auto r = json_to_f1(v, "terrain.snow_height_frac"); if (!r) return std::unexpected(r.error()); tr.snow_height_frac = *r; }
        if (const auto* v = tj->find("dirt_height_frac"); v) { auto r = json_to_f1(v, "terrain.dirt_height_frac"); if (!r) return std::unexpected(r.error()); tr.dirt_height_frac = *r; }
        if (const auto* v = tj->find("layer_albedo"); v && v->is_array()) {
            for (size_t i = 0u; i < std::min<size_t>(4u, v->array_val.size()); ++i) {
                auto r = json_to_f3(&v->array_val[i], "terrain.layer_albedo");
                if (!r) return std::unexpected(r.error());
                tr.layer_albedo[i] = *r;
            }
        }
        if (const auto* v = tj->find("layer_roughness"); v && v->is_array()) {
            for (size_t i = 0u; i < std::min<size_t>(4u, v->array_val.size()); ++i) {
                auto r = json_to_f1(&v->array_val[i], "terrain.layer_roughness");
                if (!r) return std::unexpected(r.error());
                tr.layer_roughness[i] = *r;
            }
        }
        if (const auto* v = tj->find("layer_metallic"); v && v->is_array()) {
            for (size_t i = 0u; i < std::min<size_t>(4u, v->array_val.size()); ++i) {
                auto r = json_to_f1(&v->array_val[i], "terrain.layer_metallic");
                if (!r) return std::unexpected(r.error());
                tr.layer_metallic[i] = *r;
            }
        }
        if (const auto* v = tj->find("layer_tiling"); v && v->is_array()) {
            for (size_t i = 0u; i < std::min<size_t>(4u, v->array_val.size()); ++i) {
                auto r = json_to_f1(&v->array_val[i], "terrain.layer_tiling");
                if (!r) return std::unexpected(r.error());
                tr.layer_tiling[i] = *r;
            }
        }
        if (const auto* v = tj->find("layer_albedo_uri"); v && v->is_array()) {
            for (size_t i = 0u; i < std::min<size_t>(4u, v->array_val.size()); ++i) {
                if (v->array_val[i].is_string()) tr.layer_albedo_uri[i] = v->array_val[i].string_val;
            }
        }
        if (const auto* v = tj->find("lod_max_depth"); v && v->is_number()) tr.lod_max_depth = safe_u32(v);
        if (const auto* v = tj->find("leaf_grid_cells"); v && v->is_number()) tr.leaf_grid_cells = safe_u32(v);
        if (const auto* v = tj->find("lod_distance_scale"); v) { auto r = json_to_f1(v, "terrain.lod_distance_scale"); if (!r) return std::unexpected(r.error()); tr.lod_distance_scale = *r; }
        if (const auto* v = tj->find("geometric_error_threshold"); v) { auto r = json_to_f1(v, "terrain.geometric_error_threshold"); if (!r) return std::unexpected(r.error()); tr.geometric_error_threshold = *r; }
        if (const auto* v = tj->find("skirt_depth"); v) { auto r = json_to_f1(v, "terrain.skirt_depth"); if (!r) return std::unexpected(r.error()); tr.skirt_depth = *r; }
        if (const auto* v = tj->find("visible"); v && v->is_bool()) tr.visible = v->bool_val;
        if (const auto* v = tj->find("cast_shadows"); v && v->is_bool()) tr.cast_shadows = v->bool_val;
        if (const auto* v = tj->find("enable_collider"); v && v->is_bool()) tr.enable_collider = v->bool_val;
        e.terrain = std::move(tr);
    }
    if (const auto* fj = ej.find("foliage"); fj && fj->is_object()) {
        SceneFoliage fl{};
        auto safe_u32 = [](const JsonValue* v, uint32_t max_v = UINT32_MAX) -> Result<uint32_t> {
            if (!v || !v->is_number() || !std::isfinite(v->number_val) ||
                v->number_val < 0.0 || v->number_val > static_cast<double>(max_v)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid foliage unsigned integer field"));
            }
            return static_cast<uint32_t>(v->number_val);
        };
        if (const auto* v = fj->find("foliage_uri"); v && v->is_string()) fl.foliage_uri = v->string_val;
        if (const auto* v = fj->find("terrain_entity"); v && v->is_string()) fl.terrain_entity = v->string_val;
        if (const auto* v = fj->find("visible"); v && v->is_bool()) fl.visible = v->bool_val;
        if (const auto* v = fj->find("cast_shadows"); v && v->is_bool()) fl.cast_shadows = v->bool_val;
        if (const auto* v = fj->find("global_wind_strength"); v) { auto r = json_to_f1(v, "foliage.global_wind_strength"); if (!r) return std::unexpected(r.error()); fl.global_wind_strength = *r; }
        if (const auto* v = fj->find("global_cull_scale"); v) { auto r = json_to_f1(v, "foliage.global_cull_scale"); if (!r) return std::unexpected(r.error()); fl.global_cull_scale = *r; }
        if (const auto* la = fj->find("layers"); la && la->is_array()) {
            for (const JsonValue& lj : la->array_val) {
                if (!lj.is_object()) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "foliage.layers entry must be object"));
                }
                SceneFoliageLayer l{};
                if (const auto* v = lj.find("name"); v && v->is_string()) l.name = v->string_val;
                if (const auto* v = lj.find("mesh"); v && v->is_string()) l.mesh = v->string_val;
                if (const auto* v = lj.find("albedo"); v) { auto r = json_to_f4(v, "foliage.albedo"); if (!r) return std::unexpected(r.error()); l.albedo = *r; }
                if (const auto* v = lj.find("roughness"); v) { auto r = json_to_f1(v, "foliage.roughness"); if (!r) return std::unexpected(r.error()); l.roughness = *r; }
                if (const auto* v = lj.find("metallic"); v) { auto r = json_to_f1(v, "foliage.metallic"); if (!r) return std::unexpected(r.error()); l.metallic = *r; }
                if (const auto* v = lj.find("alpha_cutoff"); v) { auto r = json_to_f1(v, "foliage.alpha_cutoff"); if (!r) return std::unexpected(r.error()); l.alpha_cutoff = *r; }
                if (const auto* v = lj.find("albedo_tex"); v && v->is_string()) l.albedo_tex = v->string_val;
                if (const auto* v = lj.find("placement_mode"); v && v->is_string()) {
                    if (v->string_val == "jittered_grid" || v->string_val == "grid") l.placement_mode = 1u;
                    else if (v->string_val == "poisson_disk" || v->string_val == "poisson") l.placement_mode = 0u;
                    else return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid foliage.placement_mode"));
                }
                if (const auto* v = lj.find("min_spacing"); v) { auto r = json_to_f1(v, "foliage.min_spacing"); if (!r) return std::unexpected(r.error()); l.min_spacing = *r; }
                if (const auto* v = lj.find("density_scale"); v) { auto r = json_to_f1(v, "foliage.density_scale"); if (!r) return std::unexpected(r.error()); l.density_scale = *r; }
                if (const auto* v = lj.find("min_height"); v) { auto r = json_to_f1(v, "foliage.min_height"); if (!r) return std::unexpected(r.error()); l.min_height = *r; }
                if (const auto* v = lj.find("max_height"); v) { auto r = json_to_f1(v, "foliage.max_height"); if (!r) return std::unexpected(r.error()); l.max_height = *r; }
                if (const auto* v = lj.find("max_slope_deg"); v) { auto r = json_to_f1(v, "foliage.max_slope_deg"); if (!r) return std::unexpected(r.error()); l.max_slope_deg = *r; }
                if (const auto* v = lj.find("splat_layer"); v && v->is_number()) {
                    if (!std::isfinite(v->number_val) || v->number_val < -1.0 || v->number_val > 3.0) {
                        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid foliage.splat_layer"));
                    }
                    l.splat_layer = static_cast<int32_t>(std::lround(v->number_val));
                }
                if (const auto* v = lj.find("min_splat_weight"); v) { auto r = json_to_f1(v, "foliage.min_splat_weight"); if (!r) return std::unexpected(r.error()); l.min_splat_weight = *r; }
                if (const auto* v = lj.find("min_scale"); v) { auto r = json_to_f1(v, "foliage.min_scale"); if (!r) return std::unexpected(r.error()); l.min_scale = *r; }
                if (const auto* v = lj.find("max_scale"); v) { auto r = json_to_f1(v, "foliage.max_scale"); if (!r) return std::unexpected(r.error()); l.max_scale = *r; }
                if (const auto* v = lj.find("align_to_normal"); v) { auto r = json_to_f1(v, "foliage.align_to_normal"); if (!r) return std::unexpected(r.error()); l.align_to_normal = *r; }
                if (const auto* v = lj.find("wind_strength"); v) { auto r = json_to_f1(v, "foliage.wind_strength"); if (!r) return std::unexpected(r.error()); l.wind_strength = *r; }
                if (const auto* v = lj.find("wind_frequency"); v) { auto r = json_to_f1(v, "foliage.wind_frequency"); if (!r) return std::unexpected(r.error()); l.wind_frequency = *r; }
                if (const auto* v = lj.find("cull_distance"); v) { auto r = json_to_f1(v, "foliage.cull_distance"); if (!r) return std::unexpected(r.error()); l.cull_distance = *r; }
                if (const auto* v = lj.find("seed"); v) { auto r = safe_u32(v); if (!r) return std::unexpected(r.error()); l.seed = *r; }
                if (const auto* v = lj.find("max_instances"); v) { auto r = safe_u32(v, 262144u); if (!r) return std::unexpected(r.error()); l.max_instances = *r; }
                if (const auto* v = lj.find("cast_shadows"); v && v->is_bool()) l.cast_shadows = v->bool_val;
                if (const auto* v = lj.find("double_sided"); v && v->is_bool()) l.double_sided = v->bool_val;
                if (const auto* v = lj.find("visible"); v && v->is_bool()) l.visible = v->bool_val;
                if (const auto* ex = lj.find("exclusion_boxes"); ex && ex->is_array()) {
                    for (const JsonValue& bj : ex->array_val) {
                        if (!bj.is_object()) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid foliage exclusion_box"));
                        SceneFoliageExclusionBox box{};
                        if (const auto* mv = bj.find("min")) { auto r = json_to_f3(mv, "foliage.exclusion_box.min"); if (!r) return std::unexpected(r.error()); box.min = *r; }
                        if (const auto* mv = bj.find("max")) { auto r = json_to_f3(mv, "foliage.exclusion_box.max"); if (!r) return std::unexpected(r.error()); box.max = *r; }
                        l.exclusion_boxes.push_back(box);
                    }
                }
                if (const auto* v = lj.find("density_map_width"); v) { auto r = safe_u32(v, 4096u); if (!r) return std::unexpected(r.error()); l.density_map_width = *r; }
                if (const auto* v = lj.find("density_map_height"); v) { auto r = safe_u32(v, 4096u); if (!r) return std::unexpected(r.error()); l.density_map_height = *r; }
                if (const auto* dv = lj.find("density_map_values"); dv && dv->is_array()) {
                    l.density_map_values.reserve(dv->array_val.size());
                    for (const JsonValue& entry : dv->array_val) {
                        auto r = json_to_f1(&entry, "foliage.density_map_values");
                        if (!r) return std::unexpected(r.error());
                        l.density_map_values.push_back(*r);
                    }
                }
                fl.layers.push_back(std::move(l));
            }
        }
        e.foliage = std::move(fl);
    }
    if (const auto* skj = ej.find("skeleton")) {
        SceneSkeleton sk;
        if (skj->is_string()) {
            sk.uri = skj->string_val;
            e.skeleton = std::move(sk);
        } else if (skj->is_object()) {
            if (const auto* v = skj->find("uri"); v && v->is_string()) sk.uri = v->string_val;
            if (const auto* v = skj->find("anim_graph"); v && v->is_string()) sk.anim_graph_uri = v->string_val;
            if (const auto* v = skj->find("clip"); v && v->is_number()) sk.clip = static_cast<uint32_t>(std::max(0.0, v->number_val));
            if (const auto* v = skj->find("speed"); v) {
                auto r = json_to_f1(v, "skeleton.speed");
                if (!r) return std::unexpected(r.error());
                sk.speed = *r;
            }
            if (const auto* v = skj->find("playing"); v && v->is_bool()) sk.playing = v->bool_val;
            if (const auto* v = skj->find("looping"); v && v->is_bool()) sk.looping = v->bool_val;
            e.skeleton = std::move(sk);
        }
    }
    if (const auto* auj = ej.find("audio")) {
        SceneAudio au;
        if (auj->is_string()) {
            au.uri = auj->string_val;
            e.audio = std::move(au);
        } else if (auj->is_object()) {
            if (const auto* v = auj->find("uri"); v && v->is_string()) au.uri = v->string_val;
            if (const auto* v = auj->find("volume"); v) {
                auto r = json_to_f1(v, "audio.volume");
                if (!r) return std::unexpected(r.error());
                au.volume = *r;
            }
            if (const auto* v = auj->find("pitch"); v) {
                auto r = json_to_f1(v, "audio.pitch");
                if (!r) return std::unexpected(r.error());
                au.pitch = *r;
            }
            if (const auto* v = auj->find("min_distance"); v) {
                auto r = json_to_f1(v, "audio.min_distance");
                if (!r) return std::unexpected(r.error());
                au.min_distance = *r;
            }
            if (const auto* v = auj->find("max_distance"); v) {
                auto r = json_to_f1(v, "audio.max_distance");
                if (!r) return std::unexpected(r.error());
                au.max_distance = *r;
            }
            if (const auto* v = auj->find("looping"); v && v->is_bool()) au.looping = v->bool_val;
            if (const auto* v = auj->find("spatial"); v && v->is_bool()) au.spatial = v->bool_val;
            if (const auto* v = auj->find("playing"); v && v->is_bool()) au.playing = v->bool_val;
            if (const auto* v = auj->find("streamed"); v && v->is_bool()) au.streamed = v->bool_val;
            e.audio = std::move(au);
        }
    }
    if (const auto* scj = ej.find("script")) {
        SceneScript sc;
        if (scj->is_string()) {
            sc.uri = scj->string_val;
            e.script = std::move(sc);
        } else if (scj->is_object()) {
            if (const auto* v = scj->find("uri"); v && v->is_string()) sc.uri = v->string_val;
            if (const auto* v = scj->find("kind"); v && v->is_string()) sc.kind = v->string_val;
            if (const auto* v = scj->find("type"); v && v->is_string() && sc.kind.empty()) sc.kind = v->string_val;
            if (const auto* v = scj->find("enabled"); v && v->is_bool()) sc.enabled = v->bool_val;
            e.script = std::move(sc);
        }
    }
    if (const auto* nj = ej.find("network"); nj && nj->is_object()) {
        SceneNetwork net;
        if (const auto* v = nj->find("net_id"); v && v->is_number()) net.net_id = static_cast<uint32_t>(std::max(0.0, v->number_val));
        if (const auto* v = nj->find("owner_client_id"); v && v->is_number()) net.owner_client_id = static_cast<uint32_t>(std::max(0.0, v->number_val));
        if (const auto* v = nj->find("interest_radius"); v) {
            auto r = json_to_f1(v, "network.interest_radius");
            if (!r) return std::unexpected(r.error());
            net.interest_radius = *r;
        }
        if (const auto* v = nj->find("authority"); v && v->is_number()) net.authority = static_cast<uint8_t>(std::clamp(v->number_val, 0.0, 255.0));
        if (const auto* v = nj->find("replicated"); v && v->is_bool()) net.replicated = v->bool_val;
        e.network = net;
    }
    if (const auto* ccj = ej.find("custom_components"); ccj && ccj->is_object()) {
        for (const auto& [cname, cprops] : ccj->object_val) {
            if (!cprops.is_object()) {
                return std::unexpected(make_error(
                    ErrorCode::ParseError,
                    "custom_components entry '" + cname + "' must be an object"));
            }
            e.set_custom_component(cname, cprops);
        }
    }
    return e;
}

JsonValue prefab_override_to_json(const PrefabOverride& ov) {
    JsonValue j = JsonValue::make_object();
    if (ov.target_local_id.is_valid()) {
        j.set("target_local_id", ov.target_local_id.to_string());
    }
    if (!ov.target_path.empty()) {
        j.set("target_path", ov.target_path);
    }
    j.set("field_path", ov.field_path);
    if (ov.remove_component) {
        j.set("remove_component", true);
    } else {
        j.set("value", ov.value);
    }
    return j;
}

Result<PrefabOverride> prefab_override_from_json(const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "PrefabOverride JSON must be object"));
    }
    PrefabOverride ov{};
    const auto* tid = j.find("target_local_id");
    if (!tid) tid = j.find("target_id");
    if (tid && tid->is_string() && !tid->string_val.empty()) {
        auto id_res = EntityId::parse(tid->string_val);
        if (!id_res) return std::unexpected(id_res.error());
        ov.target_local_id = *id_res;
    }
    const auto* tp = j.find("target_path");
    if (!tp) tp = j.find("target");
    if (tp && tp->is_string()) {
        ov.target_path = tp->string_val;
    }
    const auto* fp = j.find("field_path");
    if (!fp) fp = j.find("field");
    if (fp && fp->is_string()) {
        ov.field_path = fp->string_val;
    }
    const auto* rm = j.find("remove_component");
    if (!rm) rm = j.find("remove");
    if (rm && rm->is_bool()) {
        ov.remove_component = rm->bool_val;
    }
    if (const auto* val = j.find("value")) {
        ov.value = *val;
    }
    return ov;
}

JsonValue prefab_instance_to_json(const ScenePrefabInstance& pi) {
    JsonValue j = JsonValue::make_object();
    if (pi.instance_id.is_valid()) {
        j.set("instance_id", pi.instance_id.to_string());
    }
    j.set("name", pi.name);
    j.set("prefab_uri", pi.prefab_uri);
    if (!pi.parent.empty()) {
        j.set("parent", pi.parent);
    }
    j.set("pos", f3_to_json(pi.pos));
    j.set("rot", f3_to_json(pi.rot));
    j.set("scale", f3_to_json(pi.scale));
    if (!pi.overrides.empty()) {
        JsonValue ovs = JsonValue::make_array();
        for (const PrefabOverride& ov : pi.overrides) {
            ovs.push_back(prefab_override_to_json(ov));
        }
        j.set("overrides", std::move(ovs));
    }
    return j;
}

Result<ScenePrefabInstance> prefab_instance_from_json(const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "PrefabInstance JSON must be object"));
    }
    ScenePrefabInstance pi{};
    const auto* iid = j.find("instance_id");
    if (!iid) iid = j.find("id");
    if (iid && iid->is_string() && !iid->string_val.empty()) {
        auto id_res = EntityId::parse(iid->string_val);
        if (!id_res) return std::unexpected(id_res.error());
        pi.instance_id = *id_res;
    }
    if (const auto* v = j.find("name"); v && v->is_string()) pi.name = v->string_val;
    const auto* pu = j.find("prefab_uri");
    if (!pu) pu = j.find("prefab");
    if (pu && pu->is_string()) pi.prefab_uri = pu->string_val;
    if (const auto* v = j.find("parent"); v && v->is_string()) pi.parent = v->string_val;
    if (const auto* v = j.find("pos")) {
        auto r = json_to_f3(v, "prefab_instance.pos");
        if (!r) return std::unexpected(r.error());
        pi.pos = *r;
    }
    if (const auto* v = j.find("rot")) {
        auto r = json_to_f3(v, "prefab_instance.rot");
        if (!r) return std::unexpected(r.error());
        pi.rot = *r;
    }
    if (const auto* v = j.find("scale")) {
        auto r = json_to_f3(v, "prefab_instance.scale");
        if (!r) return std::unexpected(r.error());
        pi.scale = *r;
    }
    if (const auto* ovs = j.find("overrides"); ovs && ovs->is_array()) {
        for (const JsonValue& ovj : ovs->array_val) {
            auto ov = prefab_override_from_json(ovj);
            if (!ov) return std::unexpected(ov.error());
            pi.overrides.push_back(std::move(*ov));
        }
    }
    return pi;
}

JsonValue scene_to_json(const SceneDocument& doc) {
    JsonValue root = JsonValue::make_object();
    root.set("version", doc.schema_version);
    root.set("name", doc.name);

    JsonValue settings_j = JsonValue::make_object();
    settings_j.set("gravity", f3_to_json(doc.settings.gravity));
    settings_j.set("ambient", f3_to_json(doc.settings.ambient));
    if (!doc.settings.sky_hdr.empty()) settings_j.set("sky_hdr", doc.settings.sky_hdr);
    settings_j.set("ibl_intensity", doc.settings.ibl_intensity);
    settings_j.set("fog_density", doc.settings.fog_density);
    settings_j.set("fog_height_falloff", doc.settings.fog_height_falloff);
    settings_j.set("fog_start", doc.settings.fog_start);
    settings_j.set("fog_color", f3_to_json(doc.settings.fog_color));
    if (!doc.settings.intro_sequence.empty()) {
        settings_j.set("intro_sequence", doc.settings.intro_sequence);
    }
    root.set("settings", std::move(settings_j));

    JsonValue cams_j = JsonValue::make_array();
    for (const SceneCamera& c : doc.cameras) {
        JsonValue cj = JsonValue::make_object();
        cj.set("name", c.name);
        cj.set("pos", f3_to_json(c.pos));
        cj.set("look_at", f3_to_json(c.look_at));
        cj.set("fov", c.fov);
        cj.set("near", c.near_z);
        cj.set("far", c.far_z);
        cj.set("primary", c.primary);
        cams_j.push_back(std::move(cj));
    }
    root.set("cameras", std::move(cams_j));

    JsonValue lights_j = JsonValue::make_array();
    for (const SceneLight& l : doc.lights) {
        JsonValue lj = JsonValue::make_object();
        lj.set("name", l.name);
        lj.set("type", l.type);
        lj.set("dir", f3_to_json(l.dir));
        if (l.type != "directional" ||
            std::abs(l.pos.x) > 1e-6f || std::abs(l.pos.y) > 1e-6f || std::abs(l.pos.z) > 1e-6f) {
            lj.set("pos", f3_to_json(l.pos));
        }
        lj.set("color", f3_to_json(l.color));
        lj.set("intensity", l.intensity);
        if (l.range > 0.0f) {
            lj.set("range", l.range);
        }
        if (l.type == "spot") {
            lj.set("inner_cone", l.inner_cone_deg);
            lj.set("outer_cone", l.outer_cone_deg);
        }
        if (l.type == "area") {
            lj.set("size", f2_to_json(l.size));
            lj.set("right", f3_to_json(l.right));
            lj.set("up", f3_to_json(l.up));
        }
        if (l.type == "directional") {
            if (!l.cast_shadows) {
                lj.set("cast_shadows", false);
            }
        } else if (l.cast_shadows) {
            lj.set("cast_shadows", true);
        }
        lights_j.push_back(std::move(lj));
    }
    root.set("lights", std::move(lights_j));

    JsonValue ents_j = JsonValue::make_array();
    for (const SceneEntity& e : doc.entities) {
        ents_j.push_back(entity_to_json(e));
    }
    root.set("entities", std::move(ents_j));

    if (!doc.prefab_instances.empty()) {
        JsonValue pis_j = JsonValue::make_array();
        for (const ScenePrefabInstance& pi : doc.prefab_instances) {
            pis_j.push_back(prefab_instance_to_json(pi));
        }
        root.set("prefab_instances", std::move(pis_j));
    }
    return root;
}

Result<SceneDocument> scene_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Scene JSON root must be an object"));
    }
    SceneDocument doc;
    doc.schema_version = 1u;
    if (const auto* ver = json.find("version"); ver) {
        if (!ver->is_number()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Scene JSON 'version' must be a number"));
        }
        const double rounded = std::round(ver->number_val);
        if (ver->number_val < 0.0 || std::abs(ver->number_val - rounded) > 1e-6) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Scene JSON 'version' must be an integer"));
        }
        const uint32_t v = static_cast<uint32_t>(rounded);
        if (v == 0u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Scene JSON 'version' cannot be 0"));
        }
        if (v > kCurrentSceneSchemaVersion) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                std::format("Unsupported scene JSON version {} (engine supports up to {})",
                            v, kCurrentSceneSchemaVersion)));
        }
        doc.schema_version = v;
    }
    if (const auto* n = json.find("name"); n && n->is_string()) {
        doc.name = n->string_val;
    }

    if (const auto* st = json.find("settings"); st && st->is_object()) {
        if (const auto* g = st->find("gravity")) {
            auto r = json_to_f3(g, "settings.gravity");
            if (!r) return std::unexpected(r.error());
            doc.settings.gravity = *r;
        }
        if (const auto* a = st->find("ambient")) {
            auto r = json_to_f3(a, "settings.ambient");
            if (!r) return std::unexpected(r.error());
            doc.settings.ambient = *r;
        }
        if (const auto* sh = st->find("sky_hdr"); sh && sh->is_string()) {
            doc.settings.sky_hdr = sh->string_val;
        } else if (const auto* sh2 = st->find("sky_hdr_uri"); sh2 && sh2->is_string()) {
            doc.settings.sky_hdr = sh2->string_val;
        }
        if (const auto* iseq = st->find("intro_sequence"); iseq && iseq->is_string()) {
            doc.settings.intro_sequence = iseq->string_val;
        } else if (const auto* iseq2 = st->find("intro_sequence_uri"); iseq2 && iseq2->is_string()) {
            doc.settings.intro_sequence = iseq2->string_val;
        }
        if (const auto* v = st->find("ibl_intensity")) {
            auto r = json_to_f1(v, "settings.ibl_intensity");
            if (!r) return std::unexpected(r.error());
            doc.settings.ibl_intensity = *r;
        }
        if (const auto* v = st->find("fog_density")) {
            auto r = json_to_f1(v, "settings.fog_density");
            if (!r) return std::unexpected(r.error());
            doc.settings.fog_density = *r;
        }
        if (const auto* v = st->find("fog_height_falloff")) {
            auto r = json_to_f1(v, "settings.fog_height_falloff");
            if (!r) return std::unexpected(r.error());
            doc.settings.fog_height_falloff = *r;
        }
        if (const auto* v = st->find("fog_start")) {
            auto r = json_to_f1(v, "settings.fog_start");
            if (!r) return std::unexpected(r.error());
            doc.settings.fog_start = *r;
        }
        if (const auto* v = st->find("fog_color")) {
            auto r = json_to_f3(v, "settings.fog_color");
            if (!r) return std::unexpected(r.error());
            doc.settings.fog_color = *r;
        }
    }

    if (const auto* cams = json.find("cameras"); cams && cams->is_array()) {
        for (const auto& cj : cams->array_val) {
            if (!cj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Camera JSON entry must be object"));
            }
            SceneCamera c;
            if (const auto* v = cj.find("name"); v && v->is_string()) c.name = v->string_val;
            if (const auto* v = cj.find("pos")) {
                auto r = json_to_f3(v, "camera.pos");
                if (!r) return std::unexpected(r.error());
                c.pos = *r;
            }
            if (const auto* v = cj.find("look_at")) {
                auto r = json_to_f3(v, "camera.look_at");
                if (!r) return std::unexpected(r.error());
                c.look_at = *r;
            }
            if (const auto* v = cj.find("fov"); v) {
                auto r = json_to_f1(v, "camera.fov");
                if (!r) return std::unexpected(r.error());
                c.fov = *r;
            }
            if (const auto* v = cj.find("near"); v) {
                auto r = json_to_f1(v, "camera.near");
                if (!r) return std::unexpected(r.error());
                c.near_z = *r;
            }
            if (const auto* v = cj.find("far"); v) {
                auto r = json_to_f1(v, "camera.far");
                if (!r) return std::unexpected(r.error());
                c.far_z = *r;
            }
            if (const auto* v = cj.find("primary"); v && v->is_bool()) c.primary = v->bool_val;
            doc.cameras.push_back(std::move(c));
        }
    }

    if (const auto* lights = json.find("lights"); lights && lights->is_array()) {
        for (const auto& lj : lights->array_val) {
            if (!lj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Light JSON entry must be object"));
            }
            SceneLight l;
            if (const auto* v = lj.find("name"); v && v->is_string()) l.name = v->string_val;
            if (const auto* v = lj.find("type"); v && v->is_string()) l.type = v->string_val;
            if (const auto* v = lj.find("dir")) {
                auto r = json_to_f3(v, "light.dir");
                if (!r) return std::unexpected(r.error());
                l.dir = *r;
            }
            if (const auto* v = lj.find("pos")) {
                auto r = json_to_f3(v, "light.pos");
                if (!r) return std::unexpected(r.error());
                l.pos = *r;
            }
            if (const auto* v = lj.find("color")) {
                auto r = json_to_f3(v, "light.color");
                if (!r) return std::unexpected(r.error());
                l.color = *r;
            }
            if (const auto* v = lj.find("intensity"); v) {
                auto r = json_to_f1(v, "light.intensity");
                if (!r) return std::unexpected(r.error());
                l.intensity = *r;
            }
            if (const auto* v = lj.find("range"); v) {
                auto r = json_to_f1(v, "light.range");
                if (!r) return std::unexpected(r.error());
                l.range = *r;
            }
            if (const auto* v = lj.find("inner_cone"); v) {
                auto r = json_to_f1(v, "light.inner_cone");
                if (!r) return std::unexpected(r.error());
                l.inner_cone_deg = *r;
            }
            if (const auto* v = lj.find("outer_cone"); v) {
                auto r = json_to_f1(v, "light.outer_cone");
                if (!r) return std::unexpected(r.error());
                l.outer_cone_deg = *r;
            }
            if (const auto* v = lj.find("size"); v) {
                auto r = json_to_f2(v, "light.size");
                if (!r) return std::unexpected(r.error());
                l.size = *r;
            }
            if (const auto* v = lj.find("right"); v) {
                auto r = json_to_f3(v, "light.right");
                if (!r) return std::unexpected(r.error());
                l.right = *r;
            }
            if (const auto* v = lj.find("up"); v) {
                auto r = json_to_f3(v, "light.up");
                if (!r) return std::unexpected(r.error());
                l.up = *r;
            }
            if (const auto* v = lj.find("cast_shadows"); v && v->is_bool()) {
                l.cast_shadows = v->bool_val;
            } else {
                l.cast_shadows = (l.type == "directional");
            }
            doc.lights.push_back(std::move(l));
        }
    }

    if (const auto* ents = json.find("entities"); ents && ents->is_array()) {
        for (const auto& ej : ents->array_val) {
            auto e = entity_from_json(ej);
            if (!e) return std::unexpected(e.error());
            doc.entities.push_back(std::move(*e));
        }
    }

    if (const auto* pis = json.find("prefab_instances"); pis && pis->is_array()) {
        for (const auto& pij : pis->array_val) {
            auto pi = prefab_instance_from_json(pij);
            if (!pi) return std::unexpected(pi.error());
            doc.prefab_instances.push_back(std::move(*pi));
        }
    }

    return doc;
}

Status validate_scene(const SceneDocument& doc) {
    auto is_finite_f3 = [](Float3 v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    auto is_finite_f4 = [](Float4 v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
    };

    if (doc.schema_version == 0u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Scene schema_version cannot be 0"));
    }
    if (doc.schema_version > kCurrentSceneSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("Unsupported scene schema version {} (engine supports up to version {})",
                        doc.schema_version, kCurrentSceneSchemaVersion)));
    }
    if (doc.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Scene name cannot be empty"));
    }
    if (!is_finite_f3(doc.settings.gravity) || !is_finite_f3(doc.settings.ambient) ||
        !is_finite_f3(doc.settings.fog_color) ||
        !std::isfinite(doc.settings.ibl_intensity) || doc.settings.ibl_intensity < 0.0f ||
        !std::isfinite(doc.settings.fog_density) || doc.settings.fog_density < 0.0f ||
        !std::isfinite(doc.settings.fog_height_falloff) || doc.settings.fog_height_falloff < 0.0f ||
        !std::isfinite(doc.settings.fog_start) || doc.settings.fog_start < 0.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Scene settings must contain valid finite values"));
    }
    if (!doc.settings.intro_sequence.empty()) {
        if (doc.settings.intro_sequence.starts_with("asset://")) {
            if (auto u = assets::AssetUuid::parse(doc.settings.intro_sequence); !u) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Invalid asset:// intro_sequence URI '" + doc.settings.intro_sequence + "'"));
            }
        } else if (const size_t scheme = doc.settings.intro_sequence.find("://");
                   scheme != std::string_view::npos) {
            if (doc.settings.intro_sequence.substr(0, scheme) != "file" ||
                doc.settings.intro_sequence.size() <= scheme + 3) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Unsupported intro_sequence URI scheme '" + doc.settings.intro_sequence + "'"));
            }
        }
    }

    std::unordered_set<std::string> cam_names;
    for (const SceneCamera& c : doc.cameras) {
        if (c.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Camera name cannot be empty"));
        }
        if (!cam_names.insert(c.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Duplicate camera name: " + c.name));
        }
        if (!is_finite_f3(c.pos) || !is_finite_f3(c.look_at)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Camera position/look_at must be finite: " + c.name));
        }
        if (!std::isfinite(c.fov) || !(c.fov > 0.0f && c.fov < 180.0f)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Camera fov must be in (0, 180): " + c.name));
        }
        if (!std::isfinite(c.near_z) || !std::isfinite(c.far_z) || !(c.near_z > 0.0f && c.far_z > c.near_z)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid camera near/far clip planes: " + c.name));
        }
    }

    std::unordered_set<std::string> light_names;
    for (const SceneLight& l : doc.lights) {
        if (l.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light name cannot be empty"));
        }
        if (!light_names.insert(l.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Duplicate light name: " + l.name));
        }
        if (l.type != "directional" && l.type != "point" && l.type != "spot" && l.type != "area") {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Unsupported light type '" + l.type + "' on light: " + l.name));
        }
        if (!std::isfinite(l.intensity) || l.intensity < 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light intensity must be finite and non-negative: " + l.name));
        }
        if (!std::isfinite(l.range) || l.range < 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light range must be finite and non-negative: " + l.name));
        }
        if (!is_finite_f3(l.color) || !is_finite_f3(l.pos)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light color/pos must be finite: " + l.name));
        }
        if (!is_finite_f3(l.dir) || !(length_sq(Vec3(l.dir)) > 1e-12f)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light direction must be finite and non-zero: " + l.name));
        }
        if (l.type == "area") {
            if (!std::isfinite(l.size.x) || !std::isfinite(l.size.y) || l.size.x <= 0.0f || l.size.y <= 0.0f ||
                !is_finite_f3(l.right) || !is_finite_f3(l.up)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Area light size/basis must be finite and positive: " + l.name));
            }
        }
        if (l.type == "spot") {
            if (!std::isfinite(l.inner_cone_deg) || !std::isfinite(l.outer_cone_deg) ||
                l.inner_cone_deg < 0.0f || l.outer_cone_deg <= 0.0f || l.outer_cone_deg >= 90.0f ||
                l.inner_cone_deg > l.outer_cone_deg) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Spot light cone angles must satisfy 0 <= inner <= outer < 90: " + l.name));
            }
        }
    }

    std::unordered_map<std::string, size_t> entity_index;
    std::unordered_set<EntityId> seen_ids;
    entity_index.reserve(doc.entities.size() + doc.prefab_instances.size());
    seen_ids.reserve(doc.entities.size() + doc.prefab_instances.size());
    for (size_t i = 0; i < doc.entities.size(); ++i) {
        const SceneEntity& e = doc.entities[i];
        if (e.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity name cannot be empty"));
        }
        if (e.id.is_valid() && !seen_ids.insert(e.id).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Duplicate persistent EntityId: " + e.id.to_string()));
        }
        if (!entity_index.emplace(e.name, i).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Duplicate entity name: " + e.name));
        }
        if (!is_finite_f3(e.pos) || !is_finite_f3(e.rot)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity pos/rot must be finite: " + e.name));
        }
        if (!is_finite_f3(e.scale) || !(e.scale.x > 0.0f && e.scale.y > 0.0f && e.scale.z > 0.0f)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity scale must be finite and strictly positive: " + e.name));
        }
        if (!e.mesh.empty()) {
            if (e.mesh.starts_with("proc://")) {
                if (!assets::is_supported_procedural_uri(e.mesh)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Unknown procedural mesh URI '" + e.mesh + "' on entity " + e.name));
                }
            } else if (e.mesh.starts_with("asset://")) {
                if (auto u = assets::AssetUuid::parse(e.mesh); !u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Invalid asset:// mesh URI '" + e.mesh + "' on entity " + e.name));
                }
            } else if (const size_t scheme = e.mesh.find("://"); scheme != std::string::npos) {
                if (e.mesh.substr(0, scheme) != "file") {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Unsupported mesh URI scheme '" + e.mesh + "' on entity " + e.name));
                }
            }
        }
        if (!e.material_graph_uri.empty()) {
            if (e.material_graph_uri.starts_with("asset://")) {
                if (auto u = assets::AssetUuid::parse(e.material_graph_uri); !u) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Invalid asset:// material_graph URI '" + e.material_graph_uri + "' on entity " + e.name));
                }
            } else if (const size_t scheme = e.material_graph_uri.find("://"); scheme != std::string::npos) {
                if (e.material_graph_uri.substr(0, scheme) != "file") {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Unsupported material_graph URI scheme '" + e.material_graph_uri + "' on entity " + e.name));
                }
            }
        }
        if (e.material) {
            const SceneMaterial& m = *e.material;
            if (!is_finite_f4(m.albedo) ||
                !std::isfinite(m.roughness) || m.roughness < 0.0f || m.roughness > 1.0f ||
                !std::isfinite(m.metallic) || m.metallic < 0.0f || m.metallic > 1.0f ||
                !std::isfinite(m.emissive) || m.emissive < 0.0f ||
                !is_finite_f3(m.emissive_color) ||
                m.emissive_color.x < 0.0f || m.emissive_color.y < 0.0f || m.emissive_color.z < 0.0f ||
                !std::isfinite(m.clearcoat) || m.clearcoat < 0.0f || m.clearcoat > 1.0f ||
                !std::isfinite(m.clearcoat_roughness) || m.clearcoat_roughness < 0.0f || m.clearcoat_roughness > 1.0f ||
                !std::isfinite(m.sheen) || m.sheen < 0.0f || m.sheen > 1.0f ||
                !is_finite_f3(m.sheen_color) ||
                !std::isfinite(m.subsurface) || m.subsurface < 0.0f || m.subsurface > 1.0f ||
                !is_finite_f3(m.subsurface_color) ||
                m.alpha_mode > 2u ||
                !std::isfinite(m.alpha_cutoff) || m.alpha_cutoff < 0.0f || m.alpha_cutoff > 1.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid PBR material parameters on entity: " + e.name));
            }
            auto validate_tex_uri = [&](std::string_view uri, std::string_view slot) -> Status {
                if (uri.empty()) return {};
                if (uri.starts_with("tex://")) {
                    if (!assets::is_supported_procedural_texture_uri(uri)) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Unknown procedural texture URI '" + std::string(uri) + "' in " +
                            std::string(slot) + " on entity " + e.name));
                    }
                    return {};
                }
                if (uri.starts_with("vt://")) {
                    if (uri.size() <= 5u) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Invalid vt:// virtual texture URI '" + std::string(uri) + "' in " +
                            std::string(slot) + " on entity " + e.name));
                    }
                    return {};
                }
                if (uri.starts_with("asset://")) {
                    if (auto u = assets::AssetUuid::parse(uri); !u) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Invalid asset:// texture URI '" + std::string(uri) + "' in " +
                            std::string(slot) + " on entity " + e.name));
                    }
                    return {};
                }
                if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
                    if (uri.substr(0, scheme) != "file" || uri.size() <= scheme + 3) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Unsupported texture URI '" + std::string(uri) + "' in " +
                            std::string(slot) + " on entity " + e.name));
                    }
                }
                return {};
            };
            if (auto st = validate_tex_uri(m.albedo_tex, "albedo_tex"); !st) return st;
            if (auto st = validate_tex_uri(m.normal_tex, "normal_tex"); !st) return st;
            if (auto st = validate_tex_uri(m.orm_tex, "orm_tex"); !st) return st;
            if (auto st = validate_tex_uri(m.emissive_tex, "emissive_tex"); !st) return st;
            if (auto st = validate_tex_uri(m.virtual_tex, "virtual_tex"); !st) return st;
        }
        if (e.skeleton) {
            const SceneSkeleton& sk = *e.skeleton;
            if (sk.uri.empty()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Skeleton URI cannot be empty on entity: " + e.name));
            }
            if (sk.uri.starts_with("asset://")) {
                if (auto u = assets::AssetUuid::parse(sk.uri); !u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Invalid asset:// skeleton URI '" + sk.uri + "' on entity " + e.name));
                }
            } else if (const size_t scheme = sk.uri.find("://"); scheme != std::string_view::npos) {
                if (sk.uri.substr(0, scheme) != "file" || sk.uri.size() <= scheme + 3) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Unsupported skeleton URI scheme '" + sk.uri + "' on entity " + e.name));
                }
            }
            if (!sk.anim_graph_uri.empty()) {
                if (sk.anim_graph_uri.starts_with("asset://")) {
                    if (auto u = assets::AssetUuid::parse(sk.anim_graph_uri); !u) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Invalid asset:// anim_graph URI '" + sk.anim_graph_uri + "' on entity " + e.name));
                    }
                } else if (const size_t scheme = sk.anim_graph_uri.find("://"); scheme != std::string_view::npos) {
                    if (sk.anim_graph_uri.substr(0, scheme) != "file" || sk.anim_graph_uri.size() <= scheme + 3) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Unsupported anim_graph URI scheme '" + sk.anim_graph_uri + "' on entity " + e.name));
                    }
                }
            }
            if (!std::isfinite(sk.speed) || sk.speed < 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Skeleton playback speed must be finite and >= 0 on entity: " + e.name));
            }
        }
        if (e.audio) {
            const SceneAudio& au = *e.audio;
            if (au.uri.empty()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Audio URI cannot be empty on entity: " + e.name));
            }
            if (au.uri.starts_with("audio://")) {
                const std::string_view spec = std::string_view(au.uri).substr(8);
                auto valid_freq_arg = [](std::string_view arg) -> bool {
                    if (arg.empty()) return false;
                    float f = 0.0f;
                    const auto [ptr, ec] = stratum::core::from_chars_fp(arg.data(), arg.data() + arg.size(), f);
                    return ec == std::errc{} && ptr == arg.data() + arg.size() &&
                           std::isfinite(f) && f > 0.0f;
                };
                const bool ok =
                    (spec == "noise") ||
                    (spec == "sine") ||
                    (spec.starts_with("sine/") && valid_freq_arg(spec.substr(5))) ||
                    (spec == "pulse") ||
                    (spec.starts_with("pulse/") && valid_freq_arg(spec.substr(6)));
                if (!ok) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Unknown procedural audio URI '" + au.uri + "' on entity " + e.name));
                }
            } else if (au.uri.starts_with("asset://")) {
                if (auto u = assets::AssetUuid::parse(au.uri); !u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Invalid asset:// audio URI '" + au.uri + "' on entity " + e.name));
                }
            } else if (const size_t scheme = au.uri.find("://"); scheme != std::string_view::npos) {
                if (au.uri.substr(0, scheme) != "file" || au.uri.size() <= scheme + 3) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Unsupported audio URI scheme '" + au.uri + "' on entity " + e.name));
                }
            }
            if (!std::isfinite(au.volume) || au.volume < 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Audio volume must be >= 0 on entity: " + e.name));
            }
            if (!std::isfinite(au.pitch) || au.pitch <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Audio pitch must be > 0 on entity: " + e.name));
            }
            if (!std::isfinite(au.min_distance) || !std::isfinite(au.max_distance) ||
                au.min_distance <= 0.0f || au.max_distance <= au.min_distance) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Audio min_distance must be > 0 and max_distance > min_distance on entity: " + e.name));
            }
        }
        if (e.script) {
            const SceneScript& sc = *e.script;
            if (sc.uri.empty()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Script URI cannot be empty on entity: " + e.name));
            }
            if (sc.uri.starts_with("asset://")) {
                if (auto u = assets::AssetUuid::parse(sc.uri); !u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Invalid asset:// script URI '" + sc.uri + "' on entity " + e.name));
                }
            } else if (const size_t scheme = sc.uri.find("://"); scheme != std::string_view::npos) {
                if (sc.uri.substr(0, scheme) != "file" || sc.uri.size() <= scheme + 3) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Unsupported script URI scheme '" + sc.uri + "' on entity " + e.name));
                }
            }
            if (!sc.kind.empty() && sc.kind != "vm" && sc.kind != "module" &&
                sc.kind != "native" && sc.kind != "stscript" &&
                sc.kind != "blueprint" && sc.kind != "stbp") {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Invalid script kind '" + sc.kind + "' on entity " + e.name));
            }
        }
        if (e.network) {
            if (!std::isfinite(e.network->interest_radius) || e.network->interest_radius <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Network interest_radius must be > 0 on entity: " + e.name));
            }
        }
        if (e.physics) {
            const ScenePhysics& p = *e.physics;
            if (!std::isfinite(p.mass) || !std::isfinite(p.restitution) || !std::isfinite(p.friction) ||
                !std::isfinite(p.linear_damping) || !std::isfinite(p.angular_damping) ||
                !std::isfinite(p.plane_offset)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Physics parameters must be finite on entity: " + e.name));
            }
            if (p.body == ecs::BodyType::Dynamic && p.mass <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Dynamic rigid body mass must be > 0 on entity: " + e.name));
            }
            if (p.mass < 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Rigid body mass cannot be negative on entity: " + e.name));
            }
            if (p.shape == ecs::ShapeType::Box &&
                (!is_finite_f3(p.half_extents) ||
                 !(p.half_extents.x > 0.0f && p.half_extents.y > 0.0f && p.half_extents.z > 0.0f))) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Box half_extents must be finite and positive on entity: " + e.name));
            }
            if ((p.shape == ecs::ShapeType::Sphere || p.shape == ecs::ShapeType::Capsule) &&
                (!std::isfinite(p.radius) || p.radius <= 0.0f)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Collider radius must be finite and positive on entity: " + e.name));
            }
            if (p.shape == ecs::ShapeType::Capsule &&
                (!std::isfinite(p.half_height) || p.half_height <= 0.0f)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Capsule half_height must be finite and positive on entity: " + e.name));
            }
            if (p.shape == ecs::ShapeType::Plane &&
                (!is_finite_f3(p.plane_normal) || !(length_sq(Vec3(p.plane_normal)) > 1e-12f))) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Plane normal must be finite and non-zero on entity: " + e.name));
            }
        }
        if (e.character_controller) {
            const SceneCharacterController& cc = *e.character_controller;
            if (!std::isfinite(cc.radius) || cc.radius <= 0.0f ||
                !std::isfinite(cc.half_height) || cc.half_height < 0.0f ||
                !std::isfinite(cc.max_slope_deg) || cc.max_slope_deg <= 0.0f || cc.max_slope_deg >= 90.0f ||
                !std::isfinite(cc.step_height) || cc.step_height < 0.0f ||
                !std::isfinite(cc.skin_width) || cc.skin_width <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid character_controller parameters on entity: " + e.name));
            }
        }
        if (e.nav_agent) {
            const SceneNavAgent& na = *e.nav_agent;
            if (!std::isfinite(na.radius) || na.radius <= 0.0f ||
                !std::isfinite(na.height) || na.height <= 0.0f ||
                !std::isfinite(na.max_speed) || na.max_speed <= 0.0f ||
                !std::isfinite(na.max_acceleration) || na.max_acceleration <= 0.0f ||
                !is_finite_f3(na.target)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid nav_agent parameters on entity: " + e.name));
            }
        }
        if (e.ai_agent) {
            const SceneAiAgent& ai = *e.ai_agent;
            if (!ai.behavior_tree_uri.empty()) {
                if (ai.behavior_tree_uri.starts_with("asset://")) {
                    if (auto u = assets::AssetUuid::parse(ai.behavior_tree_uri); !u) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Invalid asset:// behavior_tree URI '" + ai.behavior_tree_uri + "' on entity " + e.name));
                    }
                } else if (const size_t scheme = ai.behavior_tree_uri.find("://"); scheme != std::string_view::npos) {
                    if (ai.behavior_tree_uri.substr(0, scheme) != "file" || ai.behavior_tree_uri.size() <= scheme + 3) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                            "Unsupported behavior_tree URI scheme '" + ai.behavior_tree_uri + "' on entity " + e.name));
                    }
                }
            }
            if (!std::isfinite(ai.sight_range) || ai.sight_range < 0.0f ||
                !std::isfinite(ai.fov_deg) || ai.fov_deg <= 0.0f || ai.fov_deg > 360.0f ||
                !std::isfinite(ai.eye_height) ||
                !std::isfinite(ai.hearing_range) || ai.hearing_range < 0.0f ||
                !std::isfinite(ai.hearing_threshold) || ai.hearing_threshold < 0.0f ||
                !std::isfinite(ai.memory_duration_sec) || ai.memory_duration_sec < 0.0f ||
                !is_finite_f3(ai.patrol_a) || !is_finite_f3(ai.patrol_b)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid ai_agent parameters on entity: " + e.name));
            }
        }
        if (e.cloth) {
            const SceneCloth& cl = *e.cloth;
            if (cl.cols < 2u || cl.cols > 128u || cl.rows < 2u || cl.rows > 128u ||
                !std::isfinite(cl.width) || cl.width <= 0.0f ||
                !std::isfinite(cl.height) || cl.height <= 0.0f ||
                !std::isfinite(cl.bottom_width) || cl.bottom_width <= 0.0f ||
                cl.pin_mode > 4u ||
                !std::isfinite(cl.stretch_compliance) || cl.stretch_compliance < 0.0f ||
                !std::isfinite(cl.bend_compliance) || cl.bend_compliance < 0.0f ||
                !std::isfinite(cl.damping) || cl.damping < 0.0f ||
                !is_finite_f3(cl.wind_velocity) ||
                !std::isfinite(cl.wind_turbulence) || cl.wind_turbulence < 0.0f ||
                cl.substeps == 0u || cl.substeps > 16u ||
                cl.solver_iterations == 0u || cl.solver_iterations > 16u ||
                !is_finite_f3(cl.attach_offset) || !is_finite_f3(cl.capsule_a) || !is_finite_f3(cl.capsule_b) ||
                !std::isfinite(cl.capsule_radius) || cl.capsule_radius <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid cloth parameters on entity: " + e.name));
            }
        }
        if (e.hair) {
            const SceneHair& hr = *e.hair;
            if (hr.guide_strand_count == 0u || hr.guide_strand_count > 1024u ||
                hr.points_per_strand < 3u || hr.points_per_strand > 32u ||
                hr.child_strands_per_guide == 0u || hr.child_strands_per_guide > 16u ||
                hr.spline_subdivisions == 0u || hr.spline_subdivisions > 4u ||
                !std::isfinite(hr.strand_length) || hr.strand_length <= 0.0f ||
                !std::isfinite(hr.root_width) || hr.root_width <= 0.0f ||
                !std::isfinite(hr.tip_width) || hr.tip_width <= 0.0f ||
                !std::isfinite(hr.scalp_radius) || hr.scalp_radius <= 0.0f ||
                !is_finite_f3(hr.wind_velocity) || !is_finite_f3(hr.root_color) || !is_finite_f3(hr.tip_color) ||
                !std::isfinite(hr.roughness) || hr.roughness < 0.02f || hr.roughness > 1.0f ||
                hr.substeps == 0u || hr.substeps > 16u ||
                hr.solver_iterations == 0u || hr.solver_iterations > 16u) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid hair parameters on entity: " + e.name));
            }
        }
        if (e.atmosphere) {
            const SceneAtmosphere& at = *e.atmosphere;
            if (!std::isfinite(at.planet_radius_km) || at.planet_radius_km < 100.0f ||
                !std::isfinite(at.atmosphere_height_km) || at.atmosphere_height_km < 10.0f ||
                !is_finite_f3(at.rayleigh_scattering_km) || !is_finite_f3(at.ozone_absorption_km) ||
                !is_finite_f3(at.ground_albedo) ||
                !std::isfinite(at.rayleigh_scale_height_km) || at.rayleigh_scale_height_km <= 0.0f ||
                !std::isfinite(at.mie_scale_height_km) || at.mie_scale_height_km <= 0.0f ||
                !std::isfinite(at.mie_anisotropy) || at.mie_anisotropy < -0.99f || at.mie_anisotropy > 0.99f ||
                !std::isfinite(at.sun_elevation_deg) || !std::isfinite(at.sun_azimuth_deg)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid atmosphere parameters on entity: " + e.name));
            }
        }
        if (e.volumetric_clouds) {
            const SceneVolumetricClouds& vc = *e.volumetric_clouds;
            if (!std::isfinite(vc.altitude_bottom_m) || vc.altitude_bottom_m <= 0.0f ||
                !std::isfinite(vc.altitude_top_m) || vc.altitude_top_m <= vc.altitude_bottom_m ||
                !std::isfinite(vc.coverage) || vc.coverage < 0.0f || vc.coverage > 1.0f ||
                !std::isfinite(vc.density) || vc.density < 0.0f ||
                !is_finite_f3(vc.wind_velocity) ||
                !std::isfinite(vc.shadow_strength) || vc.shadow_strength < 0.0f || vc.shadow_strength > 1.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid volumetric_clouds parameters on entity: " + e.name));
            }
        }
        if (e.nav_obstacle) {
            const SceneNavObstacle& no = *e.nav_obstacle;
            if (no.shape > 1u ||
                (no.shape == 0u && (!is_finite_f3(no.half_extents) ||
                                    no.half_extents.x <= 0.0f || no.half_extents.y <= 0.0f || no.half_extents.z <= 0.0f)) ||
                (no.shape == 1u && (!std::isfinite(no.radius) || no.radius <= 0.0f ||
                                    !std::isfinite(no.height) || no.height <= 0.0f))) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid nav_obstacle parameters on entity: " + e.name));
            }
        }
        if (e.particle_emitter) {
            const SceneParticleEmitter& pe = *e.particle_emitter;
            bool curves_ok = (pe.color_key_count >= 1u && pe.color_key_count <= 4u &&
                              pe.size_key_count >= 1u && pe.size_key_count <= 4u);
            if (curves_ok) {
                for (uint32_t k = 0u; k < pe.color_key_count; ++k) {
                    if (!is_finite_f4(pe.color_keys[k]) || !std::isfinite(pe.color_times[k]) ||
                        pe.color_times[k] < 0.0f || pe.color_times[k] > 1.0f ||
                        (k > 0u && pe.color_times[k] < pe.color_times[k - 1u])) {
                        curves_ok = false;
                        break;
                    }
                }
            }
            if (curves_ok) {
                for (uint32_t k = 0u; k < pe.size_key_count; ++k) {
                    if (!std::isfinite(pe.size_keys[k]) || pe.size_keys[k] < 0.0f ||
                        !std::isfinite(pe.size_times[k]) || pe.size_times[k] < 0.0f || pe.size_times[k] > 1.0f ||
                        (k > 0u && pe.size_times[k] < pe.size_times[k - 1u])) {
                        curves_ok = false;
                        break;
                    }
                }
            }
            const bool sub_ok = (pe.sub_emitter_trigger <= 2u) &&
                                (pe.sub_emitter_trigger == 0u ||
                                 (pe.sub_emitter_count >= 1u && pe.sub_emitter_count <= 8u &&
                                  std::isfinite(pe.sub_emitter_speed_min) && pe.sub_emitter_speed_min >= 0.0f &&
                                  std::isfinite(pe.sub_emitter_speed_max) && pe.sub_emitter_speed_max >= pe.sub_emitter_speed_min &&
                                  std::isfinite(pe.sub_emitter_lifetime_min) && pe.sub_emitter_lifetime_min > 0.0f &&
                                  std::isfinite(pe.sub_emitter_lifetime_max) && pe.sub_emitter_lifetime_max >= pe.sub_emitter_lifetime_min &&
                                  std::isfinite(pe.sub_emitter_size_start) && pe.sub_emitter_size_start >= 0.0f &&
                                  std::isfinite(pe.sub_emitter_size_end) && pe.sub_emitter_size_end >= 0.0f &&
                                  is_finite_f4(pe.sub_emitter_color_start) && is_finite_f4(pe.sub_emitter_color_end) &&
                                  std::isfinite(pe.sub_emitter_gravity_scale) &&
                                  std::isfinite(pe.sub_emitter_drag) && pe.sub_emitter_drag >= 0.0f));
            const bool ribbon_ok = !pe.ribbon_enabled ||
                                   (pe.ribbon_max_points >= 2u && pe.ribbon_max_points <= 256u &&
                                    std::isfinite(pe.ribbon_lifetime) && pe.ribbon_lifetime > 0.0f &&
                                    std::isfinite(pe.ribbon_min_dist) && pe.ribbon_min_dist > 0.0f &&
                                    std::isfinite(pe.ribbon_width_start) && pe.ribbon_width_start >= 0.0f &&
                                    std::isfinite(pe.ribbon_width_end) && pe.ribbon_width_end >= 0.0f &&
                                    is_finite_f4(pe.ribbon_color_start) && is_finite_f4(pe.ribbon_color_end));
            if (!pe.vfx_uri.empty()) {
                for (unsigned char ch : pe.vfx_uri) {
                    if (ch < 0x20u || ch == 0x7Fu) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                                                          "Invalid control character in particle_emitter.vfx_uri on entity: " + e.name));
                    }
                }
                if (pe.vfx_uri.starts_with("asset://")) {
                    const std::string_view uuid_part = std::string_view(pe.vfx_uri).substr(8u);
                    if (!assets::AssetUuid::parse(uuid_part).has_value()) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                                                          "Invalid asset:// UUID in particle_emitter.vfx_uri on entity: " + e.name));
                    }
                } else if (pe.vfx_uri == "file://") {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Empty file:// URI in particle_emitter.vfx_uri on entity: " + e.name));
                }
            }
            if (pe.max_particles == 0u || pe.max_particles > 16384u ||
                !std::isfinite(pe.spawn_rate) || pe.spawn_rate < 0.0f ||
                !std::isfinite(pe.burst_interval) || pe.burst_interval < 0.0f ||
                !std::isfinite(pe.lifetime_min) || pe.lifetime_min <= 0.0f ||
                !std::isfinite(pe.lifetime_max) || pe.lifetime_max < pe.lifetime_min ||
                pe.shape > 4u || pe.space > 1u || pe.blend_mode > 1u ||
                !std::isfinite(pe.shape_radius) || pe.shape_radius < 0.0f ||
                !std::isfinite(pe.cone_angle_deg) || pe.cone_angle_deg < 0.0f || pe.cone_angle_deg > 89.5f ||
                !is_finite_f3(pe.box_extents) || pe.box_extents.x < 0.0f || pe.box_extents.y < 0.0f || pe.box_extents.z < 0.0f ||
                !is_finite_f3(pe.emit_direction) ||
                !std::isfinite(pe.speed_min) || pe.speed_min < 0.0f ||
                !std::isfinite(pe.speed_max) || pe.speed_max < pe.speed_min ||
                !std::isfinite(pe.spread_deg) || pe.spread_deg < 0.0f || pe.spread_deg > 180.0f ||
                !std::isfinite(pe.gravity_scale) ||
                !std::isfinite(pe.drag) || pe.drag < 0.0f ||
                !std::isfinite(pe.angular_vel_min) || !std::isfinite(pe.angular_vel_max) || pe.angular_vel_max < pe.angular_vel_min ||
                !std::isfinite(pe.soft_fade_dist) || pe.soft_fade_dist < 0.0f ||
                !curves_ok || !sub_ok || !ribbon_ok) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid particle_emitter parameters on entity: " + e.name));
            }
        }
        if (e.terrain) {
            const SceneTerrain& tr = *e.terrain;
            if (tr.width < 2u || tr.width > 4096u || tr.depth < 2u || tr.depth > 4096u ||
                !std::isfinite(tr.world_size_x) || tr.world_size_x <= 0.0f ||
                !std::isfinite(tr.world_size_z) || tr.world_size_z <= 0.0f ||
                !std::isfinite(tr.height_scale) || tr.height_scale <= 0.0f ||
                tr.procedural_octaves < 1u || tr.procedural_octaves > 10u ||
                !std::isfinite(tr.procedural_frequency) || tr.procedural_frequency <= 0.0f ||
                !std::isfinite(tr.procedural_lacunarity) || tr.procedural_lacunarity <= 0.0f ||
                !std::isfinite(tr.procedural_gain) || tr.procedural_gain < 0.0f ||
                !std::isfinite(tr.procedural_ridge) || tr.procedural_ridge < 0.0f || tr.procedural_ridge > 1.0f ||
                !std::isfinite(tr.flat_center_radius) || tr.flat_center_radius < 0.0f ||
                !std::isfinite(tr.flat_center_blend) || tr.flat_center_blend < 0.0f ||
                !std::isfinite(tr.flat_center_height) ||
                !std::isfinite(tr.flat_center_xz.x) || !std::isfinite(tr.flat_center_xz.y) ||
                !std::isfinite(tr.rock_slope_deg) || tr.rock_slope_deg <= 0.0f || tr.rock_slope_deg >= 90.0f ||
                !std::isfinite(tr.snow_height_frac) || tr.snow_height_frac < 0.0f || tr.snow_height_frac > 1.0f ||
                !std::isfinite(tr.dirt_height_frac) || tr.dirt_height_frac < 0.0f || tr.dirt_height_frac > 1.0f ||
                tr.lod_max_depth < 1u || tr.lod_max_depth > 6u ||
                tr.leaf_grid_cells < 4u || tr.leaf_grid_cells > 256u ||
                !std::isfinite(tr.lod_distance_scale) || tr.lod_distance_scale <= 0.0f ||
                !std::isfinite(tr.geometric_error_threshold) || tr.geometric_error_threshold < 0.0f ||
                !std::isfinite(tr.skirt_depth) || tr.skirt_depth < 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid terrain parameters on entity: " + e.name));
            }
            for (uint32_t li = 0u; li < 4u; ++li) {
                if (!is_finite_f3(tr.layer_albedo[li]) ||
                    !std::isfinite(tr.layer_roughness[li]) || tr.layer_roughness[li] < 0.0f || tr.layer_roughness[li] > 1.0f ||
                    !std::isfinite(tr.layer_metallic[li]) || tr.layer_metallic[li] < 0.0f || tr.layer_metallic[li] > 1.0f ||
                    !std::isfinite(tr.layer_tiling[li]) || tr.layer_tiling[li] <= 0.0f) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Invalid terrain layer PBR parameters on entity: " + e.name));
                }
            }
        }
        if (e.foliage) {
            const SceneFoliage& fl = *e.foliage;
            if (!std::isfinite(fl.global_wind_strength) || fl.global_wind_strength < 0.0f ||
                !std::isfinite(fl.global_cull_scale) || fl.global_cull_scale <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid foliage parameters on entity: " + e.name));
            }
            for (const SceneFoliageLayer& l : fl.layers) {
                if (l.mesh.empty() ||
                    !is_finite_f4(l.albedo) ||
                    !std::isfinite(l.roughness) || l.roughness < 0.0f || l.roughness > 1.0f ||
                    !std::isfinite(l.metallic) || l.metallic < 0.0f || l.metallic > 1.0f ||
                    !std::isfinite(l.alpha_cutoff) || l.alpha_cutoff < 0.0f || l.alpha_cutoff > 1.0f ||
                    l.placement_mode > 1u ||
                    !std::isfinite(l.min_spacing) || l.min_spacing <= 0.0f ||
                    !std::isfinite(l.density_scale) || l.density_scale <= 0.0f ||
                    !std::isfinite(l.min_height) || !std::isfinite(l.max_height) || l.min_height > l.max_height ||
                    !std::isfinite(l.max_slope_deg) || l.max_slope_deg < 0.0f || l.max_slope_deg > 90.0f ||
                    l.splat_layer < -1 || l.splat_layer > 3 ||
                    !std::isfinite(l.min_splat_weight) || l.min_splat_weight < 0.0f || l.min_splat_weight > 1.0f ||
                    !std::isfinite(l.min_scale) || l.min_scale <= 0.0f ||
                    !std::isfinite(l.max_scale) || l.max_scale <= 0.0f || l.min_scale > l.max_scale ||
                    !std::isfinite(l.align_to_normal) || l.align_to_normal < 0.0f || l.align_to_normal > 1.0f ||
                    !std::isfinite(l.wind_strength) || l.wind_strength < 0.0f ||
                    !std::isfinite(l.wind_frequency) || l.wind_frequency < 0.0f ||
                    !std::isfinite(l.cull_distance) || l.cull_distance <= 0.0f ||
                    l.max_instances == 0u || l.max_instances > 262144u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Invalid foliage layer parameters on entity: " + e.name));
                }
                for (const auto& b : l.exclusion_boxes) {
                    if (!is_finite_f3(b.min) || !is_finite_f3(b.max)) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                                                          "Non-finite foliage exclusion box on entity: " + e.name));
                    }
                }
                if (l.density_map_width > 0u || l.density_map_height > 0u || !l.density_map_values.empty()) {
                    const size_t expected = static_cast<size_t>(l.density_map_width) * static_cast<size_t>(l.density_map_height);
                    if (expected == 0u || l.density_map_values.size() != expected) {
                        return std::unexpected(make_error(ErrorCode::ValidationError,
                                                          "Invalid foliage density map dimensions on entity: " + e.name));
                    }
                    for (float dv : l.density_map_values) {
                        if (!std::isfinite(dv)) {
                            return std::unexpected(make_error(ErrorCode::ValidationError,
                                                              "Non-finite foliage density map value on entity: " + e.name));
                        }
                    }
                }
            }
        }
        for (const auto& [cname, cprops] : e.custom_components) {
            if (!cprops.is_object()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Custom component '" + cname + "' on entity '" + e.name + "' must be an object"));
            }
            if (auto desc = ecs::TypeRegistry::instance().find_by_name(cname);
                desc && desc->is_plugin_component) {
                for (const auto& [pname, pval] : cprops.object_val) {
                    const ecs::PropertyMeta* pm = desc->find_property(pname);
                    if (!pm) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Unknown custom component property '" + cname + "." + pname + "' on entity '" + e.name + "'"));
                    }
                    if (!pm->read_only) {
                        auto pv = property_value_from_json(pval, pm->type, pm);
                        if (!pv) return std::unexpected(pv.error());
                        auto validated = ecs::validate_and_coerce_property_value(*pm, *pv, ecs::RangePolicy::Reject, true);
                        if (!validated) return std::unexpected(validated.error());
                    }
                }
            }
        }
    }

    // Validate prefab instances and include them in the shared name/parent namespace
    for (size_t k = 0; k < doc.prefab_instances.size(); ++k) {
        const ScenePrefabInstance& pi = doc.prefab_instances[k];
        if (pi.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Prefab instance name cannot be empty"));
        }
        if (pi.instance_id.is_valid() && !seen_ids.insert(pi.instance_id).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Duplicate prefab instance EntityId: " + pi.instance_id.to_string()));
        }
        if (!entity_index.emplace(pi.name, doc.entities.size() + k).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Duplicate entity/prefab_instance name: " + pi.name));
        }
        if (pi.prefab_uri.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Prefab instance missing prefab_uri: " + pi.name));
        }
        if (pi.prefab_uri.starts_with("asset://")) {
            if (auto u = assets::AssetUuid::parse(pi.prefab_uri); !u) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid asset:// prefab URI '" + pi.prefab_uri + "' on " + pi.name));
            }
        } else if (const size_t scheme = pi.prefab_uri.find("://"); scheme != std::string::npos) {
            if (pi.prefab_uri.substr(0, scheme) != "file" || pi.prefab_uri.size() <= scheme + 3) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Unsupported prefab URI scheme '" + pi.prefab_uri + "' on " + pi.name));
            }
        }
        if (!is_finite_f3(pi.pos) || !is_finite_f3(pi.rot)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Prefab instance pos/rot must be finite: " + pi.name));
        }
        if (!is_finite_f3(pi.scale) || !(pi.scale.x > 0.0f && pi.scale.y > 0.0f && pi.scale.z > 0.0f)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Prefab instance scale must be finite and strictly positive: " + pi.name));
        }
        for (const PrefabOverride& ov : pi.overrides) {
            if (ov.field_path.empty()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Prefab override field_path cannot be empty on " + pi.name));
            }
        }
    }

    // Validate parent references and detect cycles across entities + prefab instances
    const size_t total_nodes = doc.entities.size() + doc.prefab_instances.size();
    auto node_name = [&](size_t idx) -> const std::string& {
        return idx < doc.entities.size() ? doc.entities[idx].name : doc.prefab_instances[idx - doc.entities.size()].name;
    };
    auto node_parent = [&](size_t idx) -> const std::string& {
        return idx < doc.entities.size() ? doc.entities[idx].parent : doc.prefab_instances[idx - doc.entities.size()].parent;
    };
    std::vector<uint8_t> visit_state(total_nodes, 0); // 0=unvisited, 1=visiting, 2=safe
    for (size_t i = 0; i < total_nodes; ++i) {
        if (visit_state[i] == 2) continue;
        size_t cur = i;
        std::vector<size_t> path;
        while (true) {
            if (visit_state[cur] == 2) break;
            if (visit_state[cur] == 1) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Parent hierarchy cycle involving entity: " + node_name(cur)));
            }
            visit_state[cur] = 1;
            path.push_back(cur);
            const std::string& p_name = node_parent(cur);
            if (p_name.empty()) break;
            if (p_name == node_name(cur)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Entity cannot parent itself: " + node_name(cur)));
            }
            auto it = entity_index.find(p_name);
            if (it == entity_index.end()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Entity '" + node_name(cur) + "' references missing parent '" + p_name + "'"));
            }
            cur = it->second;
        }
        for (size_t idx : path) {
            visit_state[idx] = 2;
        }
    }

    return {};
}

Result<EntityMap> instantiate_scene(const SceneDocument& doc,
                                    ecs::World& world,
                                    assets::AssetRegistry& registry,
                                    const std::filesystem::path& base_dir) {
    auto staged = StagedScene::stage_document(doc, registry, base_dir, false);
    if (!staged) {
        return std::unexpected(staged.error());
    }
    return staged->commit_instantiate(world);
}

void collect_world_asset_refs(const ecs::World& world,
                              std::unordered_set<uint64_t>& out_meshes,
                              std::unordered_set<uint64_t>& out_textures) {
    world.each<ecs::MeshRendererComponent>([&](ecs::Entity, const ecs::MeshRendererComponent& mr) {
        if (mr.mesh_asset_id != 0) {
            out_meshes.insert(mr.mesh_asset_id);
        }
    });
    world.each<ecs::MaterialComponent>([&](ecs::Entity, const ecs::MaterialComponent& mc) {
        if (mc.albedo_tex_id != 0)   out_textures.insert(mc.albedo_tex_id);
        if (mc.normal_tex_id != 0)   out_textures.insert(mc.normal_tex_id);
        if (mc.orm_tex_id != 0)      out_textures.insert(mc.orm_tex_id);
        if (mc.emissive_tex_id != 0) out_textures.insert(mc.emissive_tex_id);
    });
    world.each<ecs::ParticleEmitterComponent>([&](ecs::Entity, const ecs::ParticleEmitterComponent& pe) {
        if (pe.texture_asset_id != 0) out_textures.insert(pe.texture_asset_id);
    });
    world.each<ecs::TerrainComponent>([&](ecs::Entity, const ecs::TerrainComponent& tc) {
        for (uint64_t tid : tc.layer_albedo_tex_id) {
            if (tid != 0u) out_textures.insert(tid);
        }
    });
    world.each<ecs::FoliageComponent>([&](ecs::Entity, const ecs::FoliageComponent& fc) {
        if (auto fd = terrain::foliage_data_from_component(fc)) {
            for (const auto& layer : fd->layers()) {
                if (layer.desc.mesh_asset_id != 0u) out_meshes.insert(layer.desc.mesh_asset_id);
                if (layer.desc.albedo_tex_id != 0u) out_textures.insert(layer.desc.albedo_tex_id);
            }
        }
    });
}

std::vector<std::string> extract_scene_dependencies(const SceneDocument& doc) {
    std::vector<std::string> deps;
    std::unordered_set<std::string> seen;
    auto add_dep = [&](std::string_view uri) {
        if (uri.empty() || uri.starts_with("proc://") || uri.starts_with("tex://") ||
            uri.starts_with("vt://") || uri.starts_with("audio://") || uri.starts_with("data:")) {
            return;
        }
        if (seen.emplace(uri).second) {
            deps.emplace_back(uri);
        }
    };

    add_dep(doc.settings.sky_hdr);
    add_dep(doc.settings.intro_sequence);

    for (const SceneEntity& e : doc.entities) {
        add_dep(e.mesh);
        add_dep(e.material_graph_uri);
        if (e.material) {
            add_dep(e.material->albedo_tex);
            add_dep(e.material->normal_tex);
            add_dep(e.material->orm_tex);
            add_dep(e.material->emissive_tex);
            add_dep(e.material->virtual_tex);
        }
        if (e.skeleton) {
            add_dep(e.skeleton->uri);
            add_dep(e.skeleton->anim_graph_uri);
        }
        if (e.ai_agent) {
            add_dep(e.ai_agent->behavior_tree_uri);
        }
        if (e.audio) {
            add_dep(e.audio->uri);
        }
        if (e.script) {
            add_dep(e.script->uri);
        }
        if (e.particle_emitter) {
            add_dep(e.particle_emitter->texture_uri);
            add_dep(e.particle_emitter->vfx_uri);
        }
        if (e.terrain) {
            add_dep(e.terrain->heightmap_uri);
            for (const std::string& luri : e.terrain->layer_albedo_uri) {
                add_dep(luri);
            }
        }
        if (e.foliage) {
            add_dep(e.foliage->foliage_uri);
            for (const SceneFoliageLayer& fl : e.foliage->layers) {
                add_dep(fl.mesh);
                add_dep(fl.albedo_tex);
            }
        }
    }
    for (const ScenePrefabInstance& pi : doc.prefab_instances) {
        add_dep(pi.prefab_uri);
        for (const PrefabOverride& ov : pi.overrides) {
            if (ov.remove_component) continue;
            if (ov.value.is_string() &&
                (ov.field_path == "mesh" ||
                 ov.field_path == "material_graph" ||
                 ov.field_path == "material.albedo_tex" ||
                 ov.field_path == "material.normal_tex" ||
                 ov.field_path == "material.orm_tex" ||
                 ov.field_path == "material.emissive_tex" ||
                 ov.field_path == "material.virtual_tex" ||
                 ov.field_path == "audio.uri" ||
                 ov.field_path == "script.uri" ||
                 ov.field_path == "skeleton.uri" ||
                 ov.field_path == "skeleton.anim_graph" ||
                 ov.field_path == "ai_agent.behavior_tree" ||
                 ov.field_path == "particle_emitter.texture_uri" ||
                 ov.field_path == "particle_emitter.vfx_uri" ||
                 ov.field_path == "terrain.heightmap_uri" ||
                 ov.field_path == "terrain.heightmap" ||
                 ov.field_path == "foliage.foliage_uri" ||
                 ov.field_path == "foliage.uri" ||
                 (ov.field_path.starts_with("foliage.layer.") &&
                  (ov.field_path.ends_with(".mesh") || ov.field_path.ends_with(".albedo_tex"))))) {
                add_dep(ov.value.string_val);
            } else if (ov.value.is_object()) {
                if (const auto* u = ov.value.find("uri"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("anim_graph"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("behavior_tree"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("texture_uri"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("vfx_uri"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("heightmap_uri"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("foliage_uri"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("albedo_tex"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("normal_tex"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("orm_tex"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("emissive_tex"); u && u->is_string()) add_dep(u->string_val);
                if (const auto* u = ov.value.find("virtual_tex"); u && u->is_string()) add_dep(u->string_val);
            }
        }
    }
    return deps;
}

Result<std::vector<std::string>> extract_scene_dependencies(const std::filesystem::path& scene_path) {
    auto doc = load_stscene(scene_path);
    if (!doc) {
        return std::unexpected(doc.error());
    }
    return extract_scene_dependencies(*doc);
}

// ============================================================================
// Rank 11 Reflection Bridge (ECS TypeRegistry <-> SceneDocument / JsonValue)
// ============================================================================

namespace {

[[nodiscard]] Float3 quat_to_euler_xyz_deg(Quat q) noexcept {
    // Normalize quaternion defensively
    const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (len > 1e-6f) {
        q.x /= len; q.y /= len; q.z /= len; q.w /= len;
    }
    const float sinr_cosp = 2.0f * (q.w * q.x + q.y * q.z);
    const float cosr_cosp = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);
    const float roll = std::atan2(sinr_cosp, cosr_cosp);

    const float sinp = std::clamp(2.0f * (q.w * q.y - q.z * q.x), -1.0f, 1.0f);
    const float pitch = std::asin(sinp);

    const float siny_cosp = 2.0f * (q.w * q.z + q.x * q.y);
    const float cosy_cosp = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
    const float yaw = std::atan2(siny_cosp, cosy_cosp);

    return Float3{degrees(roll), degrees(pitch), degrees(yaw)};
}

[[nodiscard]] ecs::TransformComponent entity_to_ecs_transform(const SceneEntity& e) noexcept {
    ecs::TransformComponent tf{};
    tf.position = e.pos;
    tf.rotation = Quat::from_euler_xyz(radians(e.rot.x), radians(e.rot.y), radians(e.rot.z));
    tf.scale = e.scale;
    tf.dirty = true;
    return tf;
}

void ecs_transform_to_entity(const ecs::TransformComponent& tf, SceneEntity& e) noexcept {
    e.pos = tf.position;
    e.rot = quat_to_euler_xyz_deg(tf.rotation);
    e.scale = tf.scale;
}

[[nodiscard]] ecs::MaterialComponent scene_mat_to_ecs(const SceneMaterial& m) noexcept {
    ecs::MaterialComponent c{};
    c.base_color = m.albedo;
    c.metallic = m.metallic;
    c.roughness = m.roughness;
    c.emissive = m.emissive;
    c.flags = m.flags;
    c.clearcoat = m.clearcoat;
    c.clearcoat_roughness = m.clearcoat_roughness;
    c.sheen = m.sheen;
    c.sheen_color = m.sheen_color;
    c.subsurface = m.subsurface;
    c.subsurface_color = m.subsurface_color;
    c.alpha_mode = m.alpha_mode;
    c.alpha_cutoff = m.alpha_cutoff;
    c.emissive_color = m.emissive_color;
    return c;
}

void ecs_mat_to_scene(const ecs::MaterialComponent& c, SceneMaterial& m) noexcept {
    m.albedo = c.base_color;
    m.metallic = c.metallic;
    m.roughness = c.roughness;
    m.emissive = c.emissive;
    m.flags = c.flags;
    m.clearcoat = c.clearcoat;
    m.clearcoat_roughness = c.clearcoat_roughness;
    m.sheen = c.sheen;
    m.sheen_color = c.sheen_color;
    m.subsurface = c.subsurface;
    m.subsurface_color = c.subsurface_color;
    m.alpha_mode = c.alpha_mode;
    m.alpha_cutoff = c.alpha_cutoff;
    m.emissive_color = c.emissive_color;
}

[[nodiscard]] ecs::RigidBodyDescComponent scene_phys_to_rb(const ScenePhysics& p) noexcept {
    ecs::RigidBodyDescComponent rb{};
    rb.type = p.body;
    rb.mass = p.mass;
    rb.restitution = p.restitution;
    rb.friction = p.friction;
    rb.linear_damping = p.linear_damping;
    rb.angular_damping = p.angular_damping;
    return rb;
}

void rb_to_scene_phys(const ecs::RigidBodyDescComponent& rb, ScenePhysics& p) noexcept {
    p.body = rb.type;
    p.mass = rb.mass;
    p.restitution = rb.restitution;
    p.friction = rb.friction;
    p.linear_damping = rb.linear_damping;
    p.angular_damping = rb.angular_damping;
}

[[nodiscard]] ecs::ColliderDescComponent scene_phys_to_col(const ScenePhysics& p) noexcept {
    ecs::ColliderDescComponent col{};
    col.shape = p.shape;
    col.half_extents = p.half_extents;
    col.radius = p.radius;
    col.half_height = p.half_height;
    col.plane_normal = p.plane_normal;
    col.plane_offset = p.plane_offset;
    col.collision_layer = p.collision_layer;
    col.collision_mask = p.collision_mask;
    col.is_trigger = p.is_trigger;
    col.enable_ccd = p.enable_ccd;
    return col;
}

void col_to_scene_phys(const ecs::ColliderDescComponent& col, ScenePhysics& p) noexcept {
    p.shape = col.shape;
    p.half_extents = col.half_extents;
    p.radius = col.radius;
    p.half_height = col.half_height;
    p.plane_normal = col.plane_normal;
    p.plane_offset = col.plane_offset;
    p.collision_layer = col.collision_layer;
    p.collision_mask = col.collision_mask;
    p.is_trigger = col.is_trigger;
    p.enable_ccd = col.enable_ccd;
}

[[nodiscard]] ecs::CharacterControllerComponent scene_cc_to_ecs(const SceneCharacterController& s) noexcept {
    ecs::CharacterControllerComponent c{};
    c.radius = s.radius;
    c.half_height = s.half_height;
    c.max_slope_deg = s.max_slope_deg;
    c.step_height = s.step_height;
    c.skin_width = s.skin_width;
    c.collision_layer = s.collision_layer;
    c.collision_mask = s.collision_mask;
    return c;
}

void ecs_cc_to_scene(const ecs::CharacterControllerComponent& c, SceneCharacterController& s) noexcept {
    s.radius = c.radius;
    s.half_height = c.half_height;
    s.max_slope_deg = c.max_slope_deg;
    s.step_height = c.step_height;
    s.skin_width = c.skin_width;
    s.collision_layer = c.collision_layer;
    s.collision_mask = c.collision_mask;
}

[[nodiscard]] ecs::AudioSourceComponent scene_audio_to_ecs(const SceneAudio& a) noexcept {
    ecs::AudioSourceComponent c{};
    c.volume = a.volume;
    c.pitch = a.pitch;
    c.min_distance = a.min_distance;
    c.max_distance = a.max_distance;
    c.looping = a.looping;
    c.spatial = a.spatial;
    c.playing = a.playing;
    c.streamed = a.streamed;
    return c;
}

void ecs_audio_to_scene(const ecs::AudioSourceComponent& c, SceneAudio& a) noexcept {
    a.volume = c.volume;
    a.pitch = c.pitch;
    a.min_distance = c.min_distance;
    a.max_distance = c.max_distance;
    a.looping = c.looping;
    a.spatial = c.spatial;
    a.playing = c.playing;
    a.streamed = c.streamed;
}

[[nodiscard]] ecs::NavAgentComponent scene_nav_to_ecs(const SceneNavAgent& n) noexcept {
    ecs::NavAgentComponent c{};
    c.radius = n.radius;
    c.height = n.height;
    c.max_speed = n.max_speed;
    c.max_acceleration = n.max_acceleration;
    c.target = n.target;
    c.has_target = n.has_target;
    c.enabled = n.enabled;
    return c;
}

void ecs_nav_to_scene(const ecs::NavAgentComponent& c, SceneNavAgent& n) noexcept {
    n.radius = c.radius;
    n.height = c.height;
    n.max_speed = c.max_speed;
    n.max_acceleration = c.max_acceleration;
    n.target = c.target;
    n.has_target = c.has_target;
    n.enabled = c.enabled;
}

[[nodiscard]] ecs::AiAgentComponent scene_ai_to_ecs(const SceneAiAgent& a) noexcept {
    ecs::AiAgentComponent c{};
    c.sight_range = a.sight_range;
    c.fov_deg = a.fov_deg;
    c.eye_height = a.eye_height;
    c.hearing_range = a.hearing_range;
    c.hearing_threshold = a.hearing_threshold;
    c.memory_duration_sec = a.memory_duration_sec;
    c.los_collision_mask = a.los_collision_mask;
    c.team_id = a.team_id;
    c.patrol_a = a.patrol_a;
    c.patrol_b = a.patrol_b;
    c.has_patrol = a.has_patrol;
    c.enabled = a.enabled;
    return c;
}

void ecs_ai_to_scene(const ecs::AiAgentComponent& c, SceneAiAgent& a) noexcept {
    a.sight_range = c.sight_range;
    a.fov_deg = c.fov_deg;
    a.eye_height = c.eye_height;
    a.hearing_range = c.hearing_range;
    a.hearing_threshold = c.hearing_threshold;
    a.memory_duration_sec = c.memory_duration_sec;
    a.los_collision_mask = c.los_collision_mask;
    a.team_id = c.team_id;
    a.patrol_a = c.patrol_a;
    a.patrol_b = c.patrol_b;
    a.has_patrol = c.has_patrol;
    a.enabled = c.enabled;
}

[[nodiscard]] ecs::ParticleEmitterComponent scene_pe_to_ecs(const SceneParticleEmitter& s) {
    ecs::ParticleEmitterComponent c{};
    c.seed = s.seed;
    c.max_particles = s.max_particles;
    c.spawn_rate = s.spawn_rate;
    c.burst_count = s.burst_count;
    c.burst_interval = s.burst_interval;
    c.lifetime_min = s.lifetime_min;
    c.lifetime_max = s.lifetime_max;
    c.shape = s.shape;
    c.shape_radius = s.shape_radius;
    c.cone_angle_deg = s.cone_angle_deg;
    c.box_extents = s.box_extents;
    c.emit_direction = s.emit_direction;
    c.speed_min = s.speed_min;
    c.speed_max = s.speed_max;
    c.spread_deg = s.spread_deg;
    c.gravity_scale = s.gravity_scale;
    c.drag = s.drag;
    c.space = s.space;
    c.blend_mode = s.blend_mode;
    c.soft_fade_dist = s.soft_fade_dist;
    c.sub_emitter_trigger = s.sub_emitter_trigger;
    c.sub_emitter_count = s.sub_emitter_count;
    c.sub_emitter_target = s.sub_emitter_target;
    c.ribbon_enabled = s.ribbon_enabled;
    c.ribbon_max_points = s.ribbon_max_points;
    c.ribbon_lifetime = s.ribbon_lifetime;
    c.texture_uri = s.texture_uri;
    c.vfx_uri = s.vfx_uri;
    c.looping = s.looping;
    c.enabled = s.enabled;
    c.use_gpu_compute = s.use_gpu_compute;
    return c;
}

void ecs_pe_to_scene(const ecs::ParticleEmitterComponent& c, SceneParticleEmitter& s) {
    s.seed = c.seed;
    s.max_particles = c.max_particles;
    s.spawn_rate = c.spawn_rate;
    s.burst_count = c.burst_count;
    s.burst_interval = c.burst_interval;
    s.lifetime_min = c.lifetime_min;
    s.lifetime_max = c.lifetime_max;
    s.shape = c.shape;
    s.shape_radius = c.shape_radius;
    s.cone_angle_deg = c.cone_angle_deg;
    s.box_extents = c.box_extents;
    s.emit_direction = c.emit_direction;
    s.speed_min = c.speed_min;
    s.speed_max = c.speed_max;
    s.spread_deg = c.spread_deg;
    s.gravity_scale = c.gravity_scale;
    s.drag = c.drag;
    s.space = c.space;
    s.blend_mode = c.blend_mode;
    s.soft_fade_dist = c.soft_fade_dist;
    s.sub_emitter_trigger = c.sub_emitter_trigger;
    s.sub_emitter_count = c.sub_emitter_count;
    s.sub_emitter_target = c.sub_emitter_target;
    s.ribbon_enabled = c.ribbon_enabled;
    s.ribbon_max_points = c.ribbon_max_points;
    s.ribbon_lifetime = c.ribbon_lifetime;
    s.texture_uri = c.texture_uri;
    s.vfx_uri = c.vfx_uri;
    s.looping = c.looping;
    s.enabled = c.enabled;
    s.use_gpu_compute = c.use_gpu_compute;
}

[[nodiscard]] ecs::ClothComponent scene_cloth_to_ecs(const SceneCloth& s) {
    ecs::ClothComponent c{};
    c.cols = s.cols;
    c.rows = s.rows;
    c.width = s.width;
    c.height = s.height;
    c.bottom_width = s.bottom_width;
    c.pin_mode = s.pin_mode;
    c.stretch_compliance = s.stretch_compliance;
    c.shear_compliance = s.shear_compliance;
    c.bend_compliance = s.bend_compliance;
    c.damping = s.damping;
    c.drag_coeff = s.drag_coeff;
    c.lift_coeff = s.lift_coeff;
    c.wind_velocity = s.wind_velocity;
    c.wind_turbulence = s.wind_turbulence;
    c.gravity_scale = s.gravity_scale;
    c.substeps = s.substeps;
    c.solver_iterations = s.solver_iterations;
    c.enable_self_collision = s.enable_self_collision;
    c.enable_tearing = s.enable_tearing;
    c.skeleton_entity_name = s.skeleton_entity;
    c.attach_bone_name = s.attach_bone;
    c.collide_with_ground = s.collide_with_ground;
    c.ground_y = s.ground_y;
    c.visible = s.visible;
    c.cast_shadows = s.cast_shadows;
    c.enabled = s.enabled;
    return c;
}

void ecs_cloth_to_scene(const ecs::ClothComponent& c, SceneCloth& s) {
    s.cols = c.cols;
    s.rows = c.rows;
    s.width = c.width;
    s.height = c.height;
    s.bottom_width = c.bottom_width;
    s.pin_mode = c.pin_mode;
    s.stretch_compliance = c.stretch_compliance;
    s.shear_compliance = c.shear_compliance;
    s.bend_compliance = c.bend_compliance;
    s.damping = c.damping;
    s.drag_coeff = c.drag_coeff;
    s.lift_coeff = c.lift_coeff;
    s.wind_velocity = c.wind_velocity;
    s.wind_turbulence = c.wind_turbulence;
    s.gravity_scale = c.gravity_scale;
    s.substeps = c.substeps;
    s.solver_iterations = c.solver_iterations;
    s.enable_self_collision = c.enable_self_collision;
    s.enable_tearing = c.enable_tearing;
    s.skeleton_entity = c.skeleton_entity_name;
    s.attach_bone = c.attach_bone_name;
    s.collide_with_ground = c.collide_with_ground;
    s.ground_y = c.ground_y;
    s.visible = c.visible;
    s.cast_shadows = c.cast_shadows;
    s.enabled = c.enabled;
}

[[nodiscard]] ecs::HairComponent scene_hair_to_ecs(const SceneHair& s) {
    ecs::HairComponent c{};
    c.guide_strand_count = s.guide_strand_count;
    c.points_per_strand = s.points_per_strand;
    c.child_strands_per_guide = s.child_strands_per_guide;
    c.strand_length = s.strand_length;
    c.root_width = s.root_width;
    c.tip_width = s.tip_width;
    c.damping = s.damping;
    c.wind_velocity = s.wind_velocity;
    c.wind_turbulence = s.wind_turbulence;
    c.gravity_scale = s.gravity_scale;
    c.substeps = s.substeps;
    c.solver_iterations = s.solver_iterations;
    c.root_color = s.root_color;
    c.tip_color = s.tip_color;
    c.roughness = s.roughness;
    c.specular_intensity = s.specular_intensity;
    c.skeleton_entity_name = s.skeleton_entity;
    c.scalp_bone_name = s.scalp_bone;
    c.visible = s.visible;
    c.cast_shadows = s.cast_shadows;
    c.enabled = s.enabled;
    return c;
}

void ecs_hair_to_scene(const ecs::HairComponent& c, SceneHair& s) {
    s.guide_strand_count = c.guide_strand_count;
    s.points_per_strand = c.points_per_strand;
    s.child_strands_per_guide = c.child_strands_per_guide;
    s.strand_length = c.strand_length;
    s.root_width = c.root_width;
    s.tip_width = c.tip_width;
    s.damping = c.damping;
    s.wind_velocity = c.wind_velocity;
    s.wind_turbulence = c.wind_turbulence;
    s.gravity_scale = c.gravity_scale;
    s.substeps = c.substeps;
    s.solver_iterations = c.solver_iterations;
    s.root_color = c.root_color;
    s.tip_color = c.tip_color;
    s.roughness = c.roughness;
    s.specular_intensity = c.specular_intensity;
    s.skeleton_entity = c.skeleton_entity_name;
    s.scalp_bone = c.scalp_bone_name;
    s.visible = c.visible;
    s.cast_shadows = c.cast_shadows;
    s.enabled = c.enabled;
}

[[nodiscard]] ecs::AtmosphereComponent scene_atmo_to_ecs(const SceneAtmosphere& s) noexcept {
    ecs::AtmosphereComponent c{};
    c.planet_radius_km = s.planet_radius_km;
    c.atmosphere_height_km = s.atmosphere_height_km;
    c.rayleigh_scattering_km = s.rayleigh_scattering_km;
    c.rayleigh_scale_height_km = s.rayleigh_scale_height_km;
    c.mie_scattering_km = s.mie_scattering_km;
    c.mie_absorption_km = s.mie_absorption_km;
    c.mie_scale_height_km = s.mie_scale_height_km;
    c.mie_anisotropy = s.mie_anisotropy;
    c.ozone_absorption_km = s.ozone_absorption_km;
    c.ground_albedo = s.ground_albedo;
    c.sun_illuminance = s.sun_illuminance;
    c.aerial_perspective_strength = s.aerial_perspective_strength;
    c.multi_scattering_factor = s.multi_scattering_factor;
    c.sun_elevation_deg = s.sun_elevation_deg;
    c.sun_azimuth_deg = s.sun_azimuth_deg;
    c.drive_directional_sun = s.drive_directional_sun;
    c.enabled = s.enabled;
    return c;
}

void ecs_atmo_to_scene(const ecs::AtmosphereComponent& c, SceneAtmosphere& s) noexcept {
    s.planet_radius_km = c.planet_radius_km;
    s.atmosphere_height_km = c.atmosphere_height_km;
    s.rayleigh_scattering_km = c.rayleigh_scattering_km;
    s.rayleigh_scale_height_km = c.rayleigh_scale_height_km;
    s.mie_scattering_km = c.mie_scattering_km;
    s.mie_absorption_km = c.mie_absorption_km;
    s.mie_scale_height_km = c.mie_scale_height_km;
    s.mie_anisotropy = c.mie_anisotropy;
    s.ozone_absorption_km = c.ozone_absorption_km;
    s.ground_albedo = c.ground_albedo;
    s.sun_illuminance = c.sun_illuminance;
    s.aerial_perspective_strength = c.aerial_perspective_strength;
    s.multi_scattering_factor = c.multi_scattering_factor;
    s.sun_elevation_deg = c.sun_elevation_deg;
    s.sun_azimuth_deg = c.sun_azimuth_deg;
    s.drive_directional_sun = c.drive_directional_sun;
    s.enabled = c.enabled;
}

[[nodiscard]] ecs::VolumetricCloudComponent scene_clouds_to_ecs(const SceneVolumetricClouds& s) noexcept {
    ecs::VolumetricCloudComponent c{};
    c.altitude_bottom_m = s.altitude_bottom_m;
    c.altitude_top_m = s.altitude_top_m;
    c.coverage = s.coverage;
    c.density = s.density;
    c.silver_lining_g0 = s.silver_lining_g0;
    c.silver_lining_g1 = s.silver_lining_g1;
    c.phase_blend = s.phase_blend;
    c.powder_strength = s.powder_strength;
    c.wind_velocity = s.wind_velocity;
    c.shadow_strength = s.shadow_strength;
    c.shape_scale = s.shape_scale;
    c.detail_scale = s.detail_scale;
    c.temporal_blend = s.temporal_blend;
    c.noise_seed = s.noise_seed;
    c.enabled = s.enabled;
    return c;
}

void ecs_clouds_to_scene(const ecs::VolumetricCloudComponent& c, SceneVolumetricClouds& s) noexcept {
    s.altitude_bottom_m = c.altitude_bottom_m;
    s.altitude_top_m = c.altitude_top_m;
    s.coverage = c.coverage;
    s.density = c.density;
    s.silver_lining_g0 = c.silver_lining_g0;
    s.silver_lining_g1 = c.silver_lining_g1;
    s.phase_blend = c.phase_blend;
    s.powder_strength = c.powder_strength;
    s.wind_velocity = c.wind_velocity;
    s.shadow_strength = c.shadow_strength;
    s.shape_scale = c.shape_scale;
    s.detail_scale = c.detail_scale;
    s.temporal_blend = c.temporal_blend;
    s.noise_seed = c.noise_seed;
    s.enabled = c.enabled;
}

[[nodiscard]] ecs::NetworkIdentityComponent scene_net_to_ecs(const SceneNetwork& n) noexcept {
    ecs::NetworkIdentityComponent c{};
    c.net_id = n.net_id;
    c.owner_client_id = n.owner_client_id;
    c.interest_radius = n.interest_radius;
    c.authority = n.authority;
    c.replicated = n.replicated;
    return c;
}

void ecs_net_to_scene(const ecs::NetworkIdentityComponent& c, SceneNetwork& n) noexcept {
    n.net_id = c.net_id;
    n.owner_client_id = c.owner_client_id;
    n.interest_radius = c.interest_radius;
    n.authority = c.authority;
    n.replicated = c.replicated;
}

[[nodiscard]] JsonValue make_default_plugin_component_json(const ecs::ComponentTypeDesc& desc) {
    JsonValue obj = JsonValue::make_object();
    for (const ecs::PropertyMeta& p : desc.properties) {
        if (p.has_default) {
            obj.set(p.name, property_value_to_json(p.default_value, &p));
        }
    }
    return obj;
}

template <typename EcsComp, typename ToEcsFn, typename FromEcsFn>
[[nodiscard]] Status mutate_builtin_component_prop(
    const ecs::ComponentTypeDesc& desc,
    std::string_view prop_name,
    const JsonValue& val,
    ecs::RangePolicy range_policy,
    ToEcsFn&& to_ecs,
    FromEcsFn&& from_ecs) {
    const ecs::PropertyMeta* pm = desc.find_property(prop_name);
    if (!pm) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unknown property '" + std::string(prop_name) + "' on component '" + desc.name + "'"));
    }
    if (pm->read_only) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Property '" + desc.name + "." + pm->name + "' is read-only"));
    }
    auto pv = property_value_from_json(val, pm->type, pm);
    if (!pv) return std::unexpected(pv.error());
    EcsComp tmp = to_ecs();
    if (auto st = desc.set_property(&tmp, prop_name, *pv, range_policy); !st) {
        return st;
    }
    from_ecs(tmp);
    return {};
}

template <typename EcsComp, typename ToEcsFn, typename FromEcsFn>
[[nodiscard]] Status reset_builtin_component_prop(
    const ecs::ComponentTypeDesc& desc,
    std::string_view prop_name,
    ToEcsFn&& to_ecs,
    FromEcsFn&& from_ecs) {
    EcsComp tmp = to_ecs();
    if (auto st = desc.reset_property(&tmp, prop_name); !st) {
        return st;
    }
    from_ecs(tmp);
    return {};
}

} // namespace

JsonValue property_value_to_json(const ecs::PropertyValue& val,
                                 const ecs::PropertyMeta* meta) {
    switch (val.type) {
        case ecs::PropertyType::Bool:     return JsonValue(val.as_bool());
        case ecs::PropertyType::Int32:    return JsonValue(static_cast<int64_t>(val.as_int32()));
        case ecs::PropertyType::UInt32:   return JsonValue(val.as_uint32());
        case ecs::PropertyType::Int64:    return JsonValue(val.as_int64());
        case ecs::PropertyType::UInt64:   return JsonValue(val.as_uint64());
        case ecs::PropertyType::Float:    return JsonValue(val.as_float());
        case ecs::PropertyType::Double:   return JsonValue(val.as_double());
        case ecs::PropertyType::Float2: {
            const Float2 v = val.as_float2();
            JsonValue a = JsonValue::make_array();
            a.push_back(v.x);
            a.push_back(v.y);
            return a;
        }
        case ecs::PropertyType::Float3: {
            const Float3 v = val.as_float3();
            JsonValue a = JsonValue::make_array();
            a.push_back(v.x);
            a.push_back(v.y);
            a.push_back(v.z);
            return a;
        }
        case ecs::PropertyType::Float4: {
            const Float4 v = val.as_float4();
            JsonValue a = JsonValue::make_array();
            a.push_back(v.x);
            a.push_back(v.y);
            a.push_back(v.z);
            a.push_back(v.w);
            return a;
        }
        case ecs::PropertyType::Quat: {
            const Quat q = val.as_quat();
            JsonValue a = JsonValue::make_array();
            a.push_back(q.x);
            a.push_back(q.y);
            a.push_back(q.z);
            a.push_back(q.w);
            return a;
        }
        case ecs::PropertyType::String:
        case ecs::PropertyType::AssetUri:
            return JsonValue(val.as_string());
        case ecs::PropertyType::Enum: {
            if (!val.string_val.empty()) {
                return JsonValue(val.string_val);
            }
            if (meta) {
                const std::string_view en = meta->enum_name_for(val.as_int64());
                if (!en.empty()) {
                    return JsonValue(std::string(en));
                }
            }
            return JsonValue(val.as_int64());
        }
        case ecs::PropertyType::Flags:
            return JsonValue(val.as_uint64());
    }
    return JsonValue::make_null();
}

Result<ecs::PropertyValue> property_value_from_json(const JsonValue& j,
                                                    ecs::PropertyType expected_type,
                                                    const ecs::PropertyMeta* meta) {
    const std::string pname = meta ? meta->name : std::string("<property>");
    switch (expected_type) {
        case ecs::PropertyType::Bool:
            if (!j.is_bool()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects boolean"));
            }
            return ecs::PropertyValue::make_bool(j.bool_val);
        case ecs::PropertyType::Int32:
            if (!j.is_number() || !std::isfinite(j.number_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite Int32"));
            }
            if (j.number_val >= static_cast<double>(std::numeric_limits<int32_t>::min()) &&
                j.number_val <= static_cast<double>(std::numeric_limits<int32_t>::max()) &&
                std::trunc(j.number_val) == j.number_val) {
                return ecs::PropertyValue::make_int32(static_cast<int32_t>(j.number_val));
            }
            return ecs::PropertyValue::make_double(j.number_val);
        case ecs::PropertyType::UInt32:
            if (!j.is_number() || !std::isfinite(j.number_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite UInt32"));
            }
            if (j.number_val >= 0.0 &&
                j.number_val <= static_cast<double>(std::numeric_limits<uint32_t>::max()) &&
                std::trunc(j.number_val) == j.number_val) {
                return ecs::PropertyValue::make_uint32(static_cast<uint32_t>(j.number_val));
            }
            return ecs::PropertyValue::make_double(j.number_val);
        case ecs::PropertyType::Int64:
            if (!j.is_number() || !std::isfinite(j.number_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite Int64"));
            }
            if (j.number_val >= -0x1p63 && j.number_val < 0x1p63 &&
                std::trunc(j.number_val) == j.number_val) {
                return ecs::PropertyValue::make_int64(static_cast<int64_t>(j.number_val));
            }
            return ecs::PropertyValue::make_double(j.number_val);
        case ecs::PropertyType::UInt64:
            if (!j.is_number() || !std::isfinite(j.number_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite UInt64"));
            }
            if (j.number_val >= 0.0 && j.number_val < 0x1p64 &&
                std::trunc(j.number_val) == j.number_val) {
                return ecs::PropertyValue::make_uint64(static_cast<uint64_t>(j.number_val));
            }
            return ecs::PropertyValue::make_double(j.number_val);
        case ecs::PropertyType::Float:
            if (!j.is_number() || !std::isfinite(j.number_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite Float"));
            }
            if (std::fabs(j.number_val) <= static_cast<double>(std::numeric_limits<float>::max())) {
                return ecs::PropertyValue::make_float(static_cast<float>(j.number_val));
            }
            return ecs::PropertyValue::make_double(j.number_val);
        case ecs::PropertyType::Double:
            if (!j.is_number() || !std::isfinite(j.number_val)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite Double"));
            }
            return ecs::PropertyValue::make_double(j.number_val);
        case ecs::PropertyType::Float2: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (!j.is_array() || j.array_val.size() != 2u ||
                !j.array_val[0].is_number() || !j.array_val[1].is_number() ||
                !std::isfinite(j.array_val[0].number_val) || !std::isfinite(j.array_val[1].number_val) ||
                std::fabs(j.array_val[0].number_val) > fmax || std::fabs(j.array_val[1].number_val) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite [x,y]"));
            }
            return ecs::PropertyValue::make_float2(Float2{
                static_cast<float>(j.array_val[0].number_val),
                static_cast<float>(j.array_val[1].number_val)});
        }
        case ecs::PropertyType::Float3: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (!j.is_array() || j.array_val.size() != 3u ||
                !j.array_val[0].is_number() || !j.array_val[1].is_number() || !j.array_val[2].is_number() ||
                !std::isfinite(j.array_val[0].number_val) || !std::isfinite(j.array_val[1].number_val) ||
                !std::isfinite(j.array_val[2].number_val) ||
                std::fabs(j.array_val[0].number_val) > fmax || std::fabs(j.array_val[1].number_val) > fmax ||
                std::fabs(j.array_val[2].number_val) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite [x,y,z]"));
            }
            return ecs::PropertyValue::make_float3(Float3{
                static_cast<float>(j.array_val[0].number_val),
                static_cast<float>(j.array_val[1].number_val),
                static_cast<float>(j.array_val[2].number_val)});
        }
        case ecs::PropertyType::Float4: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (!j.is_array() || j.array_val.size() != 4u ||
                !j.array_val[0].is_number() || !j.array_val[1].is_number() ||
                !j.array_val[2].is_number() || !j.array_val[3].is_number() ||
                !std::isfinite(j.array_val[0].number_val) || !std::isfinite(j.array_val[1].number_val) ||
                !std::isfinite(j.array_val[2].number_val) || !std::isfinite(j.array_val[3].number_val) ||
                std::fabs(j.array_val[0].number_val) > fmax || std::fabs(j.array_val[1].number_val) > fmax ||
                std::fabs(j.array_val[2].number_val) > fmax || std::fabs(j.array_val[3].number_val) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite [x,y,z,w]"));
            }
            return ecs::PropertyValue::make_float4(Float4{
                static_cast<float>(j.array_val[0].number_val),
                static_cast<float>(j.array_val[1].number_val),
                static_cast<float>(j.array_val[2].number_val),
                static_cast<float>(j.array_val[3].number_val)});
        }
        case ecs::PropertyType::Quat: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (!j.is_array() || j.array_val.size() != 4u ||
                !j.array_val[0].is_number() || !j.array_val[1].is_number() ||
                !j.array_val[2].is_number() || !j.array_val[3].is_number() ||
                !std::isfinite(j.array_val[0].number_val) || !std::isfinite(j.array_val[1].number_val) ||
                !std::isfinite(j.array_val[2].number_val) || !std::isfinite(j.array_val[3].number_val) ||
                std::fabs(j.array_val[0].number_val) > fmax || std::fabs(j.array_val[1].number_val) > fmax ||
                std::fabs(j.array_val[2].number_val) > fmax || std::fabs(j.array_val[3].number_val) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects finite quat [x,y,z,w]"));
            }
            return ecs::PropertyValue::make_quat(Quat{
                static_cast<float>(j.array_val[0].number_val),
                static_cast<float>(j.array_val[1].number_val),
                static_cast<float>(j.array_val[2].number_val),
                static_cast<float>(j.array_val[3].number_val)});
        }
        case ecs::PropertyType::String:
            if (!j.is_string()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects string"));
            }
            return ecs::PropertyValue::make_string(j.string_val);
        case ecs::PropertyType::AssetUri:
            if (!j.is_string()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects AssetUri string"));
            }
            return ecs::PropertyValue::make_asset_uri(j.string_val);
        case ecs::PropertyType::Enum:
            if (j.is_string()) {
                return ecs::PropertyValue::make_string(j.string_val);
            }
            if (j.is_number() && std::isfinite(j.number_val)) {
                if (j.number_val < -0x1p63 || j.number_val >= 0x1p63) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' Enum value out of Int64 range"));
                }
                return ecs::PropertyValue::make_enum(static_cast<int64_t>(std::round(j.number_val)));
            }
            return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects Enum string or integer"));
        case ecs::PropertyType::Flags:
            if (j.is_string()) {
                return ecs::PropertyValue::make_string(j.string_val);
            }
            if (j.is_number() && std::isfinite(j.number_val)) {
                if (j.number_val < 0.0 || j.number_val >= 0x1p64) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' flags out of UInt64 range"));
                }
                return ecs::PropertyValue::make_flags(static_cast<uint64_t>(std::round(j.number_val)));
            }
            return std::unexpected(make_error(ErrorCode::ValidationError, "Property '" + pname + "' expects Flags bitmask or string"));
    }
    return std::unexpected(make_error(ErrorCode::ValidationError, "Unsupported PropertyType"));
}

JsonValue component_desc_to_schema_json(const ecs::ComponentTypeDesc& desc) {
    JsonValue out = JsonValue::make_object();
    out.set("name", desc.name);
    if (!desc.short_name.empty()) {
        out.set("short_name", desc.short_name);
    }
    out.set("display_name", desc.display_name);
    out.set("category", desc.category);
    out.set("version", desc.version);
    out.set("component_type_id", desc.component_type_id);
    out.set("is_plugin_component", desc.is_plugin_component);
    if (desc.is_plugin_component && !desc.plugin_name.empty()) {
        out.set("plugin_name", desc.plugin_name);
    }
    out.set("data_size", desc.component_meta.size);
    out.set("data_align", desc.component_meta.align);

    JsonValue props_arr = JsonValue::make_array();
    for (const ecs::PropertyMeta& p : desc.properties) {
        JsonValue pj = JsonValue::make_object();
        pj.set("name", p.name);
        pj.set("display_name", p.display_name);
        pj.set("category", p.category);
        pj.set("type", std::string(ecs::property_type_to_string(p.type)));
        pj.set("offset", static_cast<uint64_t>(p.offset));
        pj.set("size", static_cast<uint64_t>(p.size));
        pj.set("read_only", p.read_only);
        pj.set("scene_entity_writable", is_entity_reflected_property_writable(desc.name, p.name));
        pj.set("serializable", p.serializable);
        pj.set("inspectable", p.inspectable);
        pj.set("replicated", p.replicated);
        pj.set("has_range", p.has_range);
        if (p.has_range) {
            pj.set("min_val", p.min_val);
            pj.set("max_val", p.max_val);
        }
        pj.set("step", p.step);
        if (!p.tooltip.empty()) {
            pj.set("tooltip", p.tooltip);
        }
        if (!p.asset_filter.empty()) {
            pj.set("asset_filter", p.asset_filter);
        }
        if (!p.enum_entries.empty()) {
            JsonValue earr = JsonValue::make_array();
            for (const ecs::EnumEntry& e : p.enum_entries) {
                JsonValue ej = JsonValue::make_object();
                ej.set("name", e.name);
                ej.set("value", e.value);
                if (!e.display_name.empty()) {
                    ej.set("display_name", e.display_name);
                }
                earr.push_back(std::move(ej));
            }
            pj.set("enum_entries", std::move(earr));
        }
        if (p.has_default) {
            pj.set("default_value", property_value_to_json(p.default_value, &p));
        }
        props_arr.push_back(std::move(pj));
    }
    out.set("property_count", static_cast<uint64_t>(props_arr.array_val.size()));
    out.set("properties", std::move(props_arr));
    return out;
}

bool entity_has_reflected_component(const SceneEntity& entity,
                                    std::string_view component_name) noexcept {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return entity.find_custom_component(component_name) != nullptr;
    }
    if (desc->is_plugin_component) {
        return entity.find_custom_component(desc->name) != nullptr;
    }
    const std::string_view cn = desc->name;
    if (cn == "TransformComponent" || cn == "NameComponent") return true;
    if (cn == "MeshRendererComponent") return !entity.mesh.empty();
    if (cn == "MaterialComponent") return entity.material.has_value();
    if (cn == "RigidBodyDescComponent" || cn == "ColliderDescComponent") return entity.physics.has_value();
    if (cn == "CharacterControllerComponent") return entity.character_controller.has_value();
    if (cn == "AudioSourceComponent") return entity.audio.has_value();
    if (cn == "ScriptComponent") return entity.script.has_value();
    if (cn == "NavAgentComponent") return entity.nav_agent.has_value();
    if (cn == "AiAgentComponent") return entity.ai_agent.has_value();
    if (cn == "ParticleEmitterComponent") return entity.particle_emitter.has_value();
    if (cn == "ClothComponent") return entity.cloth.has_value();
    if (cn == "HairComponent") return entity.hair.has_value();
    if (cn == "AtmosphereComponent") return entity.atmosphere.has_value();
    if (cn == "VolumetricCloudComponent") return entity.volumetric_clouds.has_value();
    if (cn == "NetworkIdentityComponent") return entity.network.has_value();
    return false;
}

bool is_entity_reflected_property_writable(std::string_view component_name,
                                           std::string_view property_name) noexcept {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return false;
    }
    const ecs::PropertyMeta* pm = desc->find_property(property_name);
    if (!pm || pm->read_only) {
        return false;
    }
    if (desc->is_plugin_component) {
        return true;
    }
    const std::string_view cn = desc->name;
    const std::string_view pn = pm->name;
    if (cn == "NameComponent" ||
        cn == "CameraComponent" ||
        cn == "DirectionalLightComponent" ||
        cn == "PointLightComponent" ||
        cn == "SpotLightComponent") {
        return false;
    }
    if (cn == "MeshRendererComponent") {
        return pn == "visible";
    }
    if (cn == "MaterialComponent") {
        return pn != "albedo_tex_id" &&
               pn != "normal_tex_id" &&
               pn != "orm_tex_id" &&
               pn != "emissive_tex_id" &&
               pn != "custom_material_id" &&
               pn != "virtual_tex_id";
    }
    if (cn == "RigidBodyDescComponent") {
        return pn != "linear_velocity" && pn != "angular_velocity";
    }
    if (cn == "CharacterControllerComponent") {
        return pn != "velocity";
    }
    if (cn == "AudioSourceComponent") {
        return pn != "clip_id";
    }
    if (cn == "ScriptComponent") {
        return pn != "script_id";
    }
    if (cn == "AiAgentComponent") {
        return pn != "bt_asset_id";
    }
    return cn == "TransformComponent" ||
           cn == "ColliderDescComponent" ||
           cn == "NavAgentComponent" ||
           cn == "ParticleEmitterComponent" ||
           cn == "ClothComponent" ||
           cn == "HairComponent" ||
           cn == "AtmosphereComponent" ||
           cn == "VolumetricCloudComponent" ||
           cn == "NetworkIdentityComponent";
}

Status attach_entity_reflected_component(SceneEntity& entity,
                                         std::string_view component_name) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Unknown reflected component type: " + std::string(component_name)));
    }
    if (desc->is_plugin_component) {
        if (!entity.find_custom_component(desc->name)) {
            entity.set_custom_component(desc->name, make_default_plugin_component_json(*desc));
        }
        return {};
    }
    const std::string_view cn = desc->name;
    if (cn == "TransformComponent" || cn == "NameComponent") return {};
    if (cn == "MeshRendererComponent") { if (entity.mesh.empty()) entity.mesh = "proc://cube"; return {}; }
    if (cn == "MaterialComponent") { if (!entity.material) entity.material = SceneMaterial{}; return {}; }
    if (cn == "RigidBodyDescComponent" || cn == "ColliderDescComponent") { if (!entity.physics) entity.physics = ScenePhysics{}; return {}; }
    if (cn == "CharacterControllerComponent") { if (!entity.character_controller) entity.character_controller = SceneCharacterController{}; return {}; }
    if (cn == "AudioSourceComponent") { if (!entity.audio) entity.audio = SceneAudio{}; return {}; }
    if (cn == "ScriptComponent") { if (!entity.script) entity.script = SceneScript{}; return {}; }
    if (cn == "NavAgentComponent") { if (!entity.nav_agent) entity.nav_agent = SceneNavAgent{}; return {}; }
    if (cn == "AiAgentComponent") { if (!entity.ai_agent) entity.ai_agent = SceneAiAgent{}; return {}; }
    if (cn == "ParticleEmitterComponent") { if (!entity.particle_emitter) entity.particle_emitter = SceneParticleEmitter{}; return {}; }
    if (cn == "ClothComponent") { if (!entity.cloth) entity.cloth = SceneCloth{}; return {}; }
    if (cn == "HairComponent") { if (!entity.hair) entity.hair = SceneHair{}; return {}; }
    if (cn == "AtmosphereComponent") { if (!entity.atmosphere) entity.atmosphere = SceneAtmosphere{}; return {}; }
    if (cn == "VolumetricCloudComponent") { if (!entity.volumetric_clouds) entity.volumetric_clouds = SceneVolumetricClouds{}; return {}; }
    if (cn == "NetworkIdentityComponent") { if (!entity.network) entity.network = SceneNetwork{}; return {}; }
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "Component '" + desc->name + "' cannot be attached directly to a SceneEntity"));
}

Status remove_entity_reflected_component(SceneEntity& entity,
                                         std::string_view component_name) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        if (entity.remove_custom_component(component_name)) {
            return {};
        }
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Unknown reflected component type: " + std::string(component_name)));
    }
    if (desc->is_plugin_component) {
        entity.remove_custom_component(desc->name);
        return {};
    }
    const std::string_view cn = desc->name;
    if (cn == "MeshRendererComponent") { entity.mesh.clear(); return {}; }
    if (cn == "MaterialComponent") { entity.material.reset(); return {}; }
    if (cn == "RigidBodyDescComponent" || cn == "ColliderDescComponent") { entity.physics.reset(); return {}; }
    if (cn == "CharacterControllerComponent") { entity.character_controller.reset(); return {}; }
    if (cn == "AudioSourceComponent") { entity.audio.reset(); return {}; }
    if (cn == "ScriptComponent") { entity.script.reset(); return {}; }
    if (cn == "NavAgentComponent") { entity.nav_agent.reset(); return {}; }
    if (cn == "AiAgentComponent") { entity.ai_agent.reset(); return {}; }
    if (cn == "ParticleEmitterComponent") { entity.particle_emitter.reset(); return {}; }
    if (cn == "ClothComponent") { entity.cloth.reset(); return {}; }
    if (cn == "HairComponent") { entity.hair.reset(); return {}; }
    if (cn == "AtmosphereComponent") { entity.atmosphere.reset(); return {}; }
    if (cn == "VolumetricCloudComponent") { entity.volumetric_clouds.reset(); return {}; }
    if (cn == "NetworkIdentityComponent") { entity.network.reset(); return {}; }
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "Component '" + desc->name + "' cannot be removed from a SceneEntity"));
}

Result<JsonValue> get_entity_reflected_property(const SceneEntity& entity,
                                                std::string_view component_name,
                                                std::string_view property_name) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Unknown reflected component: " + std::string(component_name)));
    }
    const ecs::PropertyMeta* pm = desc->find_property(property_name);
    if (!pm) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Unknown property '" + std::string(property_name) + "' on component '" + desc->name + "'"));
    }

    if (desc->is_plugin_component) {
        const JsonValue* bag = entity.find_custom_component(desc->name);
        if (!bag || !bag->is_object()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Entity '" + entity.name + "' does not have component '" + desc->name + "'"));
        }
        if (const JsonValue* existing = bag->find(pm->name)) {
            return *existing;
        }
        if (pm->has_default) {
            return property_value_to_json(pm->default_value, pm);
        }
        return JsonValue::make_null();
    }

    auto read_from = [&](const auto& comp_val) -> Result<JsonValue> {
        auto pv = desc->get_property(&comp_val, property_name);
        if (!pv) return std::unexpected(pv.error());
        return property_value_to_json(*pv, pm);
    };

    const std::string_view cn = desc->name;
    if (cn == "NameComponent") {
        ecs::NameComponent nc{};
        nc.set_name(entity.name);
        return read_from(nc);
    }
    if (cn == "TransformComponent") {
        return read_from(entity_to_ecs_transform(entity));
    }
    if (cn == "MeshRendererComponent") {
        if (entity.mesh.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no MeshRendererComponent"));
        }
        ecs::MeshRendererComponent mc{};
        mc.visible = entity.visible;
        return read_from(mc);
    }
    if (cn == "MaterialComponent") {
        if (!entity.material) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no MaterialComponent"));
        return read_from(scene_mat_to_ecs(*entity.material));
    }
    if (cn == "RigidBodyDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no RigidBodyDescComponent"));
        return read_from(scene_phys_to_rb(*entity.physics));
    }
    if (cn == "ColliderDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ColliderDescComponent"));
        return read_from(scene_phys_to_col(*entity.physics));
    }
    if (cn == "CharacterControllerComponent") {
        if (!entity.character_controller) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no CharacterControllerComponent"));
        return read_from(scene_cc_to_ecs(*entity.character_controller));
    }
    if (cn == "AudioSourceComponent") {
        if (!entity.audio) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AudioSourceComponent"));
        return read_from(scene_audio_to_ecs(*entity.audio));
    }
    if (cn == "ScriptComponent") {
        if (!entity.script) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ScriptComponent"));
        ecs::ScriptComponent sc{};
        sc.enabled = entity.script->enabled;
        return read_from(sc);
    }
    if (cn == "NavAgentComponent") {
        if (!entity.nav_agent) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no NavAgentComponent"));
        return read_from(scene_nav_to_ecs(*entity.nav_agent));
    }
    if (cn == "AiAgentComponent") {
        if (!entity.ai_agent) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AiAgentComponent"));
        return read_from(scene_ai_to_ecs(*entity.ai_agent));
    }
    if (cn == "ParticleEmitterComponent") {
        if (!entity.particle_emitter) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ParticleEmitterComponent"));
        return read_from(scene_pe_to_ecs(*entity.particle_emitter));
    }
    if (cn == "ClothComponent") {
        if (!entity.cloth) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ClothComponent"));
        return read_from(scene_cloth_to_ecs(*entity.cloth));
    }
    if (cn == "HairComponent") {
        if (!entity.hair) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no HairComponent"));
        return read_from(scene_hair_to_ecs(*entity.hair));
    }
    if (cn == "AtmosphereComponent") {
        if (!entity.atmosphere) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AtmosphereComponent"));
        return read_from(scene_atmo_to_ecs(*entity.atmosphere));
    }
    if (cn == "VolumetricCloudComponent") {
        if (!entity.volumetric_clouds) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no VolumetricCloudComponent"));
        return read_from(scene_clouds_to_ecs(*entity.volumetric_clouds));
    }
    if (cn == "NetworkIdentityComponent") {
        if (!entity.network) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no NetworkIdentityComponent"));
        return read_from(scene_net_to_ecs(*entity.network));
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "Component not present on SceneEntity: " + desc->name));
}

Status set_entity_reflected_property(SceneEntity& entity,
                                     std::string_view component_name,
                                     std::string_view property_name,
                                     const JsonValue& value,
                                     ecs::RangePolicy range_policy) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Unknown reflected component: " + std::string(component_name)));
    }
    const ecs::PropertyMeta* pm = desc->find_property(property_name);
    if (!pm) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unknown property '" + std::string(property_name) + "' on component '" + desc->name + "'"));
    }
    if (pm->read_only) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Property '" + desc->name + "." + pm->name + "' is read-only"));
    }
    if (!is_entity_reflected_property_writable(desc->name, pm->name)) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Property '" + desc->name + "." + pm->name + "' is runtime-only and not directly writable on SceneEntity"));
    }

    if (desc->is_plugin_component) {
        JsonValue* bag = entity.find_custom_component(desc->name);
        if (!bag || !bag->is_object()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Entity '" + entity.name + "' does not have component '" + desc->name + "'"));
        }
        auto pv = property_value_from_json(value, pm->type, pm);
        if (!pv) return std::unexpected(pv.error());
        auto validated = ecs::validate_and_coerce_property_value(*pm, *pv, range_policy, true);
        if (!validated) return std::unexpected(validated.error());
        bag->set(pm->name, property_value_to_json(*validated, pm));
        return {};
    }

    const std::string_view cn = desc->name;
    if (cn == "TransformComponent") {
        return mutate_builtin_component_prop<ecs::TransformComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return entity_to_ecs_transform(entity); },
            [&](const ecs::TransformComponent& tf) { ecs_transform_to_entity(tf, entity); });
    }
    if (cn == "MeshRendererComponent") {
        if (entity.mesh.empty()) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no MeshRendererComponent"));
        return mutate_builtin_component_prop<ecs::MeshRendererComponent>(
            *desc, property_name, value, range_policy,
            [&]() { ecs::MeshRendererComponent m{}; m.visible = entity.visible; return m; },
            [&](const ecs::MeshRendererComponent& m) { entity.visible = m.visible; });
    }
    if (cn == "MaterialComponent") {
        if (!entity.material) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no MaterialComponent"));
        return mutate_builtin_component_prop<ecs::MaterialComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_mat_to_ecs(*entity.material); },
            [&](const ecs::MaterialComponent& c) { ecs_mat_to_scene(c, *entity.material); });
    }
    if (cn == "RigidBodyDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no RigidBodyDescComponent"));
        return mutate_builtin_component_prop<ecs::RigidBodyDescComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_phys_to_rb(*entity.physics); },
            [&](const ecs::RigidBodyDescComponent& rb) { rb_to_scene_phys(rb, *entity.physics); });
    }
    if (cn == "ColliderDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ColliderDescComponent"));
        return mutate_builtin_component_prop<ecs::ColliderDescComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_phys_to_col(*entity.physics); },
            [&](const ecs::ColliderDescComponent& col) { col_to_scene_phys(col, *entity.physics); });
    }
    if (cn == "CharacterControllerComponent") {
        if (!entity.character_controller) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no CharacterControllerComponent"));
        return mutate_builtin_component_prop<ecs::CharacterControllerComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_cc_to_ecs(*entity.character_controller); },
            [&](const ecs::CharacterControllerComponent& c) { ecs_cc_to_scene(c, *entity.character_controller); });
    }
    if (cn == "AudioSourceComponent") {
        if (!entity.audio) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AudioSourceComponent"));
        return mutate_builtin_component_prop<ecs::AudioSourceComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_audio_to_ecs(*entity.audio); },
            [&](const ecs::AudioSourceComponent& c) { ecs_audio_to_scene(c, *entity.audio); });
    }
    if (cn == "ScriptComponent") {
        if (!entity.script) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ScriptComponent"));
        return mutate_builtin_component_prop<ecs::ScriptComponent>(
            *desc, property_name, value, range_policy,
            [&]() { ecs::ScriptComponent sc{}; sc.enabled = entity.script->enabled; return sc; },
            [&](const ecs::ScriptComponent& sc) { entity.script->enabled = sc.enabled; });
    }
    if (cn == "NavAgentComponent") {
        if (!entity.nav_agent) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no NavAgentComponent"));
        return mutate_builtin_component_prop<ecs::NavAgentComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_nav_to_ecs(*entity.nav_agent); },
            [&](const ecs::NavAgentComponent& c) { ecs_nav_to_scene(c, *entity.nav_agent); });
    }
    if (cn == "AiAgentComponent") {
        if (!entity.ai_agent) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AiAgentComponent"));
        return mutate_builtin_component_prop<ecs::AiAgentComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_ai_to_ecs(*entity.ai_agent); },
            [&](const ecs::AiAgentComponent& c) { ecs_ai_to_scene(c, *entity.ai_agent); });
    }
    if (cn == "ParticleEmitterComponent") {
        if (!entity.particle_emitter) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ParticleEmitterComponent"));
        return mutate_builtin_component_prop<ecs::ParticleEmitterComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_pe_to_ecs(*entity.particle_emitter); },
            [&](const ecs::ParticleEmitterComponent& c) { ecs_pe_to_scene(c, *entity.particle_emitter); });
    }
    if (cn == "ClothComponent") {
        if (!entity.cloth) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ClothComponent"));
        return mutate_builtin_component_prop<ecs::ClothComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_cloth_to_ecs(*entity.cloth); },
            [&](const ecs::ClothComponent& c) { ecs_cloth_to_scene(c, *entity.cloth); });
    }
    if (cn == "HairComponent") {
        if (!entity.hair) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no HairComponent"));
        return mutate_builtin_component_prop<ecs::HairComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_hair_to_ecs(*entity.hair); },
            [&](const ecs::HairComponent& c) { ecs_hair_to_scene(c, *entity.hair); });
    }
    if (cn == "AtmosphereComponent") {
        if (!entity.atmosphere) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AtmosphereComponent"));
        return mutate_builtin_component_prop<ecs::AtmosphereComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_atmo_to_ecs(*entity.atmosphere); },
            [&](const ecs::AtmosphereComponent& c) { ecs_atmo_to_scene(c, *entity.atmosphere); });
    }
    if (cn == "VolumetricCloudComponent") {
        if (!entity.volumetric_clouds) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no VolumetricCloudComponent"));
        return mutate_builtin_component_prop<ecs::VolumetricCloudComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_clouds_to_ecs(*entity.volumetric_clouds); },
            [&](const ecs::VolumetricCloudComponent& c) { ecs_clouds_to_scene(c, *entity.volumetric_clouds); });
    }
    if (cn == "NetworkIdentityComponent") {
        if (!entity.network) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no NetworkIdentityComponent"));
        return mutate_builtin_component_prop<ecs::NetworkIdentityComponent>(
            *desc, property_name, value, range_policy,
            [&]() { return scene_net_to_ecs(*entity.network); },
            [&](const ecs::NetworkIdentityComponent& c) { ecs_net_to_scene(c, *entity.network); });
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "Component not present on SceneEntity: " + desc->name));
}

Status reset_entity_reflected_property(SceneEntity& entity,
                                       std::string_view component_name,
                                       std::string_view property_name) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Unknown reflected component: " + std::string(component_name)));
    }
    const ecs::PropertyMeta* pm = desc->find_property(property_name);
    if (!pm) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unknown property '" + std::string(property_name) + "' on component '" + desc->name + "'"));
    }
    if (pm->read_only) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Cannot reset read-only property '" + desc->name + "." + pm->name + "'"));
    }
    if (!is_entity_reflected_property_writable(desc->name, pm->name)) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Property '" + desc->name + "." + pm->name + "' cannot be reset on SceneEntity"));
    }
    if (desc->is_plugin_component) {
        JsonValue* bag = entity.find_custom_component(desc->name);
        if (!bag || !bag->is_object()) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Entity '" + entity.name + "' does not have component '" + desc->name + "'"));
        }
        if (pm->has_default) {
            bag->set(pm->name, property_value_to_json(pm->default_value, pm));
        }
        return {};
    }
    const std::string_view cn = desc->name;
    if (cn == "TransformComponent") {
        return reset_builtin_component_prop<ecs::TransformComponent>(
            *desc, property_name,
            [&]() { return entity_to_ecs_transform(entity); },
            [&](const ecs::TransformComponent& tf) { ecs_transform_to_entity(tf, entity); });
    }
    if (cn == "MeshRendererComponent") {
        if (entity.mesh.empty()) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no MeshRendererComponent"));
        return reset_builtin_component_prop<ecs::MeshRendererComponent>(
            *desc, property_name,
            [&]() { ecs::MeshRendererComponent m{}; m.visible = entity.visible; return m; },
            [&](const ecs::MeshRendererComponent& m) { entity.visible = m.visible; });
    }
    if (cn == "MaterialComponent") {
        if (!entity.material) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no MaterialComponent"));
        return reset_builtin_component_prop<ecs::MaterialComponent>(
            *desc, property_name,
            [&]() { return scene_mat_to_ecs(*entity.material); },
            [&](const ecs::MaterialComponent& c) { ecs_mat_to_scene(c, *entity.material); });
    }
    if (cn == "RigidBodyDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no RigidBodyDescComponent"));
        return reset_builtin_component_prop<ecs::RigidBodyDescComponent>(
            *desc, property_name,
            [&]() { return scene_phys_to_rb(*entity.physics); },
            [&](const ecs::RigidBodyDescComponent& rb) { rb_to_scene_phys(rb, *entity.physics); });
    }
    if (cn == "ColliderDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ColliderDescComponent"));
        return reset_builtin_component_prop<ecs::ColliderDescComponent>(
            *desc, property_name,
            [&]() { return scene_phys_to_col(*entity.physics); },
            [&](const ecs::ColliderDescComponent& col) { col_to_scene_phys(col, *entity.physics); });
    }
    if (cn == "CharacterControllerComponent") {
        if (!entity.character_controller) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no CharacterControllerComponent"));
        return reset_builtin_component_prop<ecs::CharacterControllerComponent>(
            *desc, property_name,
            [&]() { return scene_cc_to_ecs(*entity.character_controller); },
            [&](const ecs::CharacterControllerComponent& c) { ecs_cc_to_scene(c, *entity.character_controller); });
    }
    if (cn == "AudioSourceComponent") {
        if (!entity.audio) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AudioSourceComponent"));
        return reset_builtin_component_prop<ecs::AudioSourceComponent>(
            *desc, property_name,
            [&]() { return scene_audio_to_ecs(*entity.audio); },
            [&](const ecs::AudioSourceComponent& c) { ecs_audio_to_scene(c, *entity.audio); });
    }
    if (cn == "ScriptComponent") {
        if (!entity.script) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ScriptComponent"));
        return reset_builtin_component_prop<ecs::ScriptComponent>(
            *desc, property_name,
            [&]() { ecs::ScriptComponent sc{}; sc.enabled = entity.script->enabled; return sc; },
            [&](const ecs::ScriptComponent& sc) { entity.script->enabled = sc.enabled; });
    }
    if (cn == "NavAgentComponent") {
        if (!entity.nav_agent) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no NavAgentComponent"));
        return reset_builtin_component_prop<ecs::NavAgentComponent>(
            *desc, property_name,
            [&]() { return scene_nav_to_ecs(*entity.nav_agent); },
            [&](const ecs::NavAgentComponent& c) { ecs_nav_to_scene(c, *entity.nav_agent); });
    }
    if (cn == "AiAgentComponent") {
        if (!entity.ai_agent) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AiAgentComponent"));
        return reset_builtin_component_prop<ecs::AiAgentComponent>(
            *desc, property_name,
            [&]() { return scene_ai_to_ecs(*entity.ai_agent); },
            [&](const ecs::AiAgentComponent& c) { ecs_ai_to_scene(c, *entity.ai_agent); });
    }
    if (cn == "ParticleEmitterComponent") {
        if (!entity.particle_emitter) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ParticleEmitterComponent"));
        return reset_builtin_component_prop<ecs::ParticleEmitterComponent>(
            *desc, property_name,
            [&]() { return scene_pe_to_ecs(*entity.particle_emitter); },
            [&](const ecs::ParticleEmitterComponent& c) { ecs_pe_to_scene(c, *entity.particle_emitter); });
    }
    if (cn == "ClothComponent") {
        if (!entity.cloth) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no ClothComponent"));
        return reset_builtin_component_prop<ecs::ClothComponent>(
            *desc, property_name,
            [&]() { return scene_cloth_to_ecs(*entity.cloth); },
            [&](const ecs::ClothComponent& c) { ecs_cloth_to_scene(c, *entity.cloth); });
    }
    if (cn == "HairComponent") {
        if (!entity.hair) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no HairComponent"));
        return reset_builtin_component_prop<ecs::HairComponent>(
            *desc, property_name,
            [&]() { return scene_hair_to_ecs(*entity.hair); },
            [&](const ecs::HairComponent& c) { ecs_hair_to_scene(c, *entity.hair); });
    }
    if (cn == "AtmosphereComponent") {
        if (!entity.atmosphere) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no AtmosphereComponent"));
        return reset_builtin_component_prop<ecs::AtmosphereComponent>(
            *desc, property_name,
            [&]() { return scene_atmo_to_ecs(*entity.atmosphere); },
            [&](const ecs::AtmosphereComponent& c) { ecs_atmo_to_scene(c, *entity.atmosphere); });
    }
    if (cn == "VolumetricCloudComponent") {
        if (!entity.volumetric_clouds) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no VolumetricCloudComponent"));
        return reset_builtin_component_prop<ecs::VolumetricCloudComponent>(
            *desc, property_name,
            [&]() { return scene_clouds_to_ecs(*entity.volumetric_clouds); },
            [&](const ecs::VolumetricCloudComponent& c) { ecs_clouds_to_scene(c, *entity.volumetric_clouds); });
    }
    if (cn == "NetworkIdentityComponent") {
        if (!entity.network) return std::unexpected(make_error(ErrorCode::NotFound, "Entity has no NetworkIdentityComponent"));
        return reset_builtin_component_prop<ecs::NetworkIdentityComponent>(
            *desc, property_name,
            [&]() { return scene_net_to_ecs(*entity.network); },
            [&](const ecs::NetworkIdentityComponent& c) { ecs_net_to_scene(c, *entity.network); });
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "Component not present on SceneEntity: " + desc->name));
}

Status reset_entity_reflected_component(SceneEntity& entity,
                                        std::string_view component_name) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Unknown reflected component: " + std::string(component_name)));
    }
    if (desc->is_plugin_component) {
        if (!entity.find_custom_component(desc->name)) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Entity '" + entity.name + "' does not have component '" + desc->name + "'"));
        }
        entity.set_custom_component(desc->name, make_default_plugin_component_json(*desc));
        return {};
    }
    const std::string_view cn = desc->name;
    if (cn == "NameComponent" ||
        cn == "CameraComponent" ||
        cn == "DirectionalLightComponent" ||
        cn == "PointLightComponent" ||
        cn == "SpotLightComponent") {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Component '" + desc->name + "' cannot be reset directly on SceneEntity"));
    }
    if (cn == "TransformComponent") {
        entity.pos = Float3{0.0f, 0.0f, 0.0f};
        entity.rot = Float3{0.0f, 0.0f, 0.0f};
        entity.scale = Float3{1.0f, 1.0f, 1.0f};
        return {};
    }
    if (cn == "MeshRendererComponent") {
        if (entity.mesh.empty()) return std::unexpected(make_error(ErrorCode::NotFound, "No MeshRendererComponent"));
        entity.visible = true;
        return {};
    }
    if (cn == "MaterialComponent") { if (!entity.material) return std::unexpected(make_error(ErrorCode::NotFound, "No MaterialComponent")); entity.material = SceneMaterial{}; return {}; }
    if (cn == "RigidBodyDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "No RigidBodyDescComponent"));
        rb_to_scene_phys(ecs::RigidBodyDescComponent{}, *entity.physics);
        return {};
    }
    if (cn == "ColliderDescComponent") {
        if (!entity.physics) return std::unexpected(make_error(ErrorCode::NotFound, "No ColliderDescComponent"));
        col_to_scene_phys(ecs::ColliderDescComponent{}, *entity.physics);
        return {};
    }
    if (cn == "CharacterControllerComponent") { if (!entity.character_controller) return std::unexpected(make_error(ErrorCode::NotFound, "No CharacterControllerComponent")); entity.character_controller = SceneCharacterController{}; return {}; }
    if (cn == "AudioSourceComponent") {
        if (!entity.audio) return std::unexpected(make_error(ErrorCode::NotFound, "No AudioSourceComponent"));
        const std::string uri = entity.audio->uri;
        entity.audio = SceneAudio{};
        entity.audio->uri = uri;
        return {};
    }
    if (cn == "ScriptComponent") {
        if (!entity.script) return std::unexpected(make_error(ErrorCode::NotFound, "No ScriptComponent"));
        entity.script->enabled = true;
        return {};
    }
    if (cn == "NavAgentComponent") { if (!entity.nav_agent) return std::unexpected(make_error(ErrorCode::NotFound, "No NavAgentComponent")); entity.nav_agent = SceneNavAgent{}; return {}; }
    if (cn == "AiAgentComponent") {
        if (!entity.ai_agent) return std::unexpected(make_error(ErrorCode::NotFound, "No AiAgentComponent"));
        const std::string bt = entity.ai_agent->behavior_tree_uri;
        entity.ai_agent = SceneAiAgent{};
        entity.ai_agent->behavior_tree_uri = bt;
        return {};
    }
    if (cn == "ParticleEmitterComponent") { if (!entity.particle_emitter) return std::unexpected(make_error(ErrorCode::NotFound, "No ParticleEmitterComponent")); entity.particle_emitter = SceneParticleEmitter{}; return {}; }
    if (cn == "ClothComponent") { if (!entity.cloth) return std::unexpected(make_error(ErrorCode::NotFound, "No ClothComponent")); entity.cloth = SceneCloth{}; return {}; }
    if (cn == "HairComponent") { if (!entity.hair) return std::unexpected(make_error(ErrorCode::NotFound, "No HairComponent")); entity.hair = SceneHair{}; return {}; }
    if (cn == "AtmosphereComponent") { if (!entity.atmosphere) return std::unexpected(make_error(ErrorCode::NotFound, "No AtmosphereComponent")); entity.atmosphere = SceneAtmosphere{}; return {}; }
    if (cn == "VolumetricCloudComponent") { if (!entity.volumetric_clouds) return std::unexpected(make_error(ErrorCode::NotFound, "No VolumetricCloudComponent")); entity.volumetric_clouds = SceneVolumetricClouds{}; return {}; }
    if (cn == "NetworkIdentityComponent") { if (!entity.network) return std::unexpected(make_error(ErrorCode::NotFound, "No NetworkIdentityComponent")); entity.network = SceneNetwork{}; return {}; }
    return std::unexpected(make_error(ErrorCode::NotFound, "Component not present on SceneEntity: " + desc->name));
}

Result<JsonValue> serialize_entity_reflected_component(const SceneEntity& entity,
                                                       std::string_view component_name,
                                                       bool include_read_only) {
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Unknown reflected component: " + std::string(component_name)));
    }
    if (!entity_has_reflected_component(entity, desc->name)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity '" + entity.name + "' does not have component '" + desc->name + "'"));
    }
    JsonValue obj = JsonValue::make_object();
    for (const ecs::PropertyMeta& pm : desc->properties) {
        if (!include_read_only &&
            (!pm.serializable || pm.read_only ||
             !is_entity_reflected_property_writable(desc->name, pm.name))) {
            continue;
        }
        auto val = get_entity_reflected_property(entity, desc->name, pm.name);
        if (val) {
            obj.set(pm.name, std::move(*val));
        }
    }
    return obj;
}

Status apply_reflected_component_json(SceneEntity& entity,
                                      std::string_view component_name,
                                      const JsonValue& props_obj,
                                      ecs::RangePolicy range_policy) {
    if (!props_obj.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Reflected component properties must be a JSON object"));
    }
    SceneEntity staged = entity;
    for (const auto& [k, v] : props_obj.object_val) {
        if (auto st = set_entity_reflected_property(staged, component_name, k, v, range_policy); !st) {
            return st;
        }
    }
    entity = std::move(staged);
    return {};
}

Result<JsonValue> get_world_component_property_json(const ecs::World& world,
                                                    ecs::Entity entity,
                                                    std::string_view component_name,
                                                    std::string_view property_name) {
    if (!world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "ECS entity is not alive"));
    }
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Unknown reflected component: " + std::string(component_name)));
    }
    if (!desc->get_const_on_entity) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Component has no live World accessor: " + desc->name));
    }
    const void* comp = desc->get_const_on_entity(world, entity);
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Entity does not have component: " + desc->name));
    }
    const ecs::PropertyMeta* pm = desc->find_property(property_name);
    if (!pm) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Unknown property '" + std::string(property_name) + "' on component '" + desc->name + "'"));
    }
    auto pv = desc->get_property(comp, property_name);
    if (!pv) return std::unexpected(pv.error());
    return property_value_to_json(*pv, pm);
}

Status set_world_component_property_json(ecs::World& world,
                                         ecs::Entity entity,
                                         std::string_view component_name,
                                         std::string_view property_name,
                                         const JsonValue& value,
                                         ecs::RangePolicy range_policy) {
    if (!world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "ECS entity is not alive"));
    }
    auto desc = ecs::TypeRegistry::instance().find_by_name(component_name);
    if (!desc) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Unknown reflected component: " + std::string(component_name)));
    }
    if (!desc->get_mut_on_entity) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Component has no live World mutator: " + desc->name));
    }
    void* comp = desc->get_mut_on_entity(world, entity);
    if (!comp) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Entity does not have component: " + desc->name));
    }
    const ecs::PropertyMeta* pm = desc->find_property(property_name);
    if (!pm) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unknown property '" + std::string(property_name) + "' on component '" + desc->name + "'"));
    }
    if (pm->read_only) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Property '" + desc->name + "." + pm->name + "' is read-only"));
    }
    auto pv = property_value_from_json(value, pm->type, pm);
    if (!pv) return std::unexpected(pv.error());
    return desc->set_property(comp, property_name, *pv, range_policy);
}

Result<JsonValue> inspect_world_entity_reflected_components(const ecs::World& world,
                                                            ecs::Entity entity,
                                                            bool include_read_only) {
    if (!world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "ECS entity is not alive"));
    }
    JsonValue out = JsonValue::make_object();
    for (const auto& desc : ecs::TypeRegistry::instance().all_types()) {
        if (!desc || !desc->get_const_on_entity) continue;
        const void* comp = desc->get_const_on_entity(world, entity);
        if (!comp) continue;
        JsonValue cj = JsonValue::make_object();
        for (const ecs::PropertyMeta& pm : desc->properties) {
            if (!include_read_only && (!pm.serializable || pm.read_only)) {
                continue;
            }
            if (auto pv = desc->get_property(comp, pm.name)) {
                cj.set(pm.name, property_value_to_json(*pv, &pm));
            }
        }
        out.set(desc->name, std::move(cj));
    }
    return out;
}

} // namespace stratum::scene
