#include "stratum/scene/scene.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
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
    }
    return "box";
}

Result<ecs::ShapeType> shape_type_from_string(std::string_view s) {
    if (s == "sphere") return ecs::ShapeType::Sphere;
    if (s == "box") return ecs::ShapeType::Box;
    if (s == "capsule") return ecs::ShapeType::Capsule;
    if (s == "plane") return ecs::ShapeType::Plane;
    return std::unexpected(make_error(ErrorCode::ParseError,
                                      "Invalid physics shape type: " + std::string(s)));
}

Quat quat_from_basis(Vec3 col0, Vec3 col1, Vec3 col2) noexcept {
    const float m00 = col0.x, m01 = col1.x, m02 = col2.x;
    const float m10 = col0.y, m11 = col1.y, m12 = col2.y;
    const float m20 = col0.z, m21 = col1.z, m22 = col2.z;

    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

Quat look_at_rotation(Float3 pos, Float3 target) noexcept {
    Vec3 fwd = Vec3(target) - Vec3(pos);
    if (length_sq(fwd) <= 1e-12f) {
        return Quat::identity();
    }
    fwd = normalize(fwd);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.999f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    return quat_from_basis(right, cam_up, -fwd);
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

            if (*decl == "settings") {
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
        auto [ptr, ec] = std::from_chars(first, last, val);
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
        return parse_block([&](const std::string& key) -> Status {
            if (key == "type") {
                auto v = parse_string_or_ident();
                if (!v) return std::unexpected(v.error());
                light.type = std::move(*v);
            } else if (key == "dir") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.dir = *v;
            } else if (key == "color") {
                auto v = parse_float3();
                if (!v) return std::unexpected(v.error());
                light.color = *v;
            } else if (key == "intensity") {
                auto v = parse_float();
                if (!v) return std::unexpected(v.error());
                light.intensity = *v;
            } else {
                return fail("Unknown light field: " + key);
            }
            return {};
        });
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
            } else {
                return fail("Unknown physics field: " + key);
            }
            return {};
        });
    }

    Status parse_entity(SceneEntity& ent) {
        skip_ws_and_comments();
        auto name = parse_string();
        if (!name) return std::unexpected(name.error());
        ent.name = std::move(*name);

        return parse_block([&](const std::string& key) -> Status {
            if (key == "parent") {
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
    out.push_back('"');
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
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

} // namespace

Result<SceneDocument> parse_stscene(std::string_view src) {
    StSceneParser parser(src);
    return parser.parse();
}

Result<SceneDocument> load_stscene(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open scene file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_stscene(oss.str());
}

std::string format_stscene(const SceneDocument& doc) {
    std::ostringstream out;
    out << "scene " << escape_st_string(doc.name) << " {\n";
    out << "  settings { gravity: " << format_f3(doc.settings.gravity)
        << ", ambient: " << format_f3(doc.settings.ambient) << " }\n";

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
            << ", dir: " << format_f3(l.dir)
            << ", color: " << format_f3(l.color)
            << ", intensity: " << format_float(l.intensity)
            << " }\n";
    }

    for (const SceneEntity& e : doc.entities) {
        out << "  entity " << escape_st_string(e.name) << " {\n";
        if (!e.parent.empty()) {
            out << "    parent: " << escape_st_string(e.parent) << "\n";
        }
        out << "    pos: " << format_f3(e.pos)
            << ", rot: " << format_f3(e.rot)
            << ", scale: " << format_f3(e.scale) << "\n";
        if (!e.mesh.empty()) {
            out << "    mesh: " << escape_st_string(e.mesh) << "\n";
        }
        if (!e.visible) {
            out << "    visible: false\n";
        }
        if (e.material) {
            const SceneMaterial& m = *e.material;
            out << "    material: { albedo: " << format_f4(m.albedo)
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
            out << " }\n";
        }
        if (e.physics) {
            const ScenePhysics& p = *e.physics;
            out << "    physics: { body: " << body_type_to_string(p.body)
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
            out << " }\n";
        }
        if (e.skeleton) {
            const SceneSkeleton& sk = *e.skeleton;
            out << "    skeleton: { uri: " << escape_st_string(sk.uri)
                << ", clip: " << sk.clip
                << ", speed: " << format_float(sk.speed)
                << ", playing: " << (sk.playing ? "true" : "false")
                << ", looping: " << (sk.looping ? "true" : "false")
                << " }\n";
        }
        if (e.audio) {
            const SceneAudio& au = *e.audio;
            out << "    audio: { uri: " << escape_st_string(au.uri)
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
            out << "    script: { uri: " << escape_st_string(sc.uri);
            if (!sc.kind.empty()) {
                out << ", kind: " << escape_st_string(sc.kind);
            }
            out << ", enabled: " << (sc.enabled ? "true" : "false")
                << " }\n";
        }
        if (e.network) {
            const SceneNetwork& net = *e.network;
            out << "    network: { net_id: " << net.net_id
                << ", owner_client_id: " << net.owner_client_id
                << ", interest_radius: " << format_float(net.interest_radius)
                << ", authority: " << static_cast<unsigned>(net.authority)
                << ", replicated: " << (net.replicated ? "true" : "false")
                << " }\n";
        }
        out << "  }\n";
    }

    out << "}\n";
    return out.str();
}

Status save_stscene(const std::filesystem::path& path, const SceneDocument& doc) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory: " + ec.message()));
        }
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open scene for writing: " + path.string()));
    }
    const std::string text = format_stscene(doc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed writing scene: " + path.string()));
    }
    return {};
}

JsonValue scene_to_json(const SceneDocument& doc) {
    JsonValue root = JsonValue::make_object();
    root.set("name", doc.name);

    JsonValue settings_j = JsonValue::make_object();
    settings_j.set("gravity", f3_to_json(doc.settings.gravity));
    settings_j.set("ambient", f3_to_json(doc.settings.ambient));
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
        lj.set("color", f3_to_json(l.color));
        lj.set("intensity", l.intensity);
        lights_j.push_back(std::move(lj));
    }
    root.set("lights", std::move(lights_j));

    JsonValue ents_j = JsonValue::make_array();
    for (const SceneEntity& e : doc.entities) {
        JsonValue ej = JsonValue::make_object();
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
            ej.set("physics", std::move(pj));
        }
        if (e.skeleton) {
            JsonValue skj = JsonValue::make_object();
            skj.set("uri", e.skeleton->uri);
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
        ents_j.push_back(std::move(ej));
    }
    root.set("entities", std::move(ents_j));
    return root;
}

Result<SceneDocument> scene_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Scene JSON root must be an object"));
    }
    SceneDocument doc;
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
            doc.lights.push_back(std::move(l));
        }
    }

    if (const auto* ents = json.find("entities"); ents && ents->is_array()) {
        for (const auto& ej : ents->array_val) {
            if (!ej.is_object()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Entity JSON entry must be object"));
            }
            SceneEntity e;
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
                if (const auto* v = mj->find("albedo_tex"); v && v->is_string()) {
                    m.albedo_tex = v->string_val;
                }
                if (const auto* v = mj->find("normal_tex"); v && v->is_string()) {
                    m.normal_tex = v->string_val;
                }
                if (const auto* v = mj->find("orm_tex"); v && v->is_string()) {
                    m.orm_tex = v->string_val;
                }
                if (const auto* v = mj->find("emissive_tex"); v && v->is_string()) {
                    m.emissive_tex = v->string_val;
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
                e.physics = p;
            }
            if (const auto* skj = ej.find("skeleton")) {
                SceneSkeleton sk;
                if (skj->is_string()) {
                    sk.uri = skj->string_val;
                    e.skeleton = std::move(sk);
                } else if (skj->is_object()) {
                    if (const auto* v = skj->find("uri"); v && v->is_string()) sk.uri = v->string_val;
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
            doc.entities.push_back(std::move(e));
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

    if (doc.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Scene name cannot be empty"));
    }
    if (!is_finite_f3(doc.settings.gravity) || !is_finite_f3(doc.settings.ambient)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Scene settings must contain finite values"));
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
        if (!std::isfinite(l.intensity) || l.intensity < 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light intensity must be finite and non-negative: " + l.name));
        }
        if (!is_finite_f3(l.color)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light color must be finite: " + l.name));
        }
        if (!is_finite_f3(l.dir) || !(length_sq(Vec3(l.dir)) > 1e-12f)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Light direction must be finite and non-zero: " + l.name));
        }
    }

    std::unordered_map<std::string, size_t> entity_index;
    entity_index.reserve(doc.entities.size());
    for (size_t i = 0; i < doc.entities.size(); ++i) {
        const SceneEntity& e = doc.entities[i];
        if (e.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity name cannot be empty"));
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
            } else if (const size_t scheme = e.mesh.find("://"); scheme != std::string::npos) {
                if (e.mesh.substr(0, scheme) != "file") {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "Unsupported mesh URI scheme '" + e.mesh + "' on entity " + e.name));
                }
            }
        }
        if (e.material) {
            const SceneMaterial& m = *e.material;
            if (!is_finite_f4(m.albedo) ||
                !std::isfinite(m.roughness) || m.roughness < 0.0f || m.roughness > 1.0f ||
                !std::isfinite(m.metallic) || m.metallic < 0.0f || m.metallic > 1.0f ||
                !std::isfinite(m.emissive) || m.emissive < 0.0f) {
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
        }
        if (e.skeleton) {
            const SceneSkeleton& sk = *e.skeleton;
            if (sk.uri.empty()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Skeleton URI cannot be empty on entity: " + e.name));
            }
            if (const size_t scheme = sk.uri.find("://"); scheme != std::string_view::npos) {
                if (sk.uri.substr(0, scheme) != "file" || sk.uri.size() <= scheme + 3) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Unsupported skeleton URI scheme '" + sk.uri + "' on entity " + e.name));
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
                    const auto [ptr, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), f);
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
            if (const size_t scheme = sc.uri.find("://"); scheme != std::string_view::npos) {
                if (sc.uri.substr(0, scheme) != "file" || sc.uri.size() <= scheme + 3) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Unsupported script URI scheme '" + sc.uri + "' on entity " + e.name));
                }
            }
            if (!sc.kind.empty() && sc.kind != "vm" && sc.kind != "module" &&
                sc.kind != "native" && sc.kind != "stscript") {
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
    }

    // Validate parent references and detect cycles
    std::vector<uint8_t> visit_state(doc.entities.size(), 0); // 0=unvisited, 1=visiting, 2=safe
    for (size_t i = 0; i < doc.entities.size(); ++i) {
        if (visit_state[i] == 2) continue;
        size_t cur = i;
        std::vector<size_t> path;
        while (true) {
            if (visit_state[cur] == 2) break;
            if (visit_state[cur] == 1) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Parent hierarchy cycle involving entity: " + doc.entities[cur].name));
            }
            visit_state[cur] = 1;
            path.push_back(cur);
            const std::string& p_name = doc.entities[cur].parent;
            if (p_name.empty()) break;
            if (p_name == doc.entities[cur].name) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Entity cannot parent itself: " + doc.entities[cur].name));
            }
            auto it = entity_index.find(p_name);
            if (it == entity_index.end()) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Entity '" + doc.entities[cur].name + "' references missing parent '" + p_name + "'"));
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
    if (auto st = validate_scene(doc); !st) {
        return std::unexpected(st.error());
    }

    struct ResolvedSceneEntityAssets {
        bool has_mesh = false;
        uint64_t mesh_id = 0;
        Float3 bounds_min{0.0f, 0.0f, 0.0f};
        Float3 bounds_max{0.0f, 0.0f, 0.0f};

        uint64_t albedo_tex_id = 0;
        uint64_t normal_tex_id = 0;
        uint64_t orm_tex_id = 0;
        uint64_t emissive_tex_id = 0;
    };

    class AssetRollbackGuard {
    public:
        explicit AssetRollbackGuard(assets::AssetRegistry& reg) : registry_(&reg) {
            const auto mesh_ids = reg.all_mesh_ids();
            existing_meshes_.reserve(mesh_ids.size());
            for (uint64_t id : mesh_ids) {
                existing_meshes_.insert(id);
            }
            const auto tex_ids = reg.all_texture_ids();
            existing_textures_.reserve(tex_ids.size());
            for (uint64_t id : tex_ids) {
                existing_textures_.insert(id);
            }
        }

        ~AssetRollbackGuard() noexcept {
            rollback();
        }

        AssetRollbackGuard(const AssetRollbackGuard&) = delete;
        AssetRollbackGuard& operator=(const AssetRollbackGuard&) = delete;

        void record_mesh(uint64_t id) {
            if (existing_meshes_.insert(id).second) {
                new_meshes_.push_back(id);
            }
        }

        void record_texture(uint64_t id) {
            if (existing_textures_.insert(id).second) {
                new_textures_.push_back(id);
            }
        }

        void dismiss() noexcept { armed_ = false; }

        void rollback() noexcept {
            if (!armed_ || !registry_) {
                return;
            }
            armed_ = false;
            for (uint64_t id : new_meshes_) {
                (void)registry_->unload_mesh(id);
            }
            for (uint64_t id : new_textures_) {
                (void)registry_->unload_texture(id);
            }
        }

    private:
        assets::AssetRegistry* registry_ = nullptr;
        std::unordered_set<uint64_t> existing_meshes_;
        std::unordered_set<uint64_t> existing_textures_;
        std::vector<uint64_t> new_meshes_;
        std::vector<uint64_t> new_textures_;
        bool armed_ = true;
    };

    class WorldRollbackGuard {
    public:
        explicit WorldRollbackGuard(ecs::World& w, size_t reserve_count) : world_(&w) {
            created_.reserve(reserve_count);
        }

        ~WorldRollbackGuard() noexcept {
            rollback();
        }

        WorldRollbackGuard(const WorldRollbackGuard&) = delete;
        WorldRollbackGuard& operator=(const WorldRollbackGuard&) = delete;

        void track(ecs::Entity e) {
            created_.push_back(e);
        }

        void dismiss() noexcept { armed_ = false; }

        void rollback() noexcept {
            if (!armed_ || !world_) {
                return;
            }
            armed_ = false;
            for (auto it = created_.rbegin(); it != created_.rend(); ++it) {
                if (world_->is_alive(*it)) {
                    world_->destroy_entity(*it);
                }
            }
        }

    private:
        ecs::World* world_ = nullptr;
        std::vector<ecs::Entity> created_;
        bool armed_ = true;
    };

    // Phase 1: Resolve all meshes and material texture slots BEFORE touching `world`.
    // On any failure, AssetRollbackGuard unloads newly added assets and `world` stays untouched.
    AssetRollbackGuard asset_rollback(registry);
    std::vector<ResolvedSceneEntityAssets> resolved_entities;
    resolved_entities.reserve(doc.entities.size());

    for (const SceneEntity& se : doc.entities) {
        ResolvedSceneEntityAssets resolved{};

        if (!se.mesh.empty()) {
            auto asset_res = registry.load_mesh(se.mesh, base_dir);
            if (!asset_res) {
                return std::unexpected(asset_res.error());
            }
            asset_rollback.record_mesh(*asset_res);
            resolved.has_mesh = true;
            resolved.mesh_id = *asset_res;
            if (const assets::MeshData* mesh_ptr = registry.get_mesh(*asset_res)) {
                resolved.bounds_min = mesh_ptr->aabb_min;
                resolved.bounds_max = mesh_ptr->aabb_max;
            }
        }

        if (se.material) {
            auto load_tex = [&](const std::string& uri, bool srgb, uint64_t& out_id) -> Status {
                if (uri.empty()) {
                    out_id = 0;
                    return {};
                }
                auto tex = registry.load_texture(uri, base_dir, srgb);
                if (!tex) {
                    return std::unexpected(tex.error());
                }
                asset_rollback.record_texture(*tex);
                out_id = *tex;
                return {};
            };

            if (auto st = load_tex(se.material->albedo_tex, true, resolved.albedo_tex_id); !st) {
                return std::unexpected(st.error());
            }
            if (auto st = load_tex(se.material->normal_tex, false, resolved.normal_tex_id); !st) {
                return std::unexpected(st.error());
            }
            if (auto st = load_tex(se.material->orm_tex, false, resolved.orm_tex_id); !st) {
                return std::unexpected(st.error());
            }
            if (auto st = load_tex(se.material->emissive_tex, true, resolved.emissive_tex_id); !st) {
                return std::unexpected(st.error());
            }
        }

        resolved_entities.push_back(resolved);
    }

    // Phase 2: Commit entities & components into `world` under defense-in-depth WorldRollbackGuard.
    WorldRollbackGuard world_rollback(
        world, doc.cameras.size() + doc.lights.size() + doc.entities.size());
    EntityMap out;

    for (const SceneCamera& cam : doc.cameras) {
        const ecs::Entity e = world.create_entity();
        world_rollback.track(e);

        ecs::NameComponent nc;
        nc.set_name(cam.name);
        world.add_component(e, nc);

        ecs::TransformComponent tf;
        tf.position = cam.pos;
        tf.rotation = look_at_rotation(cam.pos, cam.look_at);
        tf.scale = {1.0f, 1.0f, 1.0f};
        tf.dirty = true;
        world.add_component(e, tf);

        ecs::CameraComponent cc;
        cc.fov_y_deg = cam.fov;
        cc.near_z = cam.near_z;
        cc.far_z = cam.far_z;
        cc.primary = cam.primary;
        world.add_component(e, cc);

        out.cameras.emplace(cam.name, e);
    }

    for (const SceneLight& l : doc.lights) {
        const ecs::Entity e = world.create_entity();
        world_rollback.track(e);

        ecs::NameComponent nc;
        nc.set_name(l.name);
        world.add_component(e, nc);

        ecs::TransformComponent tf;
        tf.dirty = true;
        world.add_component(e, tf);

        ecs::DirectionalLightComponent dlc;
        dlc.direction = normalize(Vec3(l.dir)).to_float3();
        dlc.color = l.color;
        dlc.intensity = l.intensity;
        world.add_component(e, dlc);

        out.lights.emplace(l.name, e);
    }

    for (size_t i = 0; i < doc.entities.size(); ++i) {
        const SceneEntity& se = doc.entities[i];
        const ResolvedSceneEntityAssets& resolved = resolved_entities[i];

        const ecs::Entity e = world.create_entity();
        world_rollback.track(e);

        ecs::NameComponent nc;
        nc.set_name(se.name);
        world.add_component(e, nc);

        ecs::TransformComponent tf;
        tf.position = se.pos;
        tf.rotation = Quat::from_euler_xyz(radians(se.rot.x), radians(se.rot.y), radians(se.rot.z));
        tf.scale = se.scale;
        tf.dirty = true;
        world.add_component(e, tf);

        if (resolved.has_mesh) {
            ecs::MeshRendererComponent mr;
            mr.mesh_asset_id = resolved.mesh_id;
            mr.bounds_min = resolved.bounds_min;
            mr.bounds_max = resolved.bounds_max;
            mr.visible = se.visible;
            world.add_component(e, mr);
        }

        if (se.material) {
            ecs::MaterialComponent mc;
            mc.base_color = se.material->albedo;
            mc.metallic = se.material->metallic;
            mc.roughness = se.material->roughness;
            mc.emissive = se.material->emissive;
            mc.flags = se.material->flags;
            mc.albedo_tex_id = resolved.albedo_tex_id;
            mc.normal_tex_id = resolved.normal_tex_id;
            mc.orm_tex_id = resolved.orm_tex_id;
            mc.emissive_tex_id = resolved.emissive_tex_id;
            world.add_component(e, mc);
        } else if (resolved.has_mesh || se.skeleton.has_value()) {
            world.add_component(e, ecs::MaterialComponent{});
        }

        if (se.skeleton) {
            const uint64_t skel_id = assets::AssetRegistry::compute_asset_id(se.skeleton->uri);
            ecs::SkinnedMeshComponent sk;
            sk.skeleton_asset_id = skel_id;
            sk.active_clip_index = se.skeleton->clip;
            sk.speed = se.skeleton->speed;
            sk.playing = se.skeleton->playing;
            sk.looping = se.skeleton->looping;
            world.add_component(e, sk);

            if (!resolved.has_mesh) {
                ecs::MeshRendererComponent mr;
                mr.mesh_asset_id = skel_id;
                mr.visible = se.visible;
                world.add_component(e, mr);
            }

            out.skeleton_bindings.push_back(SceneResourceBinding{
                e,
                se.skeleton->uri,
                std::to_string(se.skeleton->clip),
                se.skeleton->speed,
                se.skeleton->playing
            });
        }

        if (se.audio) {
            ecs::AudioSourceComponent ac;
            ac.clip_id = fnv1a_64(se.audio->uri);
            ac.volume = se.audio->volume;
            ac.pitch = se.audio->pitch;
            ac.min_distance = se.audio->min_distance;
            ac.max_distance = se.audio->max_distance;
            ac.looping = se.audio->looping;
            ac.spatial = se.audio->spatial;
            ac.playing = se.audio->playing;
            ac.streamed = se.audio->streamed;
            world.add_component(e, ac);

            out.audio_bindings.push_back(SceneResourceBinding{
                e,
                se.audio->uri,
                se.audio->streamed ? "stream" : "clip",
                se.audio->volume,
                se.audio->playing
            });
        }

        if (se.script) {
            ecs::ScriptComponent sc;
            sc.script_id = fnv1a_64(se.script->uri);
            sc.enabled = se.script->enabled;
            world.add_component(e, sc);

            out.script_bindings.push_back(SceneResourceBinding{
                e,
                se.script->uri,
                se.script->kind,
                0.0f,
                se.script->enabled
            });
        }

        if (se.network) {
            ecs::NetworkIdentityComponent nc_net;
            nc_net.net_id = se.network->net_id;
            nc_net.owner_client_id = se.network->owner_client_id;
            nc_net.interest_radius = se.network->interest_radius;
            nc_net.authority = se.network->authority;
            nc_net.replicated = se.network->replicated;
            world.add_component(e, nc_net);
        }

        if (se.physics) {
            ecs::RigidBodyDescComponent rb;
            rb.type = se.physics->body;
            rb.mass = se.physics->mass;
            rb.restitution = se.physics->restitution;
            rb.friction = se.physics->friction;
            rb.linear_damping = se.physics->linear_damping;
            rb.angular_damping = se.physics->angular_damping;
            world.add_component(e, rb);

            ecs::ColliderDescComponent col;
            col.shape = se.physics->shape;
            col.half_extents = se.physics->half_extents;
            col.radius = se.physics->radius;
            col.half_height = se.physics->half_height;
            col.plane_normal = se.physics->plane_normal;
            col.plane_offset = se.physics->plane_offset;
            world.add_component(e, col);
        }

        out.entities.emplace(se.name, e);
    }

    // Wire parent-child hierarchy after all entities exist
    for (const SceneEntity& se : doc.entities) {
        if (se.parent.empty()) continue;
        auto child_it = out.entities.find(se.name);
        auto parent_it = out.entities.find(se.parent);
        if (child_it != out.entities.end() && parent_it != out.entities.end()) {
            ecs::attach_child(world, child_it->second, parent_it->second);
        }
    }

    // Ensure primary camera has an AudioListenerComponent when scene defines audio bindings
    if (!out.audio_bindings.empty() && !out.cameras.empty()) {
        ecs::Entity listener_cam = ecs::Entity::null();
        for (const auto& [cname, ce] : out.cameras) {
            (void)cname;
            if (const auto* cc = world.get<ecs::CameraComponent>(ce); cc && cc->primary) {
                listener_cam = ce;
                break;
            }
        }
        if (!listener_cam.is_valid()) {
            listener_cam = out.cameras.begin()->second;
        }
        if (listener_cam.is_valid() && !world.get<ecs::AudioListenerComponent>(listener_cam)) {
            world.add_component(listener_cam, ecs::AudioListenerComponent{});
        }
    }

    ecs::propagate_transforms(world);
    world_rollback.dismiss();
    asset_rollback.dismiss();
    return out;
}

} // namespace stratum::scene
