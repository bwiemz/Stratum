#include "stratum/mcp/authoring_api.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/core/crash_reporter.hpp"

#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/scripting/blueprint_compiler.hpp"
#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/gltf_export.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/queries.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/scene/deploy_verifier.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene_migration.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/world/collab_world.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace stratum::mcp {

namespace {

using scene::JsonValue;

struct DiskFileSnapshot {
    bool existed = false;
    std::string bytes;
};

// POSIX reports a path below a regular file with an error of its own. Windows only says that it does not exist.
bool is_below_a_file(const std::filesystem::path& path) {
    for (std::filesystem::path dir = path.parent_path(); !dir.empty(); dir = dir.parent_path()) {
        std::error_code ec;
        const auto st = std::filesystem::status(dir, ec);
        if (std::filesystem::exists(st)) {
            return !std::filesystem::is_directory(st);
        }
        if (dir == dir.parent_path()) {
            break;
        }
    }
    return false;
}

DiskFileSnapshot capture_disk_file_snapshot(const std::filesystem::path& path) {
    DiskFileSnapshot snap{};
    std::error_code ec;
    if (!path.empty() && std::filesystem::exists(path, ec) && !ec &&
        std::filesystem::is_regular_file(path, ec) && !ec) {
        std::ifstream ifs(path, std::ios::binary);
        if (ifs.is_open()) {
            snap.existed = true;
            snap.bytes.assign((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
        }
    }
    return snap;
}

void restore_disk_file_snapshot_locked(const scene::SceneFileLock& held_lock,
                                       const std::filesystem::path& path,
                                       const DiskFileSnapshot& snap) noexcept {
    if (path.empty() || !held_lock.is_locked() || !held_lock.matches_path(path)) {
        return;
    }
    std::error_code ec;
    if (!snap.existed) {
        std::filesystem::remove(path, ec);
        return;
    }
    (void)core::os_write_file_atomic_durable(path, snap.bytes, "restore");
}

Status verify_scene_target_parent_exists(const std::filesystem::path& target) {
    if (target.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No scene path configured for save"));
    }
    std::error_code ec;
    if (std::filesystem::exists(target, ec) && !ec &&
        std::filesystem::is_directory(target, ec) && !ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Target scene path is a directory: " + target.string()));
    }
    if (target.has_parent_path()) {
        const std::filesystem::path parent = target.parent_path();
        if (!std::filesystem::exists(parent, ec) || ec ||
            !std::filesystem::is_directory(parent, ec) || ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Target scene parent directory does not exist: " + parent.string()));
        }
    }
    return {};
}

bool paths_match_scene_target(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec_a;
    std::error_code ec_b;
    const std::filesystem::path ca = std::filesystem::weakly_canonical(a, ec_a);
    const std::filesystem::path cb = std::filesystem::weakly_canonical(b, ec_b);
    if (!ec_a && !ec_b) {
        return ca == cb;
    }
    return a.lexically_normal() == b.lexically_normal();
}

// --- Safe JSON helpers (bounds + finiteness checked; zero float-cast-overflow UB) ---

bool try_get_f64(const JsonValue* v, double& out) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) return false;
    out = v->number_val;
    return true;
}

bool try_get_f32(const JsonValue* v, float& out) noexcept {
    double d = 0.0;
    if (!try_get_f64(v, d)) return false;
    if (d < -static_cast<double>(std::numeric_limits<float>::max()) ||
        d >  static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
    out = static_cast<float>(d);
    return true;
}

bool try_get_u32(const JsonValue* v, uint32_t& out) noexcept {
    double d = 0.0;
    if (!try_get_f64(v, d)) return false;
    if (d < 0.0 || d > static_cast<double>(std::numeric_limits<uint32_t>::max()) || std::floor(d) != d) {
        return false;
    }
    out = static_cast<uint32_t>(d);
    return true;
}

bool try_get_i32(const JsonValue* v, int32_t& out) noexcept {
    double d = 0.0;
    if (!try_get_f64(v, d)) return false;
    if (d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        d > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
        std::floor(d) != d) {
        return false;
    }
    out = static_cast<int32_t>(d);
    return true;
}

bool try_get_u64(const JsonValue* v, uint64_t& out) noexcept {
    if (!v) return false;
    if (v->is_string()) {
        std::string_view sv = v->string_val;
        int base = 10;
        if (sv.starts_with("0x") || sv.starts_with("0X")) {
            sv.remove_prefix(2);
            base = 16;
        }
        if (sv.empty()) return false;
        uint64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed, base);
        if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
        out = parsed;
        return true;
    }
    double d = 0.0;
    if (!try_get_f64(v, d)) return false;
    if (d < 0.0 || d > 9007199254740991.0 || std::floor(d) != d) return false;
    out = static_cast<uint64_t>(d);
    return true;
}

bool try_get_bool(const JsonValue* v, bool& out) noexcept {
    if (!v || !v->is_bool()) return false;
    out = v->bool_val;
    return true;
}

bool try_get_str(const JsonValue* v, std::string& out) {
    if (!v || !v->is_string()) return false;
    out = v->string_val;
    return true;
}

bool try_get_float2(const JsonValue* v, Float2& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 2u) return false;
    float x = 0.0f, y = 0.0f;
    if (!try_get_f32(&v->array_val[0], x) || !try_get_f32(&v->array_val[1], y)) return false;
    out = Float2{x, y};
    return true;
}

bool try_get_float3(const JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (!try_get_f32(&v->array_val[0], x) ||
        !try_get_f32(&v->array_val[1], y) ||
        !try_get_f32(&v->array_val[2], z)) {
        return false;
    }
    out = Float3{x, y, z};
    return true;
}

bool try_get_float4(const JsonValue* v, Float4& out) noexcept {
    if (!v || !v->is_array() || (v->array_val.size() != 3u && v->array_val.size() != 4u)) return false;
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
    if (!try_get_f32(&v->array_val[0], x) ||
        !try_get_f32(&v->array_val[1], y) ||
        !try_get_f32(&v->array_val[2], z)) {
        return false;
    }
    if (v->array_val.size() == 4u && !try_get_f32(&v->array_val[3], w)) return false;
    out = Float4{x, y, z, w};
    return true;
}

JsonValue float3_to_json(Float3 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    a.push_back(v.z);
    return a;
}

JsonValue vec3_to_json(Vec3 v) {
    return float3_to_json(v.to_float3());
}

JsonValue quat_to_json(Quat q) {
    JsonValue a = JsonValue::make_array();
    a.push_back(q.x);
    a.push_back(q.y);
    a.push_back(q.z);
    a.push_back(q.w);
    return a;
}

JsonValue float4_to_json(Float4 v) {
    JsonValue a = JsonValue::make_array();
    a.push_back(v.x);
    a.push_back(v.y);
    a.push_back(v.z);
    a.push_back(v.w);
    return a;
}

std::string hex_u64(uint64_t h) {
    return std::format("0x{:016x}", h);
}

const char* body_type_str(ecs::BodyType t) noexcept {
    switch (t) {
        case ecs::BodyType::Static: return "static";
        case ecs::BodyType::Dynamic: return "dynamic";
        case ecs::BodyType::Kinematic: return "kinematic";
    }
    return "static";
}

bool parse_body_type(std::string_view s, ecs::BodyType& out) noexcept {
    if (s == "static") { out = ecs::BodyType::Static; return true; }
    if (s == "dynamic") { out = ecs::BodyType::Dynamic; return true; }
    if (s == "kinematic") { out = ecs::BodyType::Kinematic; return true; }
    return false;
}

const char* shape_type_str(ecs::ShapeType t) noexcept {
    switch (t) {
        case ecs::ShapeType::Box: return "box";
        case ecs::ShapeType::Sphere: return "sphere";
        case ecs::ShapeType::Capsule: return "capsule";
        case ecs::ShapeType::Plane: return "plane";
        case ecs::ShapeType::Heightfield: return "heightfield";
    }
    return "box";
}

bool parse_shape_type(std::string_view s, ecs::ShapeType& out) noexcept {
    if (s == "box") { out = ecs::ShapeType::Box; return true; }
    if (s == "sphere") { out = ecs::ShapeType::Sphere; return true; }
    if (s == "capsule") { out = ecs::ShapeType::Capsule; return true; }
    if (s == "plane") { out = ecs::ShapeType::Plane; return true; }
    if (s == "heightfield") { out = ecs::ShapeType::Heightfield; return true; }
    return false;
}

const char* joint_type_str(physics::JointType t) noexcept {
    switch (t) {
        case physics::JointType::Fixed: return "fixed";
        case physics::JointType::Distance: return "distance";
        case physics::JointType::Hinge: return "hinge";
        case physics::JointType::BallSocket: return "ball_socket";
        case physics::JointType::Slider: return "slider";
    }
    return "fixed";
}

const char* event_type_str(physics::ContactEventType t) noexcept {
    switch (t) {
        case physics::ContactEventType::Enter: return "enter";
        case physics::ContactEventType::Stay: return "stay";
        case physics::ContactEventType::Exit: return "exit";
    }
    return "enter";
}

bool parse_compression(std::string_view s, assets::TextureCompression& out) noexcept {
    if (s.empty() || s == "none" || s == "rgba8") { out = assets::TextureCompression::None; return true; }
    if (s == "bc1") { out = assets::TextureCompression::BC1; return true; }
    if (s == "bc3") { out = assets::TextureCompression::BC3; return true; }
    if (s == "bc5") { out = assets::TextureCompression::BC5; return true; }
    return false;
}

bool parse_action_id(std::string_view s, platform::ActionId& out) noexcept {
    if (s == "MoveForward") { out = platform::ActionId::MoveForward; return true; }
    if (s == "MoveBackward") { out = platform::ActionId::MoveBackward; return true; }
    if (s == "MoveLeft") { out = platform::ActionId::MoveLeft; return true; }
    if (s == "MoveRight") { out = platform::ActionId::MoveRight; return true; }
    if (s == "Jump") { out = platform::ActionId::Jump; return true; }
    if (s == "Fire") { out = platform::ActionId::Fire; return true; }
    if (s == "Boost") { out = platform::ActionId::Boost; return true; }
    if (s == "Quit") { out = platform::ActionId::Quit; return true; }
    if (s == "Custom0") { out = platform::ActionId::Custom0; return true; }
    if (s == "Custom1") { out = platform::ActionId::Custom1; return true; }
    return false;
}

bool parse_axis_id(std::string_view s, platform::AxisId& out) noexcept {
    if (s == "MoveX") { out = platform::AxisId::MoveX; return true; }
    if (s == "MoveY") { out = platform::AxisId::MoveY; return true; }
    if (s == "LookX") { out = platform::AxisId::LookX; return true; }
    if (s == "LookY") { out = platform::AxisId::LookY; return true; }
    if (s == "Zoom") { out = platform::AxisId::Zoom; return true; }
    return false;
}

std::string_view memory_tag_name(MemoryTag tag) noexcept {
    switch (tag) {
        case MemoryTag::Core: return "Core";
        case MemoryTag::ECS: return "ECS";
        case MemoryTag::Render: return "Render";
        case MemoryTag::Physics: return "Physics";
        case MemoryTag::Assets: return "Assets";
        case MemoryTag::Scene: return "Scene";
        case MemoryTag::Temp: return "Temp";
        case MemoryTag::Animation: return "Animation";
        case MemoryTag::Editor: return "Editor";
        case MemoryTag::Audio: return "Audio";
        case MemoryTag::Scripting: return "Scripting";
        case MemoryTag::Network: return "Network";
        case MemoryTag::UI: return "UI";
        case MemoryTag::Navigation: return "Navigation";
        case MemoryTag::Particles: return "Particles";
        case MemoryTag::Terrain: return "Terrain";
        case MemoryTag::AI: return "AI";
        case MemoryTag::Plugin: return "Plugin";
        case MemoryTag::Count: return "Count";
    }
    return "Unknown";
}

bool parse_memory_tag(std::string_view s, MemoryTag& out) noexcept {
    for (size_t i = 0; i < static_cast<size_t>(MemoryTag::Count); ++i) {
        const auto tag = static_cast<MemoryTag>(i);
        if (memory_tag_name(tag) == s) {
            out = tag;
            return true;
        }
    }
    return false;
}

JsonValue memory_tracker_to_json() {
    JsonValue mem = JsonValue::make_object();
    mem.set("total_live_bytes", MemoryTracker::total_live_bytes());
    JsonValue per_tag = JsonValue::make_object();
    for (size_t i = 0; i < static_cast<size_t>(MemoryTag::Count); ++i) {
        const auto tag = static_cast<MemoryTag>(i);
        const TagStats st = MemoryTracker::stats(tag);
        JsonValue t = JsonValue::make_object();
        t.set("current_bytes", st.current_bytes);
        t.set("peak_bytes", st.peak_bytes);
        t.set("alloc_count", st.total_allocs);
        t.set("free_count", st.total_frees);
        per_tag.set(memory_tag_name(tag), std::move(t));
    }
    mem.set("per_tag", std::move(per_tag));
    return mem;
}

JsonValue camera_to_json(const scene::SceneCamera& c) {
    JsonValue j = JsonValue::make_object();
    j.set("name", c.name);
    j.set("pos", float3_to_json(c.pos));
    j.set("look_at", float3_to_json(c.look_at));
    j.set("fov", c.fov);
    j.set("near", c.near_z);
    j.set("far", c.far_z);
    j.set("primary", c.primary);
    return j;
}

Result<scene::SceneCamera> camera_from_json(const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Camera definition must be an object"));
    }
    scene::SceneCamera c{};
    if (!try_get_str(j.find("name"), c.name) || c.name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Camera requires non-empty 'name'"));
    }
    if (const auto* v = j.find("pos")) {
        if (!try_get_float3(v, c.pos)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid camera 'pos'"));
    }
    if (const auto* v = j.find("look_at")) {
        if (!try_get_float3(v, c.look_at)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid camera 'look_at'"));
    }
    if (const auto* v = j.find("fov")) {
        if (!try_get_f32(v, c.fov) || c.fov <= 1.0f || c.fov >= 179.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid camera 'fov'"));
        }
    }
    if (const auto* v = j.find("near")) {
        if (!try_get_f32(v, c.near_z) || c.near_z <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid camera 'near'"));
        }
    }
    if (const auto* v = j.find("far")) {
        if (!try_get_f32(v, c.far_z) || c.far_z <= c.near_z) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid camera 'far'"));
        }
    }
    if (const auto* v = j.find("primary")) {
        if (!try_get_bool(v, c.primary)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid camera 'primary'"));
        }
    }
    return c;
}

JsonValue light_to_json(const scene::SceneLight& l) {
    JsonValue j = JsonValue::make_object();
    j.set("name", l.name);
    j.set("type", l.type);
    j.set("dir", float3_to_json(l.dir));
    j.set("pos", float3_to_json(l.pos));
    j.set("color", float3_to_json(l.color));
    j.set("intensity", l.intensity);
    j.set("range", l.range);
    j.set("inner_cone_deg", l.inner_cone_deg);
    j.set("outer_cone_deg", l.outer_cone_deg);
    if (l.type == "area") {
        JsonValue sz = JsonValue::make_array();
        sz.push_back(l.size.x);
        sz.push_back(l.size.y);
        j.set("size", std::move(sz));
        j.set("right", float3_to_json(l.right));
        j.set("up", float3_to_json(l.up));
    }
    j.set("cast_shadows", l.cast_shadows);
    return j;
}

Result<scene::SceneLight> light_from_json(const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Light definition must be an object"));
    }
    scene::SceneLight l{};
    if (!try_get_str(j.find("name"), l.name) || l.name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Light requires non-empty 'name'"));
    }
    if (const auto* v = j.find("type")) {
        if (!try_get_str(v, l.type)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'type'"));
    }
    if (const auto* v = j.find("dir")) {
        if (!try_get_float3(v, l.dir)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'dir'"));
    }
    if (const auto* v = j.find("pos")) {
        if (!try_get_float3(v, l.pos)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'pos'"));
    }
    if (const auto* v = j.find("color")) {
        if (!try_get_float3(v, l.color)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'color'"));
    }
    if (const auto* v = j.find("intensity")) {
        if (!try_get_f32(v, l.intensity) || l.intensity < 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'intensity'"));
        }
    }
    if (const auto* v = j.find("range")) {
        if (!try_get_f32(v, l.range) || l.range < 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'range'"));
        }
    }
    const auto* ic = j.find("inner_cone_deg");
    if (!ic) ic = j.find("inner_cone");
    if (ic) {
        if (!try_get_f32(ic, l.inner_cone_deg)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'inner_cone_deg'"));
        }
    }
    const auto* oc = j.find("outer_cone_deg");
    if (!oc) oc = j.find("outer_cone");
    if (oc) {
        if (!try_get_f32(oc, l.outer_cone_deg)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'outer_cone_deg'"));
        }
    }
    if (const auto* v = j.find("size")) {
        if (!try_get_float2(v, l.size) || l.size.x <= 0.0f || l.size.y <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'size'"));
        }
    }
    if (const auto* v = j.find("right")) {
        if (!try_get_float3(v, l.right)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'right'"));
        }
    }
    if (const auto* v = j.find("up")) {
        if (!try_get_float3(v, l.up)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'up'"));
        }
    }
    if (const auto* v = j.find("cast_shadows")) {
        if (!try_get_bool(v, l.cast_shadows)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid light 'cast_shadows'"));
        }
    } else {
        l.cast_shadows = (l.type == "directional");
    }
    return l;
}

Status parse_material_patch(scene::SceneMaterial& m, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "material must be an object"));
    if (const auto* v = j.find("albedo")) {
        if (!try_get_float4(v, m.albedo)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.albedo"));
    }
    if (const auto* v = j.find("roughness")) {
        if (!try_get_f32(v, m.roughness)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.roughness"));
    }
    if (const auto* v = j.find("metallic")) {
        if (!try_get_f32(v, m.metallic)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.metallic"));
    }
    if (const auto* v = j.find("emissive")) {
        if (!try_get_f32(v, m.emissive)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.emissive"));
    }
    if (const auto* v = j.find("flags")) {
        if (!try_get_u32(v, m.flags)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.flags"));
    }
    if (const auto* v = j.find("albedo_tex")) {
        if (!try_get_str(v, m.albedo_tex)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.albedo_tex"));
    }
    if (const auto* v = j.find("normal_tex")) {
        if (!try_get_str(v, m.normal_tex)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.normal_tex"));
    }
    if (const auto* v = j.find("orm_tex")) {
        if (!try_get_str(v, m.orm_tex)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.orm_tex"));
    }
    if (const auto* v = j.find("emissive_tex")) {
        if (!try_get_str(v, m.emissive_tex)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.emissive_tex"));
    }
    if (const auto* v = j.find("emissive_color")) {
        if (!try_get_float3(v, m.emissive_color) ||
            m.emissive_color.x < 0.0f || m.emissive_color.y < 0.0f || m.emissive_color.z < 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.emissive_color"));
        }
    }
    if (const auto* v = j.find("clearcoat")) {
        if (!try_get_f32(v, m.clearcoat) || m.clearcoat < 0.0f || m.clearcoat > 1.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.clearcoat"));
        }
    }
    if (const auto* v = j.find("clearcoat_roughness")) {
        if (!try_get_f32(v, m.clearcoat_roughness) || m.clearcoat_roughness < 0.0f || m.clearcoat_roughness > 1.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.clearcoat_roughness"));
        }
    }
    if (const auto* v = j.find("sheen")) {
        if (!try_get_f32(v, m.sheen) || m.sheen < 0.0f || m.sheen > 1.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.sheen"));
        }
    }
    if (const auto* v = j.find("sheen_color")) {
        if (!try_get_float3(v, m.sheen_color)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.sheen_color"));
        }
    }
    if (const auto* v = j.find("subsurface")) {
        if (!try_get_f32(v, m.subsurface) || m.subsurface < 0.0f || m.subsurface > 1.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.subsurface"));
        }
    }
    if (const auto* v = j.find("subsurface_color")) {
        if (!try_get_float3(v, m.subsurface_color)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.subsurface_color"));
        }
    }
    if (const auto* v = j.find("alpha_mode")) {
        if (v->is_string()) {
            if (v->string_val == "opaque" || v->string_val == "OPAQUE") m.alpha_mode = 0u;
            else if (v->string_val == "mask" || v->string_val == "MASK") m.alpha_mode = 1u;
            else if (v->string_val == "blend" || v->string_val == "BLEND") m.alpha_mode = 2u;
            else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.alpha_mode"));
        } else {
            uint32_t am = 0u;
            if (!try_get_u32(v, am) || am > 2u) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.alpha_mode"));
            }
            m.alpha_mode = static_cast<uint8_t>(am);
        }
    }
    if (const auto* v = j.find("alpha_cutoff")) {
        if (!try_get_f32(v, m.alpha_cutoff) || m.alpha_cutoff < 0.0f || m.alpha_cutoff > 1.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material.alpha_cutoff"));
        }
    }
    return {};
}

Status parse_physics_patch(scene::ScenePhysics& p, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "physics must be an object"));
    if (const auto* v = j.find("body")) {
        std::string s;
        if (!try_get_str(v, s) || !parse_body_type(s, p.body)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.body"));
        }
    }
    if (const auto* v = j.find("shape")) {
        std::string s;
        if (!try_get_str(v, s) || !parse_shape_type(s, p.shape)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.shape"));
        }
    }
    if (const auto* v = j.find("mass")) {
        if (!try_get_f32(v, p.mass) || p.mass < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.mass"));
    }
    if (const auto* v = j.find("restitution")) {
        if (!try_get_f32(v, p.restitution)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.restitution"));
    }
    if (const auto* v = j.find("friction")) {
        if (!try_get_f32(v, p.friction)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.friction"));
    }
    if (const auto* v = j.find("linear_damping")) {
        if (!try_get_f32(v, p.linear_damping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.linear_damping"));
    }
    if (const auto* v = j.find("angular_damping")) {
        if (!try_get_f32(v, p.angular_damping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.angular_damping"));
    }
    if (const auto* v = j.find("half_extents")) {
        if (!try_get_float3(v, p.half_extents)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.half_extents"));
    }
    if (const auto* v = j.find("radius")) {
        if (!try_get_f32(v, p.radius) || p.radius <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.radius"));
    }
    if (const auto* v = j.find("half_height")) {
        if (!try_get_f32(v, p.half_height) || p.half_height < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.half_height"));
    }
    if (const auto* v = j.find("plane_normal")) {
        if (!try_get_float3(v, p.plane_normal)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.plane_normal"));
    }
    if (const auto* v = j.find("plane_offset")) {
        if (!try_get_f32(v, p.plane_offset)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.plane_offset"));
    }
    if (const auto* v = j.find("collision_layer")) {
        if (!try_get_u32(v, p.collision_layer)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.collision_layer"));
    }
    if (const auto* v = j.find("collision_mask")) {
        if (!try_get_u32(v, p.collision_mask)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.collision_mask"));
    }
    if (const auto* v = j.find("is_trigger")) {
        if (!try_get_bool(v, p.is_trigger)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.is_trigger"));
    }
    if (const auto* v = j.find("enable_ccd")) {
        if (!try_get_bool(v, p.enable_ccd)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid physics.enable_ccd"));
    }
    return {};
}

Status parse_cc_patch(scene::SceneCharacterController& cc, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "character_controller must be an object"));
    if (const auto* v = j.find("radius")) {
        if (!try_get_f32(v, cc.radius) || cc.radius <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.radius"));
    }
    if (const auto* v = j.find("half_height")) {
        if (!try_get_f32(v, cc.half_height) || cc.half_height < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.half_height"));
    }
    if (const auto* v = j.find("max_slope_deg")) {
        if (!try_get_f32(v, cc.max_slope_deg)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.max_slope_deg"));
    }
    if (const auto* v = j.find("step_height")) {
        if (!try_get_f32(v, cc.step_height) || cc.step_height < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.step_height"));
    }
    if (const auto* v = j.find("skin_width")) {
        if (!try_get_f32(v, cc.skin_width) || cc.skin_width < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.skin_width"));
    }
    if (const auto* v = j.find("collision_layer")) {
        if (!try_get_u32(v, cc.collision_layer)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.collision_layer"));
    }
    if (const auto* v = j.find("collision_mask")) {
        if (!try_get_u32(v, cc.collision_mask)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid character_controller.collision_mask"));
    }
    return {};
}

Status parse_nav_agent_patch(scene::SceneNavAgent& na, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "nav_agent must be an object"));
    if (const auto* v = j.find("radius")) {
        if (!try_get_f32(v, na.radius) || na.radius <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.radius"));
    }
    if (const auto* v = j.find("height")) {
        if (!try_get_f32(v, na.height) || na.height <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.height"));
    }
    if (const auto* v = j.find("max_speed")) {
        if (!try_get_f32(v, na.max_speed) || na.max_speed <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.max_speed"));
    }
    if (const auto* v = j.find("max_acceleration")) {
        if (!try_get_f32(v, na.max_acceleration) || na.max_acceleration <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.max_acceleration"));
    }
    if (const auto* v = j.find("target")) {
        if (!try_get_float3(v, na.target)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.target"));
        na.has_target = true;
    }
    if (const auto* v = j.find("has_target")) {
        if (!try_get_bool(v, na.has_target)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.has_target"));
    }
    if (const auto* v = j.find("enabled")) {
        if (!try_get_bool(v, na.enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_agent.enabled"));
    }
    return {};
}

Status parse_ai_agent_patch(scene::SceneAiAgent& ai, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "ai_agent must be an object"));
    if (const auto* v = j.find("behavior_tree")) {
        if (!try_get_str(v, ai.behavior_tree_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.behavior_tree"));
    }
    if (const auto* v = j.find("sight_range")) {
        if (!try_get_f32(v, ai.sight_range) || ai.sight_range < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.sight_range"));
    }
    if (const auto* v = j.find("fov_deg")) {
        if (!try_get_f32(v, ai.fov_deg) || ai.fov_deg <= 0.0f || ai.fov_deg > 360.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.fov_deg"));
    }
    if (const auto* v = j.find("eye_height")) {
        if (!try_get_f32(v, ai.eye_height)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.eye_height"));
    }
    if (const auto* v = j.find("hearing_range")) {
        if (!try_get_f32(v, ai.hearing_range) || ai.hearing_range < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.hearing_range"));
    }
    if (const auto* v = j.find("hearing_threshold")) {
        if (!try_get_f32(v, ai.hearing_threshold) || ai.hearing_threshold < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.hearing_threshold"));
    }
    if (const auto* v = j.find("memory_duration")) {
        if (!try_get_f32(v, ai.memory_duration_sec) || ai.memory_duration_sec < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.memory_duration"));
    }
    if (const auto* v = j.find("los_mask")) {
        if (!try_get_u32(v, ai.los_collision_mask)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.los_mask"));
    }
    if (const auto* v = j.find("team")) {
        if (!try_get_u32(v, ai.team_id)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.team"));
    }
    if (const auto* v = j.find("patrol_a")) {
        if (!try_get_float3(v, ai.patrol_a)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.patrol_a"));
        ai.has_patrol = true;
    }
    if (const auto* v = j.find("patrol_b")) {
        if (!try_get_float3(v, ai.patrol_b)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.patrol_b"));
        ai.has_patrol = true;
    }
    if (const auto* v = j.find("has_patrol")) {
        if (!try_get_bool(v, ai.has_patrol)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.has_patrol"));
    }
    if (const auto* v = j.find("enabled")) {
        if (!try_get_bool(v, ai.enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ai_agent.enabled"));
    }
    return {};
}

Status parse_nav_obstacle_patch(scene::SceneNavObstacle& no, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "nav_obstacle must be an object"));
    if (const auto* v = j.find("shape")) {
        std::string s;
        if (!try_get_str(v, s)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_obstacle.shape"));
        if (s == "box") no.shape = 0u;
        else if (s == "cylinder") no.shape = 1u;
        else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_obstacle.shape (expected box|cylinder): " + s));
    }
    if (const auto* v = j.find("half_extents")) {
        if (!try_get_float3(v, no.half_extents) || no.half_extents.x <= 0.0f || no.half_extents.y <= 0.0f || no.half_extents.z <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_obstacle.half_extents"));
        }
    }
    if (const auto* v = j.find("radius")) {
        if (!try_get_f32(v, no.radius) || no.radius <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_obstacle.radius"));
    }
    if (const auto* v = j.find("height")) {
        if (!try_get_f32(v, no.height) || no.height <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_obstacle.height"));
    }
    if (const auto* v = j.find("carve")) {
        if (!try_get_bool(v, no.carve)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid nav_obstacle.carve"));
    }
    return {};
}

Status parse_particle_emitter_patch(scene::SceneParticleEmitter& pe, const JsonValue& j) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "particle_emitter must be an object"));
    if (const auto* v = j.find("seed")) { if (!try_get_u32(v, pe.seed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.seed")); }
    if (const auto* v = j.find("max_particles")) { if (!try_get_u32(v, pe.max_particles) || pe.max_particles == 0u || pe.max_particles > 16384u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.max_particles")); }
    if (const auto* v = j.find("spawn_rate")) { if (!try_get_f32(v, pe.spawn_rate) || pe.spawn_rate < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.spawn_rate")); }
    if (const auto* v = j.find("burst_count")) { if (!try_get_u32(v, pe.burst_count)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.burst_count")); }
    if (const auto* v = j.find("burst_interval")) { if (!try_get_f32(v, pe.burst_interval) || pe.burst_interval < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.burst_interval")); }
    if (const auto* v = j.find("lifetime_min")) { if (!try_get_f32(v, pe.lifetime_min) || pe.lifetime_min <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.lifetime_min")); }
    if (const auto* v = j.find("lifetime_max")) { if (!try_get_f32(v, pe.lifetime_max) || pe.lifetime_max <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.lifetime_max")); }
    if (const auto* v = j.find("shape")) {
        std::string s;
        if (!try_get_str(v, s)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.shape"));
        if (s == "point") pe.shape = 0u;
        else if (s == "sphere") pe.shape = 1u;
        else if (s == "cone") pe.shape = 2u;
        else if (s == "box") pe.shape = 3u;
        else if (s == "circle") pe.shape = 4u;
        else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.shape: " + s));
    }
    if (const auto* v = j.find("shape_radius")) { if (!try_get_f32(v, pe.shape_radius) || pe.shape_radius < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.shape_radius")); }
    if (const auto* v = j.find("cone_angle_deg")) { if (!try_get_f32(v, pe.cone_angle_deg)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.cone_angle_deg")); }
    if (const auto* v = j.find("box_extents")) { if (!try_get_float3(v, pe.box_extents)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.box_extents")); }
    if (const auto* v = j.find("emit_direction")) { if (!try_get_float3(v, pe.emit_direction)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.emit_direction")); }
    if (const auto* v = j.find("speed_min")) { if (!try_get_f32(v, pe.speed_min) || pe.speed_min < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.speed_min")); }
    if (const auto* v = j.find("speed_max")) { if (!try_get_f32(v, pe.speed_max) || pe.speed_max < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.speed_max")); }
    if (const auto* v = j.find("spread_deg")) { if (!try_get_f32(v, pe.spread_deg)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.spread_deg")); }
    if (const auto* v = j.find("gravity_scale")) { if (!try_get_f32(v, pe.gravity_scale)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.gravity_scale")); }
    if (const auto* v = j.find("drag")) { if (!try_get_f32(v, pe.drag) || pe.drag < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.drag")); }
    if (const auto* v = j.find("angular_vel_min")) { if (!try_get_f32(v, pe.angular_vel_min)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.angular_vel_min")); }
    if (const auto* v = j.find("angular_vel_max")) { if (!try_get_f32(v, pe.angular_vel_max)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.angular_vel_max")); }
    if (const auto* v = j.find("space")) {
        std::string s;
        if (!try_get_str(v, s)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.space"));
        if (s == "world") pe.space = 0u;
        else if (s == "local") pe.space = 1u;
        else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.space: " + s));
    }
    if (const auto* v = j.find("blend_mode")) {
        std::string s;
        if (!try_get_str(v, s)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.blend_mode"));
        if (s == "additive") pe.blend_mode = 0u;
        else if (s == "alpha" || s == "alpha_blend") pe.blend_mode = 1u;
        else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.blend_mode: " + s));
    }
    if (const auto* v = j.find("soft_fade_dist")) { if (!try_get_f32(v, pe.soft_fade_dist) || pe.soft_fade_dist < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.soft_fade_dist")); }
    if (const auto* v = j.find("color_curve")) {
        if (!v->is_array() || v->array_val.empty() || v->array_val.size() > 4u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.color_curve"));
        }
        pe.color_key_count = static_cast<uint32_t>(v->array_val.size());
        for (size_t i = 0u; i < v->array_val.size(); ++i) {
            if (!try_get_float4(&v->array_val[i], pe.color_keys[i])) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.color_curve element"));
            }
            pe.color_times[i] = (pe.color_key_count > 1u)
                ? (static_cast<float>(i) / static_cast<float>(pe.color_key_count - 1u))
                : 0.0f;
        }
    }
    if (const auto* v = j.find("size_curve")) {
        if (!v->is_array() || v->array_val.empty() || v->array_val.size() > 4u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.size_curve"));
        }
        pe.size_key_count = static_cast<uint32_t>(v->array_val.size());
        for (size_t i = 0u; i < v->array_val.size(); ++i) {
            if (!try_get_f32(&v->array_val[i], pe.size_keys[i]) || pe.size_keys[i] < 0.0f) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.size_curve element"));
            }
            pe.size_times[i] = (pe.size_key_count > 1u)
                ? (static_cast<float>(i) / static_cast<float>(pe.size_key_count - 1u))
                : 0.0f;
        }
    }
    if (const auto* v = j.find("sub_emitter_trigger")) {
        std::string s;
        if (!try_get_str(v, s)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.sub_emitter_trigger"));
        if (s == "none") pe.sub_emitter_trigger = 0u;
        else if (s == "on_death") pe.sub_emitter_trigger = 1u;
        else if (s == "on_birth") pe.sub_emitter_trigger = 2u;
        else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.sub_emitter_trigger: " + s));
    }
    if (const auto* v = j.find("sub_emitter_count")) { if (!try_get_u32(v, pe.sub_emitter_count)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.sub_emitter_count")); }
    if (const auto* v = j.find("sub_emitter_target")) { if (!try_get_str(v, pe.sub_emitter_target)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.sub_emitter_target")); }
    if (const auto* v = j.find("ribbon_enabled")) { if (!try_get_bool(v, pe.ribbon_enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_enabled")); }
    if (const auto* v = j.find("ribbon_max_points")) { if (!try_get_u32(v, pe.ribbon_max_points) || pe.ribbon_max_points < 2u || pe.ribbon_max_points > 256u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_max_points")); }
    if (const auto* v = j.find("ribbon_lifetime")) { if (!try_get_f32(v, pe.ribbon_lifetime) || pe.ribbon_lifetime <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_lifetime")); }
    if (const auto* v = j.find("ribbon_min_dist")) { if (!try_get_f32(v, pe.ribbon_min_dist) || pe.ribbon_min_dist <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_min_dist")); }
    if (const auto* v = j.find("ribbon_width_start")) { if (!try_get_f32(v, pe.ribbon_width_start) || pe.ribbon_width_start < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_width_start")); }
    if (const auto* v = j.find("ribbon_width_end")) { if (!try_get_f32(v, pe.ribbon_width_end) || pe.ribbon_width_end < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_width_end")); }
    if (const auto* v = j.find("ribbon_color_start")) { if (!try_get_float4(v, pe.ribbon_color_start)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_color_start")); }
    if (const auto* v = j.find("ribbon_color_end")) { if (!try_get_float4(v, pe.ribbon_color_end)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.ribbon_color_end")); }
    if (const auto* v = j.find("texture_uri")) { if (!try_get_str(v, pe.texture_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.texture_uri")); }
    if (const auto* v = j.find("vfx_uri")) { if (!try_get_str(v, pe.vfx_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.vfx_uri")); }
    if (const auto* v = j.find("looping")) { if (!try_get_bool(v, pe.looping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.looping")); }
    if (const auto* v = j.find("enabled")) { if (!try_get_bool(v, pe.enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.enabled")); }
    if (const auto* v = j.find("use_gpu_compute")) { if (!try_get_bool(v, pe.use_gpu_compute)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid particle_emitter.use_gpu_compute")); }
    return {};
}

Status parse_terrain_patch(scene::SceneTerrain& tr, const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "terrain patch must be an object"));
    }
    for (const auto& [k, val] : j.object_val) {
        const JsonValue* v = &val;
        if (k == "heightmap_uri") {
            if (!try_get_str(v, tr.heightmap_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.heightmap_uri"));
        } else if (k == "width") {
            if (!try_get_u32(v, tr.width) || tr.width < 2u || tr.width > 4096u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.width"));
        } else if (k == "depth") {
            if (!try_get_u32(v, tr.depth) || tr.depth < 2u || tr.depth > 4096u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.depth"));
        } else if (k == "world_size_x") {
            if (!try_get_f32(v, tr.world_size_x) || tr.world_size_x <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.world_size_x"));
        } else if (k == "world_size_z") {
            if (!try_get_f32(v, tr.world_size_z) || tr.world_size_z <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.world_size_z"));
        } else if (k == "height_scale") {
            if (!try_get_f32(v, tr.height_scale) || tr.height_scale <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.height_scale"));
        } else if (k == "procedural_seed") {
            if (!try_get_u32(v, tr.procedural_seed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.procedural_seed"));
        } else if (k == "procedural_octaves") {
            if (!try_get_u32(v, tr.procedural_octaves) || tr.procedural_octaves < 1u || tr.procedural_octaves > 10u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.procedural_octaves"));
        } else if (k == "procedural_frequency") {
            if (!try_get_f32(v, tr.procedural_frequency) || tr.procedural_frequency <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.procedural_frequency"));
        } else if (k == "procedural_lacunarity") {
            if (!try_get_f32(v, tr.procedural_lacunarity) || tr.procedural_lacunarity <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.procedural_lacunarity"));
        } else if (k == "procedural_gain") {
            if (!try_get_f32(v, tr.procedural_gain) || tr.procedural_gain < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.procedural_gain"));
        } else if (k == "procedural_ridge") {
            if (!try_get_f32(v, tr.procedural_ridge) || tr.procedural_ridge < 0.0f || tr.procedural_ridge > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.procedural_ridge"));
        } else if (k == "flat_center_radius") {
            if (!try_get_f32(v, tr.flat_center_radius) || tr.flat_center_radius < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.flat_center_radius"));
        } else if (k == "flat_center_blend") {
            if (!try_get_f32(v, tr.flat_center_blend) || tr.flat_center_blend < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.flat_center_blend"));
        } else if (k == "flat_center_height") {
            if (!try_get_f32(v, tr.flat_center_height)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.flat_center_height"));
        } else if (k == "flat_center_xz") {
            if (!try_get_float2(v, tr.flat_center_xz)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.flat_center_xz"));
        } else if (k == "rock_slope_deg") {
            if (!try_get_f32(v, tr.rock_slope_deg) || tr.rock_slope_deg <= 0.0f || tr.rock_slope_deg >= 90.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.rock_slope_deg"));
        } else if (k == "snow_height_frac") {
            if (!try_get_f32(v, tr.snow_height_frac) || tr.snow_height_frac < 0.0f || tr.snow_height_frac > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.snow_height_frac"));
        } else if (k == "dirt_height_frac") {
            if (!try_get_f32(v, tr.dirt_height_frac) || tr.dirt_height_frac < 0.0f || tr.dirt_height_frac > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.dirt_height_frac"));
        } else if (k == "layer_albedo") {
            if (!v->is_array() || v->array_val.size() > 4u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_albedo"));
            for (size_t li = 0u; li < v->array_val.size(); ++li) {
                if (!try_get_float3(&v->array_val[li], tr.layer_albedo[li])) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_albedo entry"));
            }
        } else if (k == "layer_roughness") {
            if (!v->is_array() || v->array_val.size() > 4u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_roughness"));
            for (size_t li = 0u; li < v->array_val.size(); ++li) {
                if (!try_get_f32(&v->array_val[li], tr.layer_roughness[li]) || tr.layer_roughness[li] < 0.0f || tr.layer_roughness[li] > 1.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_roughness entry"));
                }
            }
        } else if (k == "layer_metallic") {
            if (!v->is_array() || v->array_val.size() > 4u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_metallic"));
            for (size_t li = 0u; li < v->array_val.size(); ++li) {
                if (!try_get_f32(&v->array_val[li], tr.layer_metallic[li]) || tr.layer_metallic[li] < 0.0f || tr.layer_metallic[li] > 1.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_metallic entry"));
                }
            }
        } else if (k == "layer_tiling") {
            if (!v->is_array() || v->array_val.size() > 4u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_tiling"));
            for (size_t li = 0u; li < v->array_val.size(); ++li) {
                if (!try_get_f32(&v->array_val[li], tr.layer_tiling[li]) || tr.layer_tiling[li] <= 0.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_tiling entry"));
                }
            }
        } else if (k == "layer_albedo_uri") {
            if (!v->is_array() || v->array_val.size() > 4u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_albedo_uri"));
            for (size_t li = 0u; li < v->array_val.size(); ++li) {
                if (!try_get_str(&v->array_val[li], tr.layer_albedo_uri[li])) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.layer_albedo_uri entry"));
                }
            }
        } else if (k == "lod_max_depth") {
            if (!try_get_u32(v, tr.lod_max_depth) || tr.lod_max_depth < 1u || tr.lod_max_depth > 6u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.lod_max_depth"));
        } else if (k == "leaf_grid_cells") {
            if (!try_get_u32(v, tr.leaf_grid_cells) || tr.leaf_grid_cells < 4u || tr.leaf_grid_cells > 256u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.leaf_grid_cells"));
        } else if (k == "lod_distance_scale") {
            if (!try_get_f32(v, tr.lod_distance_scale) || tr.lod_distance_scale <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.lod_distance_scale"));
        } else if (k == "geometric_error_threshold") {
            if (!try_get_f32(v, tr.geometric_error_threshold) || tr.geometric_error_threshold < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.geometric_error_threshold"));
        } else if (k == "skirt_depth") {
            if (!try_get_f32(v, tr.skirt_depth) || tr.skirt_depth < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.skirt_depth"));
        } else if (k == "visible") {
            if (!try_get_bool(v, tr.visible)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.visible"));
        } else if (k == "cast_shadows") {
            if (!try_get_bool(v, tr.cast_shadows)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.cast_shadows"));
        } else if (k == "enable_collider") {
            if (!try_get_bool(v, tr.enable_collider)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid terrain.enable_collider"));
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown terrain field: " + k));
        }
    }
    return {};
}

Status parse_foliage_layer_patch(scene::SceneFoliageLayer& l, const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "foliage layer patch must be an object"));
    }
    for (const auto& [k, val] : j.object_val) {
        const JsonValue* v = &val;
        if (k == "name") {
            if (!try_get_str(v, l.name)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.name"));
        } else if (k == "mesh" || k == "mesh_uri") {
            if (!try_get_str(v, l.mesh) || l.mesh.empty()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.mesh"));
        } else if (k == "albedo_tex") {
            if (!try_get_str(v, l.albedo_tex)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.albedo_tex"));
        } else if (k == "albedo") {
            if (!try_get_float4(v, l.albedo)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.albedo"));
        } else if (k == "roughness") {
            if (!try_get_f32(v, l.roughness) || l.roughness < 0.0f || l.roughness > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.roughness"));
        } else if (k == "metallic") {
            if (!try_get_f32(v, l.metallic) || l.metallic < 0.0f || l.metallic > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.metallic"));
        } else if (k == "alpha_cutoff") {
            if (!try_get_f32(v, l.alpha_cutoff) || l.alpha_cutoff < 0.0f || l.alpha_cutoff > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.alpha_cutoff"));
        } else if (k == "placement_mode") {
            std::string pm;
            if (!try_get_str(v, pm)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.placement_mode"));
            if (pm == "poisson_disk" || pm == "poisson") l.placement_mode = 0u;
            else if (pm == "jittered_grid" || pm == "grid") l.placement_mode = 1u;
            else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown foliage.layer.placement_mode"));
        } else if (k == "min_spacing" || k == "min_spacing_m") {
            if (!try_get_f32(v, l.min_spacing) || l.min_spacing <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.min_spacing"));
        } else if (k == "density_scale") {
            if (!try_get_f32(v, l.density_scale) || l.density_scale <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.density_scale"));
        } else if (k == "min_height") {
            if (!try_get_f32(v, l.min_height)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.min_height"));
        } else if (k == "max_height") {
            if (!try_get_f32(v, l.max_height)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.max_height"));
        } else if (k == "max_slope_deg") {
            if (!try_get_f32(v, l.max_slope_deg) || l.max_slope_deg < 0.0f || l.max_slope_deg > 90.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.max_slope_deg"));
        } else if (k == "splat_layer" || k == "splat_layer_index") {
            if (!v->is_number() || !std::isfinite(v->number_val) || v->number_val < -1.0 || v->number_val > 3.0) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.splat_layer"));
            }
            l.splat_layer = static_cast<int32_t>(std::lround(v->number_val));
        } else if (k == "min_splat_weight") {
            if (!try_get_f32(v, l.min_splat_weight) || l.min_splat_weight < 0.0f || l.min_splat_weight > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.min_splat_weight"));
        } else if (k == "min_scale") {
            if (!try_get_f32(v, l.min_scale) || l.min_scale <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.min_scale"));
        } else if (k == "max_scale") {
            if (!try_get_f32(v, l.max_scale) || l.max_scale <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.max_scale"));
        } else if (k == "align_to_normal" || k == "align_to_normal_weight") {
            if (!try_get_f32(v, l.align_to_normal) || l.align_to_normal < 0.0f || l.align_to_normal > 1.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.align_to_normal"));
        } else if (k == "wind_strength") {
            if (!try_get_f32(v, l.wind_strength) || l.wind_strength < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.wind_strength"));
        } else if (k == "wind_frequency") {
            if (!try_get_f32(v, l.wind_frequency) || l.wind_frequency < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.wind_frequency"));
        } else if (k == "cull_distance" || k == "cull_distance_m") {
            if (!try_get_f32(v, l.cull_distance) || l.cull_distance <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.cull_distance"));
        } else if (k == "seed") {
            if (!try_get_u32(v, l.seed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.seed"));
        } else if (k == "max_instances") {
            if (!try_get_u32(v, l.max_instances) || l.max_instances == 0u || l.max_instances > 262144u) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.max_instances"));
            }
        } else if (k == "cast_shadows") {
            if (!try_get_bool(v, l.cast_shadows)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.cast_shadows"));
        } else if (k == "double_sided") {
            if (!try_get_bool(v, l.double_sided)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.double_sided"));
        } else if (k == "visible") {
            if (!try_get_bool(v, l.visible)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.visible"));
        } else if (k == "exclusion_boxes") {
            if (!v->is_array()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.exclusion_boxes"));
            l.exclusion_boxes.clear();
            for (const JsonValue& bj : v->array_val) {
                if (!bj.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage exclusion_box"));
                scene::SceneFoliageExclusionBox box{};
                if (const auto* mv = bj.find("min")) {
                    if (!try_get_float3(mv, box.min)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage exclusion_box.min"));
                }
                if (const auto* mv = bj.find("max")) {
                    if (!try_get_float3(mv, box.max)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage exclusion_box.max"));
                }
                l.exclusion_boxes.push_back(box);
            }
        } else if (k == "density_map_width") {
            if (!try_get_u32(v, l.density_map_width) || l.density_map_width > 4096u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.density_map_width"));
        } else if (k == "density_map_height") {
            if (!try_get_u32(v, l.density_map_height) || l.density_map_height > 4096u) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.density_map_height"));
        } else if (k == "density_map_values") {
            if (!v->is_array()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layer.density_map_values"));
            l.density_map_values.clear();
            l.density_map_values.reserve(v->array_val.size());
            for (const JsonValue& dv : v->array_val) {
                float f = 0.0f;
                if (!try_get_f32(&dv, f)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage density_map value"));
                l.density_map_values.push_back(f);
            }
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown foliage layer field: " + k));
        }
    }
    return {};
}

Status parse_foliage_patch(scene::SceneFoliage& fl, const JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "foliage patch must be an object"));
    }
    for (const auto& [k, val] : j.object_val) {
        const JsonValue* v = &val;
        if (k == "foliage_uri" || k == "uri") {
            if (!try_get_str(v, fl.foliage_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.foliage_uri"));
        } else if (k == "terrain_entity" || k == "terrain") {
            if (!try_get_str(v, fl.terrain_entity)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.terrain_entity"));
        } else if (k == "visible") {
            if (!try_get_bool(v, fl.visible)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.visible"));
        } else if (k == "cast_shadows") {
            if (!try_get_bool(v, fl.cast_shadows)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.cast_shadows"));
        } else if (k == "global_wind_strength" || k == "wind_scale") {
            if (!try_get_f32(v, fl.global_wind_strength) || fl.global_wind_strength < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.global_wind_strength"));
        } else if (k == "global_cull_scale" || k == "cull_scale") {
            if (!try_get_f32(v, fl.global_cull_scale) || fl.global_cull_scale <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.global_cull_scale"));
        } else if (k == "layers") {
            if (!v->is_array()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid foliage.layers"));
            fl.layers.clear();
            for (const JsonValue& lj : v->array_val) {
                scene::SceneFoliageLayer l{};
                if (auto st = parse_foliage_layer_patch(l, lj); !st) return st;
                fl.layers.push_back(std::move(l));
            }
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown foliage field: " + k));
        }
    }
    return {};
}

bool is_valid_ui_widget_kind(std::string_view kind) noexcept {
    return kind == "panel" ||
           kind == "label" ||
           kind == "button" ||
           kind == "slider" ||
           kind == "toggle" ||
           kind == "progress_bar" ||
           kind == "image" ||
           kind == "nineslice";
}

Status parse_ui_spec(const JsonValue& j, UiWidgetSpec& out) {
    if (!j.is_object()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "UI op requires an object"));
    if (const auto* kv = j.find("kind")) {
        if (!try_get_str(kv, out.kind) || !is_valid_ui_widget_kind(out.kind)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid UI 'kind' (expected panel|label|button|slider|toggle|progress_bar|image|nineslice)"));
        }
    } else {
        out.kind = "panel";
    }
    if (!try_get_str(j.find("name"), out.name) || out.name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "add_ui requires non-empty 'name'"));
    }
    if (const auto* v = j.find("parent")) {
        if (!try_get_str(v, out.parent)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'parent'"));
    }
    if (const auto* v = j.find("text")) {
        if (!try_get_str(v, out.text)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'text'"));
    }
    if (const auto* v = j.find("texture_uri")) {
        if (!try_get_str(v, out.texture_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'texture_uri'"));
    }
    if (const auto* v = j.find("pos")) {
        if (!try_get_float2(v, out.pos)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'pos'"));
    }
    if (const auto* v = j.find("size")) {
        if (!try_get_float2(v, out.size)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'size'"));
    }
    if (const auto* v = j.find("anchor_min")) {
        if (!try_get_float2(v, out.anchor_min)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'anchor_min'"));
    }
    if (const auto* v = j.find("anchor_max")) {
        if (!try_get_float2(v, out.anchor_max)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'anchor_max'"));
    }
    if (const auto* v = j.find("pivot")) {
        if (!try_get_float2(v, out.pivot)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'pivot'"));
    }
    if (const auto* v = j.find("color")) {
        if (!try_get_float4(v, out.color)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'color'"));
    }
    if (const auto* v = j.find("font_size")) {
        if (!try_get_f32(v, out.font_size) || out.font_size <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'font_size'"));
        }
    }
    if (const auto* v = j.find("value")) {
        if (!try_get_f32(v, out.value)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'value'"));
    }
    if (const auto* v = j.find("min_value")) {
        if (!try_get_f32(v, out.min_value)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'min_value'"));
    }
    if (const auto* v = j.find("max_value")) {
        if (!try_get_f32(v, out.max_value)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'max_value'"));
    }
    if (const auto* v = j.find("checked")) {
        if (!try_get_bool(v, out.checked)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'checked'"));
    }
    if (const auto* v = j.find("visible")) {
        if (!try_get_bool(v, out.visible)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'visible'"));
    }
    if (const auto* v = j.find("z_order")) {
        if (!try_get_i32(v, out.z_order)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI 'z_order'"));
    }
    return {};
}

scene::SceneEntity* find_entity_mut(scene::SceneDocument& doc,
                                    const std::string& name,
                                    const std::string& id_str) {
    if (!id_str.empty()) {
        if (auto parsed = scene::EntityId::parse(id_str)) {
            for (auto& e : doc.entities) {
                if (e.id == *parsed) return &e;
            }
        }
    }
    if (!name.empty()) {
        for (auto& e : doc.entities) {
            if (e.name == name) return &e;
        }
    }
    return nullptr;
}

bool has_entity_or_prefab_name(const scene::SceneDocument& doc, std::string_view name) {
    for (const auto& e : doc.entities) {
        if (e.name == name) return true;
    }
    for (const auto& pi : doc.prefab_instances) {
        if (pi.name == name) return true;
    }
    return false;
}

Status apply_single_field_set(scene::SceneDocument& doc,
                              scene::SceneEntity& e,
                              std::string_view field,
                              const JsonValue& val) {
    if (field == "pos" || field == "position") {
        if (!try_get_float3(&val, e.pos)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'pos' vec3"));
        return {};
    }
    if (field == "rot" || field == "rotation") {
        if (!try_get_float3(&val, e.rot)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'rot' vec3"));
        return {};
    }
    if (field == "scale") {
        if (!try_get_float3(&val, e.scale)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'scale' vec3"));
        return {};
    }
    if (field == "mesh") {
        if (!try_get_str(&val, e.mesh)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'mesh' string"));
        return {};
    }
    if (field == "material_graph") {
        if (!try_get_str(&val, e.material_graph_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'material_graph' string"));
        return {};
    }
    if (field == "visible") {
        if (!try_get_bool(&val, e.visible)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'visible' bool"));
        return {};
    }
    if (field == "parent") {
        std::string np;
        if (!try_get_str(&val, np)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'parent' string"));
        if (!np.empty() && editor::would_create_hierarchy_cycle(doc, e.name, np)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Reparent would create a cycle"));
        }
        e.parent = std::move(np);
        return {};
    }
    if (field == "name") {
        std::string nn;
        if (!try_get_str(&val, nn) || nn.empty()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'name'"));
        if (nn != e.name && has_entity_or_prefab_name(doc, nn)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity name already exists: " + nn));
        }
        const std::string old_name = e.name;
        e.name = nn;
        for (auto& other : doc.entities) {
            if (other.parent == old_name) other.parent = nn;
        }
        for (auto& pi : doc.prefab_instances) {
            if (pi.parent == old_name) pi.parent = nn;
        }
        return {};
    }
    if (field == "material") {
        if (!e.material) e.material = scene::SceneMaterial{};
        return parse_material_patch(*e.material, val);
    }
    if (field == "physics") {
        if (!e.physics) e.physics = scene::ScenePhysics{};
        return parse_physics_patch(*e.physics, val);
    }
    if (field == "character_controller") {
        if (!e.character_controller) e.character_controller = scene::SceneCharacterController{};
        return parse_cc_patch(*e.character_controller, val);
    }
    if (field == "nav_agent") {
        if (!e.nav_agent) e.nav_agent = scene::SceneNavAgent{};
        return parse_nav_agent_patch(*e.nav_agent, val);
    }
    if (field == "ai_agent") {
        if (!e.ai_agent) e.ai_agent = scene::SceneAiAgent{};
        return parse_ai_agent_patch(*e.ai_agent, val);
    }
    if (field == "nav_obstacle") {
        if (!e.nav_obstacle) e.nav_obstacle = scene::SceneNavObstacle{};
        return parse_nav_obstacle_patch(*e.nav_obstacle, val);
    }
    if (field == "particle_emitter") {
        if (!e.particle_emitter) e.particle_emitter = scene::SceneParticleEmitter{};
        return parse_particle_emitter_patch(*e.particle_emitter, val);
    }
    if (field == "terrain") {
        if (!e.terrain) e.terrain = scene::SceneTerrain{};
        return parse_terrain_patch(*e.terrain, val);
    }
    if (field == "foliage") {
        if (!e.foliage) e.foliage = scene::SceneFoliage{};
        return parse_foliage_patch(*e.foliage, val);
    }
    if (field.starts_with("material.")) {
        if (!e.material) e.material = scene::SceneMaterial{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(9), val);
        return parse_material_patch(*e.material, wrap);
    }
    if (field.starts_with("physics.")) {
        if (!e.physics) e.physics = scene::ScenePhysics{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(8), val);
        return parse_physics_patch(*e.physics, wrap);
    }
    if (field.starts_with("character_controller.")) {
        if (!e.character_controller) e.character_controller = scene::SceneCharacterController{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(21), val);
        return parse_cc_patch(*e.character_controller, wrap);
    }
    if (field.starts_with("nav_agent.")) {
        if (!e.nav_agent) e.nav_agent = scene::SceneNavAgent{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(10), val);
        return parse_nav_agent_patch(*e.nav_agent, wrap);
    }
    if (field.starts_with("ai_agent.")) {
        if (!e.ai_agent) e.ai_agent = scene::SceneAiAgent{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(9), val);
        return parse_ai_agent_patch(*e.ai_agent, wrap);
    }
    if (field.starts_with("nav_obstacle.")) {
        if (!e.nav_obstacle) e.nav_obstacle = scene::SceneNavObstacle{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(13), val);
        return parse_nav_obstacle_patch(*e.nav_obstacle, wrap);
    }
    if (field.starts_with("particle_emitter.")) {
        if (!e.particle_emitter) e.particle_emitter = scene::SceneParticleEmitter{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(17), val);
        return parse_particle_emitter_patch(*e.particle_emitter, wrap);
    }
    if (field.starts_with("terrain.")) {
        if (!e.terrain) e.terrain = scene::SceneTerrain{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(8), val);
        return parse_terrain_patch(*e.terrain, wrap);
    }
    if (field.starts_with("foliage.")) {
        if (!e.foliage) e.foliage = scene::SceneFoliage{};
        JsonValue wrap = JsonValue::make_object();
        wrap.set(field.substr(8), val);
        return parse_foliage_patch(*e.foliage, wrap);
    }
    if (field.starts_with("skeleton.")) {
        if (!e.skeleton) e.skeleton = scene::SceneSkeleton{};
        const std::string_view sub = field.substr(9);
        if (sub == "uri") {
            if (!try_get_str(&val, e.skeleton->uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.uri"));
            return {};
        }
        if (sub == "anim_graph") {
            if (!try_get_str(&val, e.skeleton->anim_graph_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.anim_graph"));
            return {};
        }
        if (sub == "clip") {
            if (!try_get_u32(&val, e.skeleton->clip)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.clip"));
            return {};
        }
        if (sub == "speed") {
            if (!try_get_f32(&val, e.skeleton->speed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.speed"));
            return {};
        }
        if (sub == "playing") {
            if (!try_get_bool(&val, e.skeleton->playing)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.playing"));
            return {};
        }
        if (sub == "looping") {
            if (!try_get_bool(&val, e.skeleton->looping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.looping"));
            return {};
        }
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unsupported skeleton field: " + std::string(field)));
    }
    // Generic reflected component property path: "<ComponentName>.<property_name>"
    if (const size_t dot = field.find('.'); dot != std::string_view::npos && dot > 0u && dot + 1u < field.size()) {
        const std::string_view comp_name = field.substr(0u, dot);
        const std::string_view prop_name = field.substr(dot + 1u);
        if (auto desc = ecs::TypeRegistry::instance().find_by_name(comp_name)) {
            return scene::set_entity_reflected_property(
                e, desc->name, prop_name, val, ecs::RangePolicy::Reject);
        }
    }
    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Unsupported set field: " + std::string(field)));
}

bool entity_has_component(const scene::SceneEntity& e, std::string_view comp) noexcept {
    if (comp == "mesh") return !e.mesh.empty();
    if (comp == "material_graph") return !e.material_graph_uri.empty();
    if (comp == "material") return e.material.has_value();
    if (comp == "physics") return e.physics.has_value();
    if (comp == "character_controller") return e.character_controller.has_value();
    if (comp == "nav_agent") return e.nav_agent.has_value();
    if (comp == "ai_agent") return e.ai_agent.has_value();
    if (comp == "nav_obstacle") return e.nav_obstacle.has_value();
    if (comp == "particle_emitter") return e.particle_emitter.has_value();
    if (comp == "terrain") return e.terrain.has_value();
    if (comp == "foliage") return e.foliage.has_value();
    if (comp == "skeleton") return e.skeleton.has_value();
    if (comp == "anim_graph") return e.skeleton.has_value() && !e.skeleton->anim_graph_uri.empty();
    if (comp == "audio") return e.audio.has_value();
    if (comp == "script") return e.script.has_value();
    if (comp == "network") return e.network.has_value();
    if (comp == "cloth") return e.cloth.has_value();
    if (comp == "hair") return e.hair.has_value();
    if (comp == "atmosphere") return e.atmosphere.has_value();
    if (comp == "volumetric_clouds") return e.volumetric_clouds.has_value();
    if (e.find_custom_component(comp) != nullptr) return true;
    return scene::entity_has_reflected_component(e, comp);
}

JsonValue entity_component_names_json(const scene::SceneEntity& e) {
    JsonValue arr = JsonValue::make_array();
    arr.push_back("transform");
    if (!e.mesh.empty()) arr.push_back("mesh");
    if (!e.material_graph_uri.empty()) arr.push_back("material_graph");
    if (e.material) arr.push_back("material");
    if (e.physics) arr.push_back("physics");
    if (e.character_controller) arr.push_back("character_controller");
    if (e.nav_agent) arr.push_back("nav_agent");
    if (e.ai_agent) arr.push_back("ai_agent");
    if (e.nav_obstacle) arr.push_back("nav_obstacle");
    if (e.particle_emitter) arr.push_back("particle_emitter");
    if (e.terrain) arr.push_back("terrain");
    if (e.foliage) arr.push_back("foliage");
    if (e.skeleton) {
        arr.push_back("skeleton");
        if (!e.skeleton->anim_graph_uri.empty()) arr.push_back("anim_graph");
    }
    if (e.audio) arr.push_back("audio");
    if (e.script) arr.push_back("script");
    if (e.network) arr.push_back("network");
    if (e.cloth) arr.push_back("cloth");
    if (e.hair) arr.push_back("hair");
    if (e.atmosphere) arr.push_back("atmosphere");
    if (e.volumetric_clouds) arr.push_back("volumetric_clouds");
    for (const auto& [cname, _] : e.custom_components) {
        arr.push_back(cname);
    }
    return arr;
}

Result<physics::ColliderShape> parse_query_shape(const JsonValue& j) {
    std::string shape_s = "sphere";
    if (const auto* sv = j.find("shape")) {
        if (!try_get_str(sv, shape_s)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid query 'shape'"));
        }
    }
    ecs::ShapeType st = ecs::ShapeType::Sphere;
    if (!parse_shape_type(shape_s, st)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown shape: " + shape_s));
    }
    if (st == ecs::ShapeType::Sphere) {
        float r = 0.5f;
        if (const auto* rv = j.find("radius")) {
            if (!try_get_f32(rv, r) || r <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid sphere radius"));
        }
        return physics::ColliderShape::sphere(r);
    }
    if (st == ecs::ShapeType::Box) {
        Float3 he{0.5f, 0.5f, 0.5f};
        if (const auto* hv = j.find("half_extents")) {
            if (!try_get_float3(hv, he) || he.x <= 0.0f || he.y <= 0.0f || he.z <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid box half_extents"));
            }
        }
        return physics::ColliderShape::box(Vec3(he));
    }
    if (st == ecs::ShapeType::Capsule) {
        float r = 0.35f;
        float hh = 0.55f;
        if (const auto* rv = j.find("radius")) {
            if (!try_get_f32(rv, r) || r <= 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid capsule radius"));
        }
        if (const auto* hv = j.find("half_height")) {
            if (!try_get_f32(hv, hh) || hh < 0.0f) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid capsule half_height"));
        }
        return physics::ColliderShape::capsule(r, hh);
    }
    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Plane shape is not supported as moving query shape"));
}

physics::QueryFilter parse_query_filter(const JsonValue& j) {
    physics::QueryFilter f{};
    if (const auto* v = j.find("layer_mask")) (void)try_get_u32(v, f.layer_mask);
    if (const auto* v = j.find("query_layer")) (void)try_get_u32(v, f.query_layer);
    if (const auto* v = j.find("include_triggers")) (void)try_get_bool(v, f.include_triggers);
    if (const auto* v = j.find("ignore_static")) (void)try_get_bool(v, f.ignore_static);
    if (const auto* v = j.find("ignore_dynamic")) (void)try_get_bool(v, f.ignore_dynamic);
    if (const auto* v = j.find("ignore_kinematic")) (void)try_get_bool(v, f.ignore_kinematic);
    return f;
}

// Session-level atomic command syncing BOTH SceneDocument (with its exact dep-verification policy)
// and UI widget specs on execute / undo / redo.
class SessionPatchCommand final : public editor::IEditorCommand {
public:
    SessionPatchCommand(scene::SceneDocument before_doc,
                        scene::SceneDocument after_doc,
                        std::vector<UiWidgetSpec> before_ui,
                        std::vector<UiWidgetSpec> after_ui,
                        bool before_verify_deps,
                        bool after_verify_deps,
                        std::function<Status(const scene::SceneDocument&, bool)> commit_doc_cb,
                        std::function<void(const std::vector<UiWidgetSpec>&)> apply_ui_cb,
                        std::string action_label)
        : doc_cmd_(std::move(before_doc), std::move(after_doc), std::move(action_label)),
          before_ui_(std::move(before_ui)),
          after_ui_(std::move(after_ui)),
          before_verify_deps_(before_verify_deps),
          after_verify_deps_(after_verify_deps),
          commit_doc_cb_(std::move(commit_doc_cb)),
          apply_ui_cb_(std::move(apply_ui_cb)) {}

    Status execute(editor::EditorCommandContext& ctx) override {
        if (commit_doc_cb_) {
            if (auto st = commit_doc_cb_(doc_cmd_.after_doc(), after_verify_deps_); !st) return st;
        } else {
            if (auto st = doc_cmd_.execute(ctx); !st) return st;
        }
        if (apply_ui_cb_) apply_ui_cb_(after_ui_);
        return {};
    }

    Status undo(editor::EditorCommandContext& ctx) override {
        if (commit_doc_cb_) {
            if (auto st = commit_doc_cb_(doc_cmd_.before_doc(), before_verify_deps_); !st) return st;
        } else {
            if (auto st = doc_cmd_.undo(ctx); !st) return st;
        }
        if (apply_ui_cb_) apply_ui_cb_(before_ui_);
        return {};
    }

    std::string label() const override { return doc_cmd_.label(); }

private:
    ScenePatchCommand doc_cmd_;
    std::vector<UiWidgetSpec> before_ui_;
    std::vector<UiWidgetSpec> after_ui_;
    bool before_verify_deps_ = true;
    bool after_verify_deps_ = true;
    std::function<Status(const scene::SceneDocument&, bool)> commit_doc_cb_;
    std::function<void(const std::vector<UiWidgetSpec>&)> apply_ui_cb_;
};

JsonValue make_schema_prop(std::string_view type, std::string_view desc) {
    JsonValue p = JsonValue::make_object();
    p.set("type", type);
    p.set("description", desc);
    return p;
}

JsonValue make_tool_schema(JsonValue props, std::initializer_list<std::string_view> required = {}) {
    JsonValue s = JsonValue::make_object();
    s.set("type", "object");
    s.set("properties", std::move(props));
    if (required.size() > 0) {
        JsonValue req = JsonValue::make_array();
        for (std::string_view r : required) req.push_back(r);
        s.set("required", std::move(req));
    }
    return s;
}

} // namespace

// ============================================================================
// ScenePatchCommand
// ============================================================================

ScenePatchCommand::ScenePatchCommand(scene::SceneDocument before_doc,
                                     scene::SceneDocument after_doc,
                                     std::string action_label)
    : before_doc_(std::move(before_doc)),
      after_doc_(std::move(after_doc)),
      label_(std::move(action_label)) {}

Status ScenePatchCommand::apply_doc(editor::EditorCommandContext& ctx,
                                    const scene::SceneDocument& target_doc) const {
    if (ctx.commit_doc) {
        return ctx.commit_doc(target_doc);
    }
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorCommandContext missing SceneDocument"));
    }
    if (ctx.world && ctx.assets && ctx.entity_map) {
        auto staged = scene::StagedScene::stage_document(target_doc, *ctx.assets, ctx.base_dir, true);
        if (!staged) return std::unexpected(staged.error());
        scene::ReconcileOptions ropts{};
        ropts.preserve_cameras = false;
        ropts.update_lights = true;
        return staged->commit_reconcile(*ctx.doc, *ctx.world, *ctx.entity_map, ropts);
    }
    *ctx.doc = target_doc;
    return {};
}

Status ScenePatchCommand::execute(editor::EditorCommandContext& ctx) {
    return apply_doc(ctx, after_doc_);
}

Status ScenePatchCommand::undo(editor::EditorCommandContext& ctx) {
    return apply_doc(ctx, before_doc_);
}

// ============================================================================
// Shared Pure-CPU Scene Query / Diff / Patch Helpers
// ============================================================================

Result<JsonValue> query_scene_document(const scene::SceneDocument& doc,
                                       const JsonValue& args,
                                       const ecs::World* live_world,
                                       const scene::EntityMap* live_map) {
    std::string filter_name;
    std::string filter_contains;
    std::string filter_id;
    std::string filter_component;
    std::string filter_prefab;
    Float3 bounds_min{};
    Float3 bounds_max{};
    bool has_bounds = false;
    bool include_cameras = true;
    bool include_lights = true;
    bool include_prefabs = true;
    bool include_hierarchy = true;
    bool include_reflected = false;

    if (args.is_object()) {
        (void)try_get_str(args.find("name"), filter_name);
        (void)try_get_str(args.find("name_contains"), filter_contains);
        (void)try_get_str(args.find("id"), filter_id);
        (void)try_get_str(args.find("component"), filter_component);
        (void)try_get_str(args.find("prefab"), filter_prefab);
        (void)try_get_bool(args.find("include_cameras"), include_cameras);
        (void)try_get_bool(args.find("include_lights"), include_lights);
        (void)try_get_bool(args.find("include_prefabs"), include_prefabs);
        (void)try_get_bool(args.find("include_hierarchy"), include_hierarchy);
        (void)try_get_bool(args.find("include_reflected"), include_reflected);
        const auto* bmin = args.find("bounds_min");
        const auto* bmax = args.find("bounds_max");
        if (!bmin && !bmax) {
            if (const auto* bobj = args.find("bounds"); bobj && bobj->is_object()) {
                bmin = bobj->find("min");
                bmax = bobj->find("max");
            }
        }
        if (bmin || bmax) {
            if (!try_get_float3(bmin, bounds_min) || !try_get_float3(bmax, bounds_max)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "bounds_min and bounds_max must both be [x,y,z] arrays"));
            }
            has_bounds = true;
        }
    }

    JsonValue out = JsonValue::make_object();
    out.set("scene_name", doc.name);
    out.set("schema_version", doc.schema_version);
    out.set("revision", scene::compute_scene_revision(doc).token);

    JsonValue settings = JsonValue::make_object();
    settings.set("gravity", float3_to_json(doc.settings.gravity));
    settings.set("ambient", float3_to_json(doc.settings.ambient));
    if (!doc.settings.sky_hdr.empty()) settings.set("sky_hdr", doc.settings.sky_hdr);
    settings.set("ibl_intensity", doc.settings.ibl_intensity);
    settings.set("fog_density", doc.settings.fog_density);
    settings.set("fog_height_falloff", doc.settings.fog_height_falloff);
    settings.set("fog_start", doc.settings.fog_start);
    settings.set("fog_color", float3_to_json(doc.settings.fog_color));
    out.set("settings", std::move(settings));

    JsonValue entities_arr = JsonValue::make_array();
    for (const auto& se : doc.entities) {
        if (!filter_name.empty() && se.name != filter_name) continue;
        if (!filter_contains.empty() && se.name.find(filter_contains) == std::string::npos) continue;
        if (!filter_id.empty() && se.id.to_string() != filter_id) continue;
        if (!filter_component.empty() && !entity_has_component(se, filter_component)) continue;
        if (!filter_prefab.empty()) continue; // direct entities aren't prefab instances

        Float3 eff_pos = se.pos;
        if (live_world && live_map) {
            if (auto it = live_map->entities.find(se.name); it != live_map->entities.end()) {
                if (const auto* tf = live_world->get<ecs::TransformComponent>(it->second)) {
                    eff_pos = Float3{tf->world_matrix.cols[3].x, tf->world_matrix.cols[3].y, tf->world_matrix.cols[3].z};
                }
            }
        }
        if (has_bounds) {
            if (eff_pos.x < bounds_min.x || eff_pos.x > bounds_max.x ||
                eff_pos.y < bounds_min.y || eff_pos.y > bounds_max.y ||
                eff_pos.z < bounds_min.z || eff_pos.z > bounds_max.z) {
                continue;
            }
        }

        JsonValue ej = scene::entity_to_json(se);
        ej.set("components", entity_component_names_json(se));
        if (include_reflected) {
            JsonValue refl = JsonValue::make_object();
            if (live_world && live_map) {
                if (auto it = live_map->entities.find(se.name); it != live_map->entities.end()) {
                    if (auto live_refl = scene::inspect_world_entity_reflected_components(*live_world, it->second, true)) {
                        refl = std::move(*live_refl);
                    }
                }
            }
            for (const auto& desc : ecs::TypeRegistry::instance().all_types()) {
                if (!desc) continue;
                if (!scene::entity_has_reflected_component(se, desc->name)) continue;
                if (desc->is_plugin_component || !refl.find(desc->name)) {
                    if (auto ser = scene::serialize_entity_reflected_component(se, desc->name, true)) {
                        refl.set(desc->name, std::move(*ser));
                    }
                }
            }
            ej.set("reflected_components", std::move(refl));
        }
        entities_arr.push_back(std::move(ej));
    }

    out.set("entity_count", static_cast<uint64_t>(entities_arr.array_val.size()));
    out.set("entities", std::move(entities_arr));

    if (include_prefabs) {
        JsonValue p_arr = JsonValue::make_array();
        for (const auto& pi : doc.prefab_instances) {
            if (!filter_name.empty() && pi.name != filter_name) continue;
            if (!filter_contains.empty() && pi.name.find(filter_contains) == std::string::npos) continue;
            if (!filter_id.empty() && pi.instance_id.to_string() != filter_id) continue;
            if (!filter_prefab.empty() &&
                pi.name.find(filter_prefab) == std::string::npos &&
                pi.prefab_uri.find(filter_prefab) == std::string::npos) {
                continue;
            }
            if (has_bounds) {
                if (pi.pos.x < bounds_min.x || pi.pos.x > bounds_max.x ||
                    pi.pos.y < bounds_min.y || pi.pos.y > bounds_max.y ||
                    pi.pos.z < bounds_min.z || pi.pos.z > bounds_max.z) {
                    continue;
                }
            }
            p_arr.push_back(scene::prefab_instance_to_json(pi));
        }
        out.set("prefab_instance_count", static_cast<uint64_t>(p_arr.array_val.size()));
        out.set("prefab_instances", std::move(p_arr));
    }

    if (include_cameras) {
        JsonValue cams = JsonValue::make_array();
        for (const auto& c : doc.cameras) cams.push_back(camera_to_json(c));
        out.set("cameras", std::move(cams));
    }

    if (include_lights) {
        JsonValue lights = JsonValue::make_array();
        for (const auto& l : doc.lights) lights.push_back(light_to_json(l));
        out.set("lights", std::move(lights));
    }

    if (include_hierarchy) {
        std::unordered_map<std::string, std::vector<std::string>> children_by_parent;
        for (const auto& e : doc.entities) {
            const std::string p = e.parent.empty() ? "<root>" : e.parent;
            children_by_parent[p].push_back(e.name);
        }
        for (const auto& pi : doc.prefab_instances) {
            const std::string p = pi.parent.empty() ? "<root>" : pi.parent;
            children_by_parent[p].push_back(pi.name);
        }
        JsonValue hier = JsonValue::make_object();
        std::vector<std::string> keys;
        keys.reserve(children_by_parent.size());
        for (const auto& [k, _] : children_by_parent) keys.push_back(k);
        std::sort(keys.begin(), keys.end());
        for (const auto& k : keys) {
            JsonValue carr = JsonValue::make_array();
            for (const auto& child : children_by_parent[k]) carr.push_back(child);
            hier.set(k, std::move(carr));
        }
        out.set("hierarchy", std::move(hier));
    }

    return out;
}

JsonValue diff_scene_documents(const scene::SceneDocument& before,
                               const scene::SceneDocument& after) {
    JsonValue diff = JsonValue::make_object();
    const bool settings_changed = (before.settings != after.settings);
    const bool name_changed = (before.name != after.name);

    // Match entities by EntityId first (survives renames), falling back to name when either
    // document omitted explicit IDs (e.g. raw .stscene loaded directly from disk).
    std::unordered_map<scene::EntityId, const scene::SceneEntity*> b_by_id;
    std::unordered_map<std::string, const scene::SceneEntity*> b_by_name;
    for (const auto& e : before.entities) {
        if (e.id.is_valid()) b_by_id.emplace(e.id, &e);
        b_by_name.emplace(e.name, &e);
    }

    std::unordered_set<const scene::SceneEntity*> matched_before;
    JsonValue added_ents = JsonValue::make_array();
    JsonValue removed_ents = JsonValue::make_array();
    JsonValue modified_ents = JsonValue::make_array();

    for (const auto& e : after.entities) {
        const scene::SceneEntity* prev_ptr = nullptr;
        if (e.id.is_valid()) {
            if (auto it = b_by_id.find(e.id); it != b_by_id.end()) {
                prev_ptr = it->second;
            }
        }
        if (!prev_ptr) {
            if (auto it = b_by_name.find(e.name); it != b_by_name.end() && !matched_before.contains(it->second)) {
                prev_ptr = it->second;
            }
        }

        if (!prev_ptr) {
            added_ents.push_back(e.name);
        } else {
            matched_before.insert(prev_ptr);
            const auto& prev = *prev_ptr;
            JsonValue fields = JsonValue::make_array();
            if (prev.name != e.name) fields.push_back("name");
            if (prev.parent != e.parent) fields.push_back("parent");
            if (prev.pos != e.pos) fields.push_back("pos");
            if (prev.rot != e.rot) fields.push_back("rot");
            if (prev.scale != e.scale) fields.push_back("scale");
            if (prev.mesh != e.mesh) fields.push_back("mesh");
            if (prev.material_graph_uri != e.material_graph_uri) fields.push_back("material_graph");
            if (prev.visible != e.visible) fields.push_back("visible");
            if (prev.material != e.material) fields.push_back("material");
            if (prev.physics != e.physics) fields.push_back("physics");
            if (prev.character_controller != e.character_controller) fields.push_back("character_controller");
            if (prev.nav_agent != e.nav_agent) fields.push_back("nav_agent");
            if (prev.ai_agent != e.ai_agent) fields.push_back("ai_agent");
            if (prev.nav_obstacle != e.nav_obstacle) fields.push_back("nav_obstacle");
            if (prev.particle_emitter != e.particle_emitter) fields.push_back("particle_emitter");
            if (prev.terrain != e.terrain) fields.push_back("terrain");
            if (prev.foliage != e.foliage) fields.push_back("foliage");
            if (prev.skeleton != e.skeleton) fields.push_back("skeleton");
            if (prev.audio != e.audio) fields.push_back("audio");
            if (prev.script != e.script) fields.push_back("script");
            if (prev.network != e.network) fields.push_back("network");
            if (prev.cloth != e.cloth) fields.push_back("cloth");
            if (prev.hair != e.hair) fields.push_back("hair");
            if (prev.atmosphere != e.atmosphere) fields.push_back("atmosphere");
            if (prev.volumetric_clouds != e.volumetric_clouds) fields.push_back("volumetric_clouds");
            if (prev.custom_components != e.custom_components) fields.push_back("custom_components");

            if (!fields.array_val.empty()) {
                JsonValue m = JsonValue::make_object();
                m.set("name", e.name);
                m.set("id", e.id.to_string());
                m.set("changed_fields", std::move(fields));
                modified_ents.push_back(std::move(m));
            }
        }
    }
    for (const auto& e : before.entities) {
        if (!matched_before.contains(&e)) {
            removed_ents.push_back(e.name);
        }
    }

    // Prefab instances
    std::unordered_map<std::string, const scene::ScenePrefabInstance*> b_pis;
    std::unordered_map<std::string, const scene::ScenePrefabInstance*> a_pis;
    for (const auto& pi : before.prefab_instances) b_pis.emplace(pi.name, &pi);
    for (const auto& pi : after.prefab_instances) a_pis.emplace(pi.name, &pi);

    JsonValue added_pis = JsonValue::make_array();
    JsonValue removed_pis = JsonValue::make_array();
    JsonValue modified_pis = JsonValue::make_array();
    for (const auto& pi : after.prefab_instances) {
        auto it = b_pis.find(pi.name);
        if (it == b_pis.end()) added_pis.push_back(pi.name);
        else if (*it->second != pi) modified_pis.push_back(pi.name);
    }
    for (const auto& pi : before.prefab_instances) {
        if (!a_pis.contains(pi.name)) removed_pis.push_back(pi.name);
    }

    // Cameras
    std::unordered_map<std::string, const scene::SceneCamera*> b_cams;
    std::unordered_map<std::string, const scene::SceneCamera*> a_cams;
    for (const auto& c : before.cameras) b_cams.emplace(c.name, &c);
    for (const auto& c : after.cameras) a_cams.emplace(c.name, &c);

    JsonValue added_cams = JsonValue::make_array();
    JsonValue removed_cams = JsonValue::make_array();
    JsonValue modified_cams = JsonValue::make_array();
    for (const auto& c : after.cameras) {
        auto it = b_cams.find(c.name);
        if (it == b_cams.end()) added_cams.push_back(c.name);
        else if (*it->second != c) modified_cams.push_back(c.name);
    }
    for (const auto& c : before.cameras) {
        if (!a_cams.contains(c.name)) removed_cams.push_back(c.name);
    }

    // Lights
    std::unordered_map<std::string, const scene::SceneLight*> b_lights;
    std::unordered_map<std::string, const scene::SceneLight*> a_lights;
    for (const auto& l : before.lights) b_lights.emplace(l.name, &l);
    for (const auto& l : after.lights) a_lights.emplace(l.name, &l);

    JsonValue added_lights = JsonValue::make_array();
    JsonValue removed_lights = JsonValue::make_array();
    JsonValue modified_lights = JsonValue::make_array();
    for (const auto& l : after.lights) {
        auto it = b_lights.find(l.name);
        if (it == b_lights.end()) added_lights.push_back(l.name);
        else if (*it->second != l) modified_lights.push_back(l.name);
    }
    for (const auto& l : before.lights) {
        if (!a_lights.contains(l.name)) removed_lights.push_back(l.name);
    }

    const bool has_changes =
        settings_changed || name_changed ||
        !added_ents.array_val.empty() || !removed_ents.array_val.empty() || !modified_ents.array_val.empty() ||
        !added_pis.array_val.empty() || !removed_pis.array_val.empty() || !modified_pis.array_val.empty() ||
        !added_cams.array_val.empty() || !removed_cams.array_val.empty() || !modified_cams.array_val.empty() ||
        !added_lights.array_val.empty() || !removed_lights.array_val.empty() || !modified_lights.array_val.empty();

    diff.set("has_changes", has_changes);
    diff.set("name_changed", name_changed);
    diff.set("settings_changed", settings_changed);
    diff.set("added_entities", std::move(added_ents));
    diff.set("removed_entities", std::move(removed_ents));
    diff.set("modified_entities", std::move(modified_ents));
    diff.set("added_prefab_instances", std::move(added_pis));
    diff.set("removed_prefab_instances", std::move(removed_pis));
    diff.set("modified_prefab_instances", std::move(modified_pis));
    diff.set("added_cameras", std::move(added_cams));
    diff.set("removed_cameras", std::move(removed_cams));
    diff.set("modified_cameras", std::move(modified_cams));
    diff.set("added_lights", std::move(added_lights));
    diff.set("removed_lights", std::move(removed_lights));
    diff.set("modified_lights", std::move(modified_lights));
    return diff;
}

Result<PatchBuildResult> build_scene_patch(const scene::SceneDocument& current_doc,
                                           const JsonValue& args,
                                           std::unique_ptr<editor::IEditorCommand>* out_cmd,
                                           const std::vector<UiWidgetSpec>* current_ui) {
    if (!args.is_object()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.patch requires an object"));
    }

    std::vector<const JsonValue*> ops_list;
    if (const auto* ops_v = args.find("ops")) {
        if (!ops_v->is_array() || ops_v->array_val.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.patch 'ops' must be a non-empty array"));
        }
        for (const auto& op : ops_v->array_val) ops_list.push_back(&op);
    } else if (args.find("op")) {
        ops_list.push_back(&args);
    } else {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.patch requires 'ops' array"));
    }

    std::string label = "Scene Patch";
    if (const auto* lv = args.find("label")) {
        (void)try_get_str(lv, label);
    }

    PatchBuildResult res{};
    res.candidate_doc = current_doc;
    if (current_ui) res.candidate_ui = *current_ui;
    res.label = label;

    for (size_t i = 0; i < ops_list.size(); ++i) {
        const JsonValue& opj = *ops_list[i];
        if (!opj.is_object()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Patch op[{}] must be an object", i)));
        }
        std::string op;
        if (!try_get_str(opj.find("op"), op) || op.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Patch op[{}] missing string 'op'", i)));
        }

        if (op == "add") {
            const JsonValue& ent_src = opj.find("entity") && opj.find("entity")->is_object()
                ? *opj.find("entity") : opj;
            auto ent_res = scene::entity_from_json(ent_src);
            if (!ent_res) return std::unexpected(ent_res.error());
            scene::SceneEntity se = std::move(*ent_res);
            if (se.name.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'add' requires non-empty entity 'name'"));
            }
            if (has_entity_or_prefab_name(res.candidate_doc, se.name)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Entity or prefab instance already exists: " + se.name));
            }
            if (!se.parent.empty() && !has_entity_or_prefab_name(res.candidate_doc, se.parent)) {
                return std::unexpected(make_error(ErrorCode::NotFound,
                                                  "Parent entity not found: " + se.parent));
            }
            if (!se.id.is_valid()) {
                se.id = scene::EntityId::from_path(res.candidate_doc.name, se.name);
            }
            res.candidate_doc.entities.push_back(std::move(se));
            ++res.ops_applied;
        } else if (op == "remove") {
            std::string name, id_str;
            (void)try_get_str(opj.find("name"), name);
            if (name.empty()) (void)try_get_str(opj.find("entity"), name);
            (void)try_get_str(opj.find("id"), id_str);
            bool include_desc = false;
            (void)try_get_bool(opj.find("include_descendants"), include_desc);

            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound,
                                                  "Entity not found for remove: " + (name.empty() ? id_str : name)));
            }
            const std::string target_name = target->name;
            std::unordered_set<std::string> to_remove;
            to_remove.insert(target_name);
            if (include_desc) {
                const auto sub = editor::collect_subtree_entities(res.candidate_doc, {target_name});
                for (const auto& s : sub) to_remove.insert(s.name);
            }
            res.candidate_doc.entities.erase(
                std::remove_if(res.candidate_doc.entities.begin(), res.candidate_doc.entities.end(),
                               [&](const scene::SceneEntity& e) { return to_remove.contains(e.name); }),
                res.candidate_doc.entities.end());
            for (auto& e : res.candidate_doc.entities) {
                if (to_remove.contains(e.parent)) e.parent.clear();
            }
            for (auto& pi : res.candidate_doc.prefab_instances) {
                if (to_remove.contains(pi.parent)) pi.parent.clear();
            }
            ++res.ops_applied;
        } else if (op == "set") {
            std::string name, id_str;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);

            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound,
                                                  "Entity not found for set: " + (name.empty() ? id_str : name)));
            }
            bool did_any = false;
            if (const auto* fv = opj.find("field")) {
                std::string f;
                if (!try_get_str(fv, f) || !opj.find("value")) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'set' with 'field' requires 'value'"));
                }
                if (auto st = apply_single_field_set(res.candidate_doc, *target, f, *opj.find("value")); !st) {
                    return std::unexpected(st.error());
                }
                did_any = true;
            }
            if (const auto* fobj = opj.find("fields"); fobj && fobj->is_object()) {
                for (const auto& [k, v] : fobj->object_val) {
                    if (auto st = apply_single_field_set(res.candidate_doc, *target, k, v); !st) {
                        return std::unexpected(st.error());
                    }
                    did_any = true;
                }
            }
            // Also allow direct inline fields (pos, rot, scale, mesh, visible, material, physics, character_controller)
            for (const auto& [k, v] : opj.object_val) {
                if (k == "op" || k == "entity" || k == "name" || k == "id" || k == "field" || k == "value" || k == "fields") {
                    continue;
                }
                if (auto st = apply_single_field_set(res.candidate_doc, *target, k, v); !st) {
                    return std::unexpected(st.error());
                }
                did_any = true;
            }
            if (!did_any) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'set' had no fields to update"));
            }
            ++res.ops_applied;
        } else if (op == "add_component") {
            std::string name, id_str, comp;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);
            if (!try_get_str(opj.find("component"), comp) || comp.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'add_component' requires 'component'"));
            }
            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Entity not found for add_component"));
            }
            const JsonValue empty_obj = JsonValue::make_object();
            if (const auto* dv = opj.find("data"); dv && !dv->is_object()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'add_component' field 'data' must be an object"));
            }
            const JsonValue& data = opj.find("data") ? *opj.find("data") : empty_obj;

            if (comp == "material") {
                if (!target->material) target->material = scene::SceneMaterial{};
                if (auto st = parse_material_patch(*target->material, data); !st) return std::unexpected(st.error());
            } else if (comp == "physics") {
                if (!target->physics) target->physics = scene::ScenePhysics{};
                if (auto st = parse_physics_patch(*target->physics, data); !st) return std::unexpected(st.error());
            } else if (comp == "character_controller") {
                if (!target->character_controller) target->character_controller = scene::SceneCharacterController{};
                if (auto st = parse_cc_patch(*target->character_controller, data); !st) return std::unexpected(st.error());
            } else if (comp == "nav_agent") {
                if (!target->nav_agent) target->nav_agent = scene::SceneNavAgent{};
                if (auto st = parse_nav_agent_patch(*target->nav_agent, data); !st) return std::unexpected(st.error());
            } else if (comp == "ai_agent") {
                if (!target->ai_agent) target->ai_agent = scene::SceneAiAgent{};
                if (auto st = parse_ai_agent_patch(*target->ai_agent, data); !st) return std::unexpected(st.error());
            } else if (comp == "nav_obstacle") {
                if (!target->nav_obstacle) target->nav_obstacle = scene::SceneNavObstacle{};
                if (auto st = parse_nav_obstacle_patch(*target->nav_obstacle, data); !st) return std::unexpected(st.error());
            } else if (comp == "particle_emitter") {
                if (!target->particle_emitter) target->particle_emitter = scene::SceneParticleEmitter{};
                if (auto st = parse_particle_emitter_patch(*target->particle_emitter, data); !st) return std::unexpected(st.error());
            } else if (comp == "terrain") {
                if (!target->terrain) target->terrain = scene::SceneTerrain{};
                if (auto st = parse_terrain_patch(*target->terrain, data); !st) return std::unexpected(st.error());
            } else if (comp == "foliage") {
                if (!target->foliage) target->foliage = scene::SceneFoliage{};
                if (auto st = parse_foliage_patch(*target->foliage, data); !st) return std::unexpected(st.error());
            } else if (comp == "mesh") {
                std::string uri = "proc://cube";
                if (const auto* u = data.find("uri")) {
                    if (!try_get_str(u, uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid mesh.uri"));
                } else if (const auto* u2 = opj.find("uri")) {
                    if (!try_get_str(u2, uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid mesh.uri"));
                }
                target->mesh = std::move(uri);
            } else if (comp == "material_graph") {
                std::string uri;
                if (const auto* u = data.find("uri")) {
                    if (!try_get_str(u, uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material_graph.uri"));
                } else if (const auto* u2 = opj.find("uri")) {
                    if (!try_get_str(u2, uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid material_graph.uri"));
                }
                if (uri.empty()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "material_graph requires non-empty 'uri'"));
                target->material_graph_uri = std::move(uri);
            } else if (comp == "audio") {
                scene::SceneAudio a = target->audio.value_or(scene::SceneAudio{});
                if (const auto* u = data.find("uri")) {
                    if (!try_get_str(u, a.uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.uri"));
                } else if (const auto* u2 = opj.find("uri")) {
                    if (!try_get_str(u2, a.uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.uri"));
                }
                if (const auto* v = data.find("volume")) {
                    if (!try_get_f32(v, a.volume) || a.volume < 0.0f) {
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.volume"));
                    }
                }
                if (const auto* v = data.find("min_distance")) {
                    if (!try_get_f32(v, a.min_distance) || a.min_distance < 0.0f) {
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.min_distance"));
                    }
                }
                if (const auto* v = data.find("max_distance")) {
                    if (!try_get_f32(v, a.max_distance) || a.max_distance < 0.0f) {
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.max_distance"));
                    }
                }
                if (const auto* v = data.find("looping")) {
                    if (!try_get_bool(v, a.looping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.looping"));
                }
                if (const auto* v = data.find("spatial")) {
                    if (!try_get_bool(v, a.spatial)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.spatial"));
                }
                if (const auto* v = data.find("playing")) {
                    if (!try_get_bool(v, a.playing)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.playing"));
                }
                if (const auto* v = data.find("streamed")) {
                    if (!try_get_bool(v, a.streamed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid audio.streamed"));
                }
                target->audio = std::move(a);
            } else if (comp == "skeleton") {
                scene::SceneSkeleton sk = target->skeleton.value_or(scene::SceneSkeleton{});
                if (const auto* u = data.find("uri")) {
                    if (!try_get_str(u, sk.uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.uri"));
                } else if (const auto* u2 = opj.find("uri")) {
                    if (!try_get_str(u2, sk.uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.uri"));
                }
                if (const auto* ag = data.find("anim_graph")) {
                    if (!try_get_str(ag, sk.anim_graph_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.anim_graph"));
                } else if (const auto* ag2 = opj.find("anim_graph")) {
                    if (!try_get_str(ag2, sk.anim_graph_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.anim_graph"));
                }
                if (const auto* v = data.find("clip")) {
                    if (!try_get_u32(v, sk.clip)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.clip"));
                }
                if (const auto* v = data.find("speed")) {
                    if (!try_get_f32(v, sk.speed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.speed"));
                }
                if (const auto* v = data.find("playing")) {
                    if (!try_get_bool(v, sk.playing)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.playing"));
                }
                if (const auto* v = data.find("looping")) {
                    if (!try_get_bool(v, sk.looping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skeleton.looping"));
                }
                target->skeleton = std::move(sk);
            } else if (comp == "script") {
                scene::SceneScript sc = target->script.value_or(scene::SceneScript{});
                if (const auto* u = data.find("uri")) {
                    if (!try_get_str(u, sc.uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid script.uri"));
                } else if (const auto* u2 = opj.find("uri")) {
                    if (!try_get_str(u2, sc.uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid script.uri"));
                }
                if (const auto* v = data.find("kind")) {
                    if (!try_get_str(v, sc.kind)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid script.kind"));
                }
                if (const auto* v = data.find("enabled")) {
                    if (!try_get_bool(v, sc.enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid script.enabled"));
                }
                target->script = std::move(sc);
            } else if (comp == "network") {
                scene::SceneNetwork net = target->network.value_or(scene::SceneNetwork{});
                if (const auto* v = data.find("net_id")) {
                    if (!try_get_u32(v, net.net_id)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid network.net_id"));
                }
                if (const auto* v = data.find("owner_client_id")) {
                    if (!try_get_u32(v, net.owner_client_id)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid network.owner_client_id"));
                }
                if (const auto* v = data.find("interest_radius")) {
                    if (!try_get_f32(v, net.interest_radius) || net.interest_radius < 0.0f) {
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid network.interest_radius"));
                    }
                }
                if (const auto* v = data.find("authority")) {
                    uint32_t auth = 0u;
                    if (!try_get_u32(v, auth) || auth > 255u) {
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid network.authority"));
                    }
                    net.authority = static_cast<uint8_t>(auth);
                }
                if (const auto* v = data.find("replicated")) {
                    if (!try_get_bool(v, net.replicated)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid network.replicated"));
                }
                target->network = net;
            } else if (auto rdesc = ecs::TypeRegistry::instance().find_by_name(comp)) {
                if (auto ast = scene::attach_entity_reflected_component(*target, rdesc->name); !ast) {
                    return std::unexpected(ast.error());
                }
                if (!data.object_val.empty()) {
                    bool clamp_val = false;
                    (void)try_get_bool(opj.find("clamp"), clamp_val);
                    const ecs::RangePolicy rp = clamp_val ? ecs::RangePolicy::Clamp : ecs::RangePolicy::Reject;
                    if (auto pst = scene::apply_reflected_component_json(*target, rdesc->name, data, rp); !pst) {
                        return std::unexpected(pst.error());
                    }
                }
            } else {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown component kind: " + comp));
            }
            ++res.ops_applied;
        } else if (op == "remove_component") {
            std::string name, id_str, comp;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);
            if (!try_get_str(opj.find("component"), comp) || comp.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'remove_component' requires 'component'"));
            }
            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Entity not found for remove_component"));
            }
            if (comp == "mesh") target->mesh.clear();
            else if (comp == "material_graph") target->material_graph_uri.clear();
            else if (comp == "material") target->material.reset();
            else if (comp == "physics") target->physics.reset();
            else if (comp == "character_controller") target->character_controller.reset();
            else if (comp == "nav_agent") target->nav_agent.reset();
            else if (comp == "ai_agent") target->ai_agent.reset();
            else if (comp == "nav_obstacle") target->nav_obstacle.reset();
            else if (comp == "particle_emitter") target->particle_emitter.reset();
            else if (comp == "terrain") target->terrain.reset();
            else if (comp == "foliage") target->foliage.reset();
            else if (comp == "skeleton") target->skeleton.reset();
            else if (comp == "audio") target->audio.reset();
            else if (comp == "script") target->script.reset();
            else if (comp == "network") target->network.reset();
            else if (comp == "cloth") target->cloth.reset();
            else if (comp == "hair") target->hair.reset();
            else if (comp == "atmosphere") target->atmosphere.reset();
            else if (comp == "volumetric_clouds") target->volumetric_clouds.reset();
            else if (auto rm_st = scene::remove_entity_reflected_component(*target, comp); !rm_st) {
                if (rm_st.error().code == ErrorCode::Unsupported) {
                    return std::unexpected(rm_st.error());
                }
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown component kind: " + comp));
            }
            ++res.ops_applied;
        } else if (op == "set_property") {
            std::string name, id_str, comp;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);
            if (!try_get_str(opj.find("component"), comp) || comp.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Patch 'set_property' requires 'component'"));
            }
            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Entity not found for set_property"));
            }
            bool clamp_val = false;
            (void)try_get_bool(opj.find("clamp"), clamp_val);
            const ecs::RangePolicy rp = clamp_val ? ecs::RangePolicy::Clamp : ecs::RangePolicy::Reject;

            bool did_any = false;
            if (const auto* pv = opj.find("property")) {
                std::string prop_name;
                if (!try_get_str(pv, prop_name) || prop_name.empty() || !opj.find("value")) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                      "Patch 'set_property' with 'property' requires 'value'"));
                }
                if (auto st = scene::set_entity_reflected_property(*target, comp, prop_name, *opj.find("value"), rp); !st) {
                    return std::unexpected(st.error());
                }
                did_any = true;
            }
            if (const auto* pobj = opj.find("properties"); pobj && pobj->is_object()) {
                if (auto st = scene::apply_reflected_component_json(*target, comp, *pobj, rp); !st) {
                    return std::unexpected(st.error());
                }
                did_any = true;
            }
            if (!did_any) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Patch 'set_property' requires 'property'+'value' or 'properties' object"));
            }
            ++res.ops_applied;
        } else if (op == "reset_property") {
            std::string name, id_str, comp, prop_name;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);
            if (!try_get_str(opj.find("component"), comp) || comp.empty() ||
                !try_get_str(opj.find("property"), prop_name) || prop_name.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Patch 'reset_property' requires 'component' and 'property'"));
            }
            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Entity not found for reset_property"));
            }
            if (auto st = scene::reset_entity_reflected_property(*target, comp, prop_name); !st) {
                return std::unexpected(st.error());
            }
            ++res.ops_applied;
        } else if (op == "reset_component") {
            std::string name, id_str, comp;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);
            if (!try_get_str(opj.find("component"), comp) || comp.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Patch 'reset_component' requires 'component'"));
            }
            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Entity not found for reset_component"));
            }
            if (auto st = scene::reset_entity_reflected_component(*target, comp); !st) {
                return std::unexpected(st.error());
            }
            ++res.ops_applied;
        } else if (op == "reparent") {
            std::string name, id_str, new_parent;
            (void)try_get_str(opj.find("entity"), name);
            if (name.empty()) (void)try_get_str(opj.find("name"), name);
            (void)try_get_str(opj.find("id"), id_str);
            if (const auto* pv = opj.find("parent")) {
                if (!try_get_str(pv, new_parent)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "reparent 'parent' must be a string"));
                }
            }
            scene::SceneEntity* target = find_entity_mut(res.candidate_doc, name, id_str);
            if (!target) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Entity not found for reparent"));
            }
            if (!new_parent.empty()) {
                if (!has_entity_or_prefab_name(res.candidate_doc, new_parent)) {
                    return std::unexpected(make_error(ErrorCode::NotFound, "New parent not found: " + new_parent));
                }
                if (editor::would_create_hierarchy_cycle(res.candidate_doc, target->name, new_parent)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Reparent would create a hierarchy cycle"));
                }
            }
            target->parent = std::move(new_parent);
            ++res.ops_applied;
        } else if (op == "add_prefab_instance") {
            JsonValue pi_src = (opj.find("instance") && opj.find("instance")->is_object())
                ? *opj.find("instance") : opj;
            // Allow `prefab_uri` or shorthand `prefab`
            if (!pi_src.find("prefab") && pi_src.find("prefab_uri")) {
                pi_src.set("prefab", *pi_src.find("prefab_uri"));
            }
            auto pi_res = scene::prefab_instance_from_json(pi_src);
            if (!pi_res) return std::unexpected(pi_res.error());
            scene::ScenePrefabInstance pi = std::move(*pi_res);
            if (pi.name.empty() || pi.prefab_uri.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "add_prefab_instance requires 'name' and 'prefab'/'prefab_uri'"));
            }
            if (has_entity_or_prefab_name(res.candidate_doc, pi.name)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Duplicate prefab instance/entity name: " + pi.name));
            }
            if (!pi.instance_id.is_valid()) {
                pi.instance_id = scene::EntityId::from_path(res.candidate_doc.name, "prefab:" + pi.name);
            }
            res.candidate_doc.prefab_instances.push_back(std::move(pi));
            ++res.ops_applied;
        } else if (op == "remove_prefab_instance") {
            std::string name;
            (void)try_get_str(opj.find("name"), name);
            if (name.empty()) (void)try_get_str(opj.find("instance"), name);
            const size_t before_sz = res.candidate_doc.prefab_instances.size();
            res.candidate_doc.prefab_instances.erase(
                std::remove_if(res.candidate_doc.prefab_instances.begin(), res.candidate_doc.prefab_instances.end(),
                               [&](const scene::ScenePrefabInstance& pi) { return pi.name == name; }),
                res.candidate_doc.prefab_instances.end());
            if (res.candidate_doc.prefab_instances.size() == before_sz) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Prefab instance not found: " + name));
            }
            ++res.ops_applied;
        } else if (op == "set_prefab_override") {
            std::string inst_name;
            (void)try_get_str(opj.find("instance"), inst_name);
            if (inst_name.empty()) (void)try_get_str(opj.find("name"), inst_name);
            auto it = std::find_if(res.candidate_doc.prefab_instances.begin(),
                                   res.candidate_doc.prefab_instances.end(),
                                   [&](const scene::ScenePrefabInstance& pi) { return pi.name == inst_name; });
            if (it == res.candidate_doc.prefab_instances.end()) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Prefab instance not found: " + inst_name));
            }
            JsonValue ov_src = (opj.find("override") && opj.find("override")->is_object())
                ? *opj.find("override") : opj;
            if (!ov_src.find("target") && ov_src.find("target_path")) {
                ov_src.set("target", *ov_src.find("target_path"));
            }
            if (!ov_src.find("field") && ov_src.find("field_path")) {
                ov_src.set("field", *ov_src.find("field_path"));
            }
            auto ov_res = scene::prefab_override_from_json(ov_src);
            if (!ov_res) return std::unexpected(ov_res.error());
            bool replaced = false;
            for (auto& existing : it->overrides) {
                if (existing.target_path == ov_res->target_path &&
                    existing.field_path == ov_res->field_path &&
                    existing.target_local_id == ov_res->target_local_id) {
                    existing = *ov_res;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) it->overrides.push_back(std::move(*ov_res));
            ++res.ops_applied;
        } else if (op == "add_camera") {
            const JsonValue& csrc = (opj.find("camera") && opj.find("camera")->is_object())
                ? *opj.find("camera") : opj;
            auto cam_res = camera_from_json(csrc);
            if (!cam_res) return std::unexpected(cam_res.error());
            if (cam_res->primary) {
                for (auto& c : res.candidate_doc.cameras) c.primary = false;
            }
            bool updated = false;
            for (auto& c : res.candidate_doc.cameras) {
                if (c.name == cam_res->name) {
                    c = *cam_res;
                    updated = true;
                    break;
                }
            }
            if (!updated) res.candidate_doc.cameras.push_back(std::move(*cam_res));
            ++res.ops_applied;
        } else if (op == "remove_camera") {
            std::string cname;
            (void)try_get_str(opj.find("name"), cname);
            const size_t before_sz = res.candidate_doc.cameras.size();
            res.candidate_doc.cameras.erase(
                std::remove_if(res.candidate_doc.cameras.begin(), res.candidate_doc.cameras.end(),
                               [&](const scene::SceneCamera& c) { return c.name == cname; }),
                res.candidate_doc.cameras.end());
            if (res.candidate_doc.cameras.size() == before_sz) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Camera not found: " + cname));
            }
            ++res.ops_applied;
        } else if (op == "add_light") {
            const JsonValue& lsrc = (opj.find("light") && opj.find("light")->is_object())
                ? *opj.find("light") : opj;
            auto l_res = light_from_json(lsrc);
            if (!l_res) return std::unexpected(l_res.error());
            bool updated = false;
            for (auto& l : res.candidate_doc.lights) {
                if (l.name == l_res->name) {
                    l = *l_res;
                    updated = true;
                    break;
                }
            }
            if (!updated) res.candidate_doc.lights.push_back(std::move(*l_res));
            ++res.ops_applied;
        } else if (op == "remove_light") {
            std::string lname;
            (void)try_get_str(opj.find("name"), lname);
            const size_t before_sz = res.candidate_doc.lights.size();
            res.candidate_doc.lights.erase(
                std::remove_if(res.candidate_doc.lights.begin(), res.candidate_doc.lights.end(),
                               [&](const scene::SceneLight& l) { return l.name == lname; }),
                res.candidate_doc.lights.end());
            if (res.candidate_doc.lights.size() == before_sz) {
                return std::unexpected(make_error(ErrorCode::NotFound, "Light not found: " + lname));
            }
            ++res.ops_applied;
        } else if (op == "set_settings") {
            const JsonValue& ssrc = (opj.find("settings") && opj.find("settings")->is_object())
                ? *opj.find("settings") : opj;
            if (const auto* g = ssrc.find("gravity")) {
                if (!try_get_float3(g, res.candidate_doc.settings.gravity)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.gravity"));
                }
            }
            if (const auto* a = ssrc.find("ambient")) {
                if (!try_get_float3(a, res.candidate_doc.settings.ambient)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.ambient"));
                }
            }
            if (const auto* v = ssrc.find("sky_hdr")) {
                if (!try_get_str(v, res.candidate_doc.settings.sky_hdr)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.sky_hdr"));
                }
            } else if (const auto* v2 = ssrc.find("sky_hdr_uri")) {
                if (!try_get_str(v2, res.candidate_doc.settings.sky_hdr)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.sky_hdr_uri"));
                }
            }
            if (const auto* v = ssrc.find("ibl_intensity")) {
                if (!try_get_f32(v, res.candidate_doc.settings.ibl_intensity) || res.candidate_doc.settings.ibl_intensity < 0.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.ibl_intensity"));
                }
            }
            if (const auto* v = ssrc.find("fog_density")) {
                if (!try_get_f32(v, res.candidate_doc.settings.fog_density) || res.candidate_doc.settings.fog_density < 0.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.fog_density"));
                }
            }
            if (const auto* v = ssrc.find("fog_height_falloff")) {
                if (!try_get_f32(v, res.candidate_doc.settings.fog_height_falloff) || res.candidate_doc.settings.fog_height_falloff < 0.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.fog_height_falloff"));
                }
            }
            if (const auto* v = ssrc.find("fog_start")) {
                if (!try_get_f32(v, res.candidate_doc.settings.fog_start) || res.candidate_doc.settings.fog_start < 0.0f) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.fog_start"));
                }
            }
            if (const auto* v = ssrc.find("fog_color")) {
                if (!try_get_float3(v, res.candidate_doc.settings.fog_color)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid settings.fog_color"));
                }
            }
            ++res.ops_applied;
        } else if (op == "add_ui") {
            const JsonValue& usrc = (opj.find("widget") && opj.find("widget")->is_object())
                ? *opj.find("widget") : opj;
            UiWidgetSpec spec{};
            if (auto st = parse_ui_spec(usrc, spec); !st) return std::unexpected(st.error());
            bool replaced = false;
            for (auto& existing : res.candidate_ui) {
                if (existing.name == spec.name) {
                    existing = spec;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) res.candidate_ui.push_back(std::move(spec));
            res.ui_modified = true;
            ++res.ops_applied;
        } else if (op == "remove_ui") {
            std::string uname;
            (void)try_get_str(opj.find("name"), uname);
            const size_t before_sz = res.candidate_ui.size();
            res.candidate_ui.erase(
                std::remove_if(res.candidate_ui.begin(), res.candidate_ui.end(),
                               [&](const UiWidgetSpec& s) { return s.name == uname; }),
                res.candidate_ui.end());
            if (res.candidate_ui.size() == before_sz) {
                return std::unexpected(make_error(ErrorCode::NotFound, "UI widget not found: " + uname));
            }
            res.ui_modified = true;
            ++res.ops_applied;
        } else if (op == "clear_ui") {
            res.candidate_ui.clear();
            res.ui_modified = true;
            ++res.ops_applied;
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Unknown scene.patch op: " + op));
        }
    }

    if (auto vst = scene::validate_scene(res.candidate_doc); !vst) {
        return std::unexpected(vst.error());
    }

    res.diff = diff_scene_documents(current_doc, res.candidate_doc);
    if (out_cmd) {
        *out_cmd = std::make_unique<ScenePatchCommand>(current_doc, res.candidate_doc, res.label);
    }
    return res;
}

// ============================================================================
// AuthoringSession
// ============================================================================

void AuthoringSession::PlaySession::reset() noexcept {
    if (replay_recorder.is_recording()) {
        replay_recorder.finish();
    }
    session.set_replay_recorder(nullptr);
    session.set_replay_player(nullptr);
    replay_recorder.clear();
    replay_player.clear();
    replay_path.clear();
    playing_replay = false;
    events.clear();
    session.set_physics_event_observer(nullptr);
    session.assets().set_asset_database(nullptr);
    session.shutdown();
    authoring_snapshot = scene::SceneDocument{};
    paused = false;
    time_scale = 1.0;
    active = false;
}

void AuthoringSession::reset_session_state() noexcept {
    play_.reset();
    recovery_journal_.close(pending_recovery_plan_.has_value());
    pending_recovery_plan_.reset();
    edit_ui_.shutdown();
    ui_specs_.clear();
    edit_physics_.clear();
    edit_world_.clear();
    edit_assets_.set_asset_database(nullptr);
    edit_assets_.clear();
    asset_db_.clear();
    edit_entity_map_ = scene::EntityMap{};
    undo_stack_.clear();
    checkpoints_.clear();
    memory_snapshots_.clear();
    doc_ = scene::SceneDocument{};
    base_doc_ = scene::SceneDocument{};
    base_revision_ = scene::SceneRevision{};
    active_sequence_doc_ = scene::SequenceDocument{};
    active_sequence_path_.clear();
    has_base_doc_ = false;
    disk_base_state_ = SessionDiskBaseState::Unbound;
    edit_verify_external_deps_ = true;
    attach_recovery_journal_ = false;
    recovery_dir_.clear();
    initialized_ = false;
}

Status AuthoringSession::init(const AuthoringSessionConfig& cfg) {
    // Preserve any GPU backend installed via set_gpu_backend() before init().
    reset_session_state();
    project_dir_ = cfg.project_dir;
    scene_path_ = cfg.scene_path;
    recovery_dir_ = cfg.recovery_dir;
    auto_save_ = cfg.auto_save;
    headless_ = cfg.headless;
    attach_recovery_journal_ = cfg.attach_recovery_journal;

    doc_ = scene::SceneDocument{};
    doc_.name = "Untitled";
    doc_.schema_version = scene::kCurrentSceneSchemaVersion;

    if (!scene_path_.empty()) {
        if (project_dir_.empty() && scene_path_.has_parent_path()) {
            project_dir_ = scene_path_.parent_path();
        }
        std::error_code ec;
        const auto sym_st = std::filesystem::symlink_status(scene_path_, ec);
        const bool is_enoent =
            (ec == std::errc::no_such_file_or_directory) ||
            (!ec && sym_st.type() == std::filesystem::file_type::not_found);
        if (ec && !is_enoent) {
            reset_session_state();
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed inspecting scene path '" + scene_path_.string() + "': " + ec.message()));
        }
        if (is_enoent && is_below_a_file(scene_path_)) {
            reset_session_state();
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Scene path '" + scene_path_.string() + "' is below a file that is not a directory"));
        }
        const bool exists = !is_enoent;
        if (exists) {
            if (auto st = load_scene(scene_path_); !st) {
                reset_session_state();
                return st;
            }
        } else if (!cfg.allow_missing_scene) {
            reset_session_state();
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Scene file not found: " + scene_path_.string()));
        } else {
            // Session opened an initially nonexistent scene path: record the empty starting
            // document as the 3-way merge base and enforce MustBeAbsent on first save.
            base_doc_ = doc_;
            base_revision_ = scene::SceneRevision{};
            has_base_doc_ = true;
            disk_base_state_ = SessionDiskBaseState::Absent;
        }
        if (attach_recovery_journal_) {
            editor::RecoveryJournalOptions rj_opts{};
            rj_opts.scene_path = scene_path_;
            rj_opts.recovery_dir = recovery_dir_;
            editor::RecoveryPlan prior_plan{};
            if (auto rj_st = recovery_journal_.open(
                    rj_opts, doc_, base_revision_,
                    disk_base_state_ == SessionDiskBaseState::Absent, &prior_plan); rj_st) {
                if (prior_plan.status.unclean_shutdown && prior_plan.status.recovery_available) {
                    pending_recovery_plan_ = std::move(prior_plan);
                }
            }
        }
    }

    initialized_ = true;
    return {};
}

void AuthoringSession::shutdown() noexcept {
    reset_session_state();
    gpu_backend_.reset();
}

std::filesystem::path AuthoringSession::resolve_base_dir() const {
    if (!scene_path_.empty() && scene_path_.has_parent_path()) {
        return scene_path_.parent_path();
    }
    if (!project_dir_.empty()) {
        return project_dir_;
    }
    return std::filesystem::current_path();
}

void AuthoringSession::ensure_asset_database() {
    std::filesystem::path root = !project_dir_.empty() ? project_dir_ : resolve_base_dir();
    std::error_code ec;
    if (!root.empty() && root.has_parent_path()) {
        const std::filesystem::path parent = root.parent_path();
        if (root.filename() == "scenes" &&
            (std::filesystem::exists(parent / "assets", ec) ||
             std::filesystem::exists(parent / "prefabs", ec))) {
            root = parent;
        }
    }
    if (root.empty() || !std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
        return;
    }
    asset_db_.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    asset_db_.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    asset_db_.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    if (asset_db_.scan(root, false)) {
        edit_assets_.set_asset_database(&asset_db_);
    }
}

editor::EditorCommandContext AuthoringSession::make_command_context() {
    editor::EditorCommandContext ctx{};
    ctx.doc = &doc_;
    ctx.world = &edit_world_;
    ctx.assets = &edit_assets_;
    ctx.entity_map = &edit_entity_map_;
    ctx.base_dir = resolve_base_dir();
    ctx.commit_doc = [this](const scene::SceneDocument& next_doc) -> Status {
        return rebuild_edit_world_from_doc(next_doc, edit_verify_external_deps_);
    };
    return ctx;
}

void AuthoringSession::sync_edit_physics_from_world() {
    edit_physics_.clear();
    edit_physics_.set_gravity(Vec3(doc_.settings.gravity));
    edit_world_.each<ecs::RigidBodyDescComponent>([&](ecs::Entity, ecs::RigidBodyDescComponent& rb) {
        rb.body_handle = physics::kInvalidBody;
    });
    edit_physics_.sync_from_ecs(edit_world_);
}

Status AuthoringSession::rebuild_edit_world_from_doc(const scene::SceneDocument& next_doc,
                                                     bool verify_external_deps) {
    ensure_asset_database();
    auto staged = scene::StagedScene::stage_document(next_doc, edit_assets_, resolve_base_dir(), verify_external_deps);
    if (!staged) {
        return std::unexpected(staged.error());
    }
    scene::ReconcileOptions ropts{};
    ropts.preserve_cameras = false;
    ropts.update_lights = true;
    if (auto st = staged->commit_reconcile(doc_, edit_world_, edit_entity_map_, ropts); !st) {
        return st;
    }
    edit_verify_external_deps_ = verify_external_deps;
    ecs::propagate_transforms(edit_world_);
    sync_edit_physics_from_world();
    return {};
}

void AuthoringSession::rebuild_ui_context(ui::UiContext& ctx,
                                          assets::AssetRegistry& assets,
                                          const std::vector<UiWidgetSpec>& specs,
                                          uint32_t width,
                                          uint32_t height) {
    if (specs.empty()) {
        ctx.shutdown();
        return;
    }
    if (!ctx.is_initialized()) {
        if (!ctx.init()) {
            return;
        }
    } else {
        ctx.clear_widgets();
    }
    ctx.scaler().reference_resolution = {static_cast<float>(width), static_cast<float>(height)};
    ctx.scaler().mode = ui::ScaleMode::ScaleWithScreenMin;

    std::unordered_map<std::string, ui::UiNodeId> created;
    for (const UiWidgetSpec& sp : specs) {
        ui::UiNodeId parent_id{};
        if (!sp.parent.empty()) {
            if (auto it = created.find(sp.parent); it != created.end()) {
                parent_id = it->second;
            }
        }

        uint64_t tex_id = 0ULL;
        if (!sp.texture_uri.empty()) {
            if (auto tres = assets.load_texture(sp.texture_uri, resolve_base_dir(), true)) {
                tex_id = *tres;
            }
        }

        ui::UiNodeId nid{};
        if (sp.kind == "label") {
            nid = ctx.tree().create_label(sp.name, sp.text, sp.font_size, parent_id);
        } else if (sp.kind == "button") {
            nid = ctx.tree().create_button(sp.name, sp.text, parent_id);
        } else if (sp.kind == "slider") {
            nid = ctx.tree().create_slider(sp.name, sp.min_value, sp.max_value, sp.value, parent_id);
        } else if (sp.kind == "toggle") {
            nid = ctx.tree().create_toggle(sp.name, sp.text, sp.checked, parent_id);
        } else if (sp.kind == "progress_bar") {
            nid = ctx.tree().create_progress_bar(sp.name, sp.value, parent_id);
        } else if (sp.kind == "image") {
            nid = ctx.tree().create_image(sp.name, tex_id, parent_id);
        } else if (sp.kind == "nineslice") {
            ui::UiNineSlice ns{};
            ns.texture_id = tex_id;
            ns.border_px = {10.0f, 10.0f, 10.0f, 10.0f};
            ns.border_uv = {0.25f, 0.25f, 0.25f, 0.25f};
            ns.tint = ui::UiColor{sp.color.x, sp.color.y, sp.color.z, sp.color.w};
            nid = ctx.tree().create_nineslice(sp.name, ns, parent_id);
        } else {
            nid = ctx.tree().create_panel(sp.name, parent_id);
        }

        if (auto* n = ctx.tree().get(nid)) {
            n->layout.offset_min = sp.pos;
            if (sp.kind != "label" || (sp.size.x > 0.0f && sp.size.y > 0.0f)) {
                n->layout.size = sp.size;
            }
            n->layout.anchor_min = sp.anchor_min;
            n->layout.anchor_max = sp.anchor_max;
            n->layout.pivot = sp.pivot;
            n->layout.z_order = sp.z_order;
            n->visible = sp.visible;
            if (sp.kind == "label") {
                n->style.text_color = ui::UiColor{sp.color.x, sp.color.y, sp.color.z, sp.color.w};
            } else if (sp.kind == "image") {
                n->tint = ui::UiColor{sp.color.x, sp.color.y, sp.color.z, sp.color.w};
            } else if (sp.kind == "progress_bar") {
                n->style.fill_color = ui::UiColor{sp.color.x, sp.color.y, sp.color.z, sp.color.w};
                n->text = sp.text;
                n->font_size = sp.font_size;
            } else {
                n->style.bg_color = ui::UiColor{sp.color.x, sp.color.y, sp.color.z, sp.color.w};
            }
        }
        created.emplace(sp.name, nid);
    }
    ctx.layout_and_build(width, height);
}

std::string AuthoringSession::entity_name_for(const ecs::World& world, ecs::Entity e) const {
    if (!e.is_valid()) return {};
    if (const auto* nc = world.get<ecs::NameComponent>(e)) {
        return nc->name;
    }
    return std::format("entity_{}", e.index);
}

Status AuthoringSession::load_scene(const std::filesystem::path& path) {
    if (play_.active) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot load scene while in Play mode"));
    }
    auto loaded = scene::load_stscene(path);
    if (!loaded) return std::unexpected(loaded.error());

    const std::filesystem::path prev_path = scene_path_;
    scene_path_ = path;
    if (project_dir_.empty() && path.has_parent_path()) {
        project_dir_ = path.parent_path();
    }

    if (auto st = rebuild_edit_world_from_doc(*loaded, true); !st) {
        scene_path_ = prev_path;
        return st;
    }
    base_doc_ = doc_;
    base_revision_ = scene::compute_scene_revision(doc_);
    has_base_doc_ = true;
    disk_base_state_ = SessionDiskBaseState::KnownRevision;
    undo_stack_.clear();
    initialized_ = true;
    return {};
}

Status AuthoringSession::load_scene_document(const scene::SceneDocument& doc,
                                             const std::filesystem::path& base_dir) {
    if (play_.active) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot load scene while in Play mode"));
    }
    if (!base_dir.empty()) {
        project_dir_ = base_dir;
    }
    if (auto st = rebuild_edit_world_from_doc(doc, true); !st) {
        return st;
    }
    if (scene_path_.empty()) {
        base_doc_ = doc_;
        base_revision_ = scene::SceneRevision{};
        has_base_doc_ = true;
        disk_base_state_ = SessionDiskBaseState::Unbound;
    }
    undo_stack_.clear();
    initialized_ = true;
    return {};
}

scene::SceneWriteCondition AuthoringSession::default_write_condition_for_path(
    const std::filesystem::path& target,
    std::string_view explicit_expected_rev,
    bool force) const {
    if (force) {
        return scene::SceneWriteCondition::force_replace();
    }
    if (!explicit_expected_rev.empty()) {
        return scene::SceneWriteCondition::expected(explicit_expected_rev);
    }
    if (paths_match_scene_target(target, scene_path_) &&
        disk_base_state_ == SessionDiskBaseState::KnownRevision &&
        base_revision_.valid()) {
        return scene::SceneWriteCondition::expected(base_revision_.token);
    }
    return scene::SceneWriteCondition::must_be_absent();
}

Status AuthoringSession::save_scene(const std::filesystem::path& path,
                                    const scene::SceneWriteCondition& condition,
                                    scene::SaveConflictInfo* out_conflict) {
    const std::filesystem::path target = path.empty() ? scene_path_ : path;
    if (auto pst = verify_scene_target_parent_exists(target); !pst) {
        return pst;
    }
    scene::SceneRevision new_rev{};
    if (auto st = scene::save_stscene_atomic(target, doc_, condition, &new_rev, out_conflict, lock_options_); !st) {
        return st;
    }
    scene_path_ = target;
    base_doc_ = doc_;
    base_revision_ = new_rev;
    has_base_doc_ = true;
    disk_base_state_ = SessionDiskBaseState::KnownRevision;
    if (recovery_journal_.is_open() && paths_match_scene_target(target, recovery_journal_.scene_path())) {
        (void)recovery_journal_.record_save_checkpoint(doc_, new_rev);
        pending_recovery_plan_.reset();
    }
    return {};
}

Status AuthoringSession::save_scene(const std::filesystem::path& path,
                                    std::string_view expected_disk_rev,
                                    bool force) {
    const std::filesystem::path target = path.empty() ? scene_path_ : path;
    const scene::SceneWriteCondition condition =
        default_write_condition_for_path(target, expected_disk_rev, force);
    return save_scene(target, condition, nullptr);
}

Result<scene::SceneMergeResult> AuthoringSession::merge_with_disk_and_save(
    const std::filesystem::path& path) {
    if (play_.active) {
        return std::unexpected(make_error(
            ErrorCode::EditorError,
            "Cannot merge and save scene while in Play mode; stop Play mode first"));
    }
    const std::filesystem::path target = path.empty() ? scene_path_ : path;
    if (auto pst = verify_scene_target_parent_exists(target); !pst) {
        return std::unexpected(pst.error());
    }

    auto lock_res = scene::SceneFileLock::acquire(target, lock_options_);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    std::error_code sym_ec;
    const auto sym_st = std::filesystem::symlink_status(target, sym_ec);
    const bool sym_not_found = (sym_st.type() == std::filesystem::file_type::not_found);
    if (sym_ec && !sym_not_found) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed checking scene existence: " + sym_ec.message()));
    }
    const bool disk_exists = !sym_not_found;
    if (disk_exists) {
        std::error_code dir_ec;
        if (std::filesystem::is_directory(target, dir_ec) && !dir_ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Target scene path is a directory: " + target.string()));
        }
    }

    if (!disk_exists) {
        scene::SceneRevision saved_rev{};
        if (auto st = scene::save_stscene_atomic_locked(
                *lock_res, target, doc_, scene::SceneWriteCondition::must_be_absent(), &saved_rev); !st) {
            return std::unexpected(st.error());
        }
        scene_path_ = target;
        base_doc_ = doc_;
        base_revision_ = saved_rev;
        has_base_doc_ = true;
        disk_base_state_ = SessionDiskBaseState::KnownRevision;
        scene::SceneMergeResult clean{};
        clean.merged_doc = doc_;
        return clean;
    }

    const DiskFileSnapshot prev_disk = capture_disk_file_snapshot(target);
    auto disk_doc = scene::load_stscene(target);
    if (!disk_doc) {
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            "Cannot 3-way merge against unparseable scene on disk: " + target.string()));
    }
    const scene::SceneRevision disk_rev = scene::compute_scene_revision(*disk_doc);

    scene::SceneDocument empty_base{};
    empty_base.schema_version = scene::kCurrentSceneSchemaVersion;
    empty_base.name = (doc_.name == disk_doc->name) ? doc_.name : std::string("Untitled");
    const bool base_matches_target =
        has_base_doc_ &&
        disk_base_state_ != SessionDiskBaseState::Unbound &&
        paths_match_scene_target(target, scene_path_);
    const scene::SceneDocument& merge_base = base_matches_target ? base_doc_ : empty_base;

    scene::SceneMergeResult merge_res = scene::merge_scene_documents(merge_base, doc_, *disk_doc);
    if (!merge_res.has_conflicts()) {
        if (auto vst = scene::validate_scene(merge_res.merged_doc); !vst) {
            merge_res.conflicts.push_back(scene::SceneMergeConflict{
                "<scene>", "validation", "", vst.error().message, disk_rev.token});
        }
    }
    if (merge_res.has_conflicts()) {
        return merge_res;
    }

    ensure_asset_database();
    auto staged = scene::StagedScene::stage_document(
        merge_res.merged_doc, edit_assets_, resolve_base_dir(), edit_verify_external_deps_);
    if (!staged) {
        return std::unexpected(staged.error());
    }
    staged->rollback();

    scene::SceneRevision saved_rev{};
    if (auto st = scene::save_stscene_atomic_locked(
            *lock_res, target, merge_res.merged_doc,
            scene::SceneWriteCondition::expected(disk_rev.token), &saved_rev); !st) {
        return std::unexpected(st.error());
    }

    if (auto st = rebuild_edit_world_from_doc(merge_res.merged_doc, edit_verify_external_deps_); !st) {
        restore_disk_file_snapshot_locked(*lock_res, target, prev_disk);
        return std::unexpected(st.error());
    }

    // Clear pre-merge undo/redo history so subsequent undo/redo cannot revert to a stale
    // pre-merge snapshot and silently erase merged disk entities.
    undo_stack_.clear();
    scene_path_ = target;
    base_doc_ = doc_;
    base_revision_ = saved_rev;
    has_base_doc_ = true;
    disk_base_state_ = SessionDiskBaseState::KnownRevision;
    return merge_res;
}

// ============================================================================
// Tool Definitions & Dispatch
// ============================================================================

std::vector<ToolDefinition> AuthoringSession::tool_definitions() {
    std::vector<ToolDefinition> defs;
    defs.reserve(32u);

    {
        JsonValue p = JsonValue::make_object();
        p.set("name", make_schema_prop("string", "Exact entity or prefab instance name filter"));
        p.set("name_contains", make_schema_prop("string", "Substring filter on entity/prefab name"));
        p.set("id", make_schema_prop("string", "Persistent EntityId UUID filter"));
        p.set("component", make_schema_prop("string", "Component filter (built-in or reflected plugin component name)"));
        p.set("prefab", make_schema_prop("string", "Prefab instance name or URI substring filter"));
        p.set("bounds_min", make_schema_prop("array", "Minimum [x,y,z] world bounds filter"));
        p.set("bounds_max", make_schema_prop("array", "Maximum [x,y,z] world bounds filter"));
        p.set("include_cameras", make_schema_prop("boolean", "Include scene cameras (default true)"));
        p.set("include_lights", make_schema_prop("boolean", "Include scene lights (default true)"));
        p.set("include_hierarchy", make_schema_prop("boolean", "Include parent->children hierarchy map (default true)"));
        p.set("include_reflected", make_schema_prop("boolean", "Include reflected built-in and plugin component properties per entity (default false)"));
        defs.push_back({"scene.query", "Query entities, components, cameras, lights, prefabs, and hierarchy in the current scene", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("ops", make_schema_prop("array", "Atomic batch of patch operations (add, remove, set, set_property, reset_property, reset_component, add_component, remove_component, reparent, add_prefab_instance, remove_prefab_instance, set_prefab_override, add_camera, remove_camera, add_light, remove_light, set_settings, add_ui, remove_ui, clear_ui)"));
        p.set("label", make_schema_prop("string", "UndoStack command label"));
        p.set("dry_run", make_schema_prop("boolean", "Validate and stage patch without mutating live scene or UndoStack"));
        p.set("save", make_schema_prop("boolean", "Save scene to disk after successful commit"));
        p.set("expected_revision", make_schema_prop("string", "Optional optimistic concurrency revision token (rev:<16-hex>)"));
        p.set("conflict_policy", make_schema_prop("string", "Conflict handling policy: fail (default) | merge | force"));
        p.set("verify_external_deps", make_schema_prop("boolean", "Verify external asset URIs exist during staging (default true)"));
        defs.push_back({"scene.patch", "Apply multiple scene edits atomically via StagedScene and push a single UndoStack command", make_tool_schema(std::move(p), {"ops"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("against", make_schema_prop("string", "Diff baseline: disk | checkpoint | file | patch"));
        p.set("checkpoint", make_schema_prop("string", "Named checkpoint when against=checkpoint"));
        p.set("path", make_schema_prop("string", "Other .stscene file path when against=file"));
        p.set("ops", make_schema_prop("array", "Proposed patch ops to preview diff when against=patch"));
        defs.push_back({"scene.diff", "Compute a semantic structural diff against disk, another file, a checkpoint, or a proposed patch", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("action", make_schema_prop("string", "Checkpoint action: restore | create | list | disk"));
        p.set("checkpoint", make_schema_prop("string", "Named checkpoint identifier for create/restore"));
        p.set("save", make_schema_prop("boolean", "Persist restored checkpoint atomically to disk (defaults to session auto_save)"));
        defs.push_back({"scene.rollback", "Create, list, or restore named scene checkpoints or revert cleanly to disk via StagedScene", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to .gltf/.glb or project asset file"));
        p.set("out_dir", make_schema_prop("string", "Output directory for cooked assets and generated prefab/scene"));
        p.set("target", make_schema_prop("string", "glTF import target: prefab | scene (default prefab)"));
        p.set("name", make_schema_prop("string", "Override imported asset/prefab name"));
        p.set("compression", make_schema_prop("string", "Texture compression: none | bc1 | bc3 | bc5"));
        p.set("preserve_overrides", make_schema_prop("boolean", "3-way merge preserving Stratum-authored components & overrides on reimport (default false)"));
        p.set("extract_colliders", make_schema_prop("boolean", "Convert UBX_/USP_/UCP_/UCX_ proxy nodes into ScenePhysics (default true)"));
        p.set("cook", make_schema_prop("boolean", "Also cook imported scene assets into cache"));
        defs.push_back({"asset.import", "Import glTF/GLB or scan project assets via AssetDatabase, writing .stmeta UUIDs and cooked assets", make_tool_schema(std::move(p), {"path"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("out_path", make_schema_prop("string", "Destination binary .glb output path"));
        p.set("scene_path", make_schema_prop("string", "Optional .stscene path to export (defaults to active session scene)"));
        p.set("entities", make_schema_prop("array", "Optional array of entity names to export as selected subtrees"));
        p.set("include_colliders", make_schema_prop("boolean", "Emit UBX_/USP_/UCP_ collider proxy nodes for ScenePhysics (default true)"));
        p.set("embed_textures", make_schema_prop("boolean", "Embed PNG-encoded textures in GLB BIN chunk (default true)"));
        p.set("include_cameras", make_schema_prop("boolean", "Include scene cameras (default true for full scene export)"));
        p.set("include_lights", make_schema_prop("boolean", "Include KHR_lights_punctual lights (default true for full scene export)"));
        p.set("include_stratum_extras", make_schema_prop("boolean", "Embed extras.stratum metadata (entity_id, material_graph_uri, anim_graph_uri, prefab_uri, scene_revision; default true)"));
        defs.push_back({"asset.export_gltf", "Export the active .stscene or selected entity subtrees to deterministic binary GLB 2.0 with embedded PNGs, PBR extensions, colliders, and extras.stratum", make_tool_schema(std::move(p), {"out_path"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to source .glb or .gltf asset"));
        p.set("out_dir", make_schema_prop("string", "Optional output directory (defaults to active scene dir or project dir)"));
        p.set("target", make_schema_prop("string", "Target document type: scene | prefab (default scene)"));
        p.set("name", make_schema_prop("string", "Optional asset name override"));
        p.set("preserve_overrides", make_schema_prop("boolean", "3-way override-preserving merge keeping Stratum-authored components & EntityIds (default true)"));
        p.set("extract_colliders", make_schema_prop("boolean", "Convert UBX_/USP_/UCP_/UCX_ proxy nodes to ScenePhysics (default true)"));
        p.set("apply", make_schema_prop("boolean", "If false (default), dry-run diff preview only; if true, execute undoable reimport into active scene or target file"));
        p.set("save", make_schema_prop("boolean", "Persist active scene to disk under lock + revision CAS (defaults to session auto_save)"));
        p.set("expected_revision", make_schema_prop("string", "Optional optimistic concurrency revision token (rev:<16-hex>)"));
        p.set("conflict_policy", make_schema_prop("string", "Conflict handling policy: fail (default) | force"));
        defs.push_back({"asset.reimport_diff", "Preview (or undoably apply) a 3-way override-preserving glTF/GLB reimport diff reporting added/removed/updated entities, collider/material changes, and preserved Stratum overrides", make_tool_schema(std::move(p), {"path"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("stop", make_schema_prop("boolean", "Exit isolated Play mode and preserve authoring SceneDocument untouched"));
        p.set("time_scale", make_schema_prop("number", "SimulationClock time scale (default 1.0)"));
        p.set("fixed_dt", make_schema_prop("number", "Fixed simulation step in seconds (default 1/60)"));
        p.set("paused", make_schema_prop("boolean", "Pause/unpause simulation clock"));
        p.set("target_tick", make_schema_prop("integer", "Optional hard fixed-tick ceiling (simulation never advances past this tick)"));
        p.set("record_replay", make_schema_prop("string", "Optional output .streplay path to record deterministic simulation replay"));
        p.set("enable_gameplay_debugger", make_schema_prop("boolean", "Enable opt-in causal gameplay trace recording during Play mode (default false, zero overhead when off)"));
        p.set("gameplay_debugger_cap", make_schema_prop("integer", "Optional event ring capacity in [1, 65536] when enable_gameplay_debugger is true (default 4096)"));
        defs.push_back({"runtime.play", "Enter or exit isolated Play mode without mutating the authoring SceneDocument", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("ticks", make_schema_prop("integer", "Exact number of fixed simulation ticks to advance (default 1)"));
        p.set("dt", make_schema_prop("number", "Optional frame delta seconds stepped via SimulationClock instead of fixed tick count"));
        p.set("max_ticks", make_schema_prop("integer", "Optional per-call maximum fixed ticks budget when stepping via dt"));
        p.set("target_tick", make_schema_prop("integer", "Optional updated hard fixed-tick ceiling (null clears the ceiling)"));
        p.set("inputs", make_schema_prop("array", "Optional synthetic inputs (action, key, axis, mouse, entity move_vel/force/impulse)"));
        p.set("time_scale", make_schema_prop("number", "Optional updated time_scale"));
        p.set("paused", make_schema_prop("boolean", "Optional updated paused flag"));
        defs.push_back({"runtime.step", "Advance deterministic fixed simulation ticks with optional synthetic inputs and return state hash", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("entity", make_schema_prop("string", "Optional single entity name filter"));
        p.set("include_physics", make_schema_prop("boolean", "Include physics stats and contact/trigger events (default true)"));
        p.set("include_ui", make_schema_prop("boolean", "Include runtime UI tree & draw stats (default true)"));
        p.set("include_memory", make_schema_prop("boolean", "Include MemoryTracker per-tag bytes (default true)"));
        p.set("include_scheduler", make_schema_prop("boolean", "Include ECS SystemScheduler DAG phases, parallel waves, access sets, and timings (default true)"));
        p.set("include_scheduler_dot", make_schema_prop("boolean", "Include Graphviz DOT string for the compiled ECS SystemScheduler DAG (default false)"));
        p.set("include_residency", make_schema_prop("boolean", "Include AssetResidencyManager budget, usage, eviction, reload, and thrash stats (default true)"));
        defs.push_back({"runtime.inspect", "Inspect live ECS transforms/velocities/components, scheduler DAG, asset residency, physics events, UI state, and MemoryTracker bytes", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("assertions", make_schema_prop("array", "Array of declarative assertions (entity_exists, entity_count_eq, pos_near, vel_near, grounded, contact_occurred, trigger_occurred, live_bytes_zero, state_hash_eq)"));
        defs.push_back({"runtime.assert", "Evaluate declarative gameplay/simulation assertions and return pass/fail breakdown", make_tool_schema(std::move(p), {"assertions"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("out_path", make_schema_prop("string", "Output P6 PPM path"));
        p.set("camera", make_schema_prop("string", "Optional scene camera name"));
        p.set("pos", make_schema_prop("array", "Optional custom camera world position [x,y,z]"));
        p.set("look_at", make_schema_prop("array", "Optional custom camera look_at target [x,y,z]"));
        p.set("fov", make_schema_prop("number", "Optional custom camera vertical FOV in degrees"));
        p.set("width", make_schema_prop("integer", "Render width in pixels (default 640)"));
        p.set("height", make_schema_prop("integer", "Render height in pixels (default 480)"));
        p.set("nextgen", make_schema_prop("boolean", "Enable Next-Gen PBR rendering pipeline"));
        p.set("debug_view", make_schema_prop("string", "Optional DebugViewMode: lit|wireframe|normals|roughness|metallic|albedo|depth|shadow_cascades|overdraw|meshlet_clusters|ddgi_probes|shader_complexity|reactive_mask"));
        p.set("debug_overlays", make_schema_prop("array", "Optional array of 3D debug overlays: physics|nav|ai|lights|ddgi|cells"));
        p.set("reference_path", make_schema_prop("string", "Optional reference PPM path for SSIM/PSNR/MAE visual diff"));
        p.set("diff_out_path", make_schema_prop("string", "Optional path to write amplified visual diff PPM"));
        defs.push_back({"render.capture", "Capture a headless Vulkan camera view to PPM with optional SSIM/PSNR visual diff", make_tool_schema(std::move(p), {"out_path"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("gpu", make_schema_prop("string", "Optional Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or device name substring)"));
        p.set("nextgen", make_schema_prop("boolean", "Probe capabilities under Next-Gen PBR rendering configuration (default false)"));
        p.set("p3_all", make_schema_prop("boolean", "Probe capabilities under full Phase 3 rendering configuration (VGeo, VT, RT, Upscaler; default false)"));
        p.set("prefer_mesh_shaders", make_schema_prop("boolean", "Prefer VK_EXT_mesh_shader over compute+indirect fallback during probe (default true)"));
        p.set("upscaler_backend", make_schema_prop("string", "Upscaler backend to probe when p3_all=true or probe_frames>0: auto|native_tsr|dlss|fsr|xess|plugin (default auto)"));
        p.set("upscaler_quality", make_schema_prop("string", "Upscaler quality preset when p3_all=true or probe_frames>0: native_aa|ultra_quality|quality|balanced|performance|ultra_performance (default quality)"));
        p.set("upscaler_circuit_breaker_threshold", make_schema_prop("integer", "Consecutive upscaler dispatch failures before latching NativeTSR circuit breaker (default 1)"));
        p.set("probe_frames", make_schema_prop("integer", "Optional number of headless frames (0..16) to execute during probe to populate live upscaler dispatch & recovery telemetry (default 0)"));
        p.set("enable_sync_validation", make_schema_prop("boolean", "Request Vulkan synchronization validation during probe (default false)"));
        defs.push_back({"render.capabilities", "Return structured HardwareFeatureReport across all 13 feature tracks, enumerated Vulkan devices, RHI backends, and active-vs-fallback paths", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("backend", make_schema_prop("string", "Target backend(s): all|vulkan|opengl|software (default 'all' when GPU attached, 'software' in CPU-only mode)"));
        p.set("all_gpus", make_schema_prop("boolean", "Validate every eligible Vulkan GPU and compute cross-GPU PSNR/SSIM visual parity (default false)"));
        p.set("gpu", make_schema_prop("string", "Optional Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or device name substring)"));
        p.set("sync_validation", make_schema_prop("boolean", "Require Khronos VVL + Vulkan Synchronization Validation (default false)"));
        p.set("strict", make_schema_prop("boolean", "Fail on any VVL error, sync hazard, pixel integrity failure, parity failure, or memory leak (default true)"));
        p.set("probe_optional_validation", make_schema_prop("boolean", "Probe Vulkan Best-Practices and GPU-Assisted validation honestly on each Vulkan GPU (default true)"));
        p.set("run_cross_gpu_parity", make_schema_prop("boolean", "Compute cross-GPU PSNR/SSIM/MAE/max-diff parity when >= 2 Vulkan GPUs are validated (default true)"));
        p.set("verify_upscaler_recovery", make_schema_prop("boolean", "Exercise live fault-injected upscaler recovery to NativeTSR during Post-FX validation (default true)"));
        p.set("width", make_schema_prop("integer", "Headless capture width in pixels (64..1920, default 256)"));
        p.set("height", make_schema_prop("integer", "Headless capture height in pixels (64..1080, default 144)"));
        p.set("features", make_schema_prop("array", "Optional subset of validation feature IDs to execute (empty runs all 9 cases across all 8 domains)"));
        p.set("save_captures_dir", make_schema_prop("string", "Optional directory to write rendered PNG captures and cross-GPU diff heatmaps"));
        p.set("output_report_path", make_schema_prop("string", "Optional file path to persist structured JSON validation report"));
        p.set("project_root", make_schema_prop("string", "Optional repository/project root override for demo scene discovery"));
        defs.push_back({"render.validate_hardware", "Execute comprehensive hardware rendering validation across Vulkan GPU0/GPU1, OpenGL 4.6, and Software RHI with Khronos VVL+SyncVal, HDR NaN/Inf & pixel integrity checks, cross-GPU PSNR/SSIM parity, and exact zero-leak teardown (honestly runs Software validation in CPU-only builds)", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("include_bodies", make_schema_prop("boolean", "Include rigid body dump with AABBs & sleep state (default true)"));
        p.set("include_joints", make_schema_prop("boolean", "Include active joints dump (default true)"));
        p.set("include_events", make_schema_prop("boolean", "Include contact/trigger events (default true)"));
        p.set("include_controllers", make_schema_prop("boolean", "Include character controller state (default true)"));
        p.set("raycast", make_schema_prop("object", "Optional on-demand raycast query {origin, dir, max_dist, layer_mask?, include_triggers?}"));
        p.set("sweep", make_schema_prop("object", "Optional on-demand sweep_shape query {shape, radius?, half_extents?, half_height?, start_pos, dir, max_dist}"));
        p.set("overlap", make_schema_prop("object", "Optional on-demand overlap_shape query {shape, radius?, half_extents?, half_height?, pos}"));
        defs.push_back({"physics.debug", "Dump bodies, AABBs, sleep/islands, contacts, triggers, joints, controllers, and run raycast/sweep/overlap queries", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("frames", make_schema_prop("integer", "Number of frames to profile, 1-300 (default 40). hardware_budget can only pass on a GPU capture with at least 30 rendered frames, and 30 GPU-timed frames for GPU limits; GPU timings start about 2 frames late"));
        p.set("width", make_schema_prop("integer", "GPU profile render width (default 640)"));
        p.set("height", make_schema_prop("integer", "GPU profile render height (default 480)"));
        p.set("nextgen", make_schema_prop("boolean", "Use Next-Gen GPU pipeline if GPU active"));
        p.set("include_gpu", make_schema_prop("boolean", "Capture Vulkan FrameStats & VramStats when GPU backend available (default true)"));
        p.set("include_scheduler_dot", make_schema_prop("boolean", "Include Graphviz DOT string for the compiled ECS SystemScheduler DAG (default false)"));
        p.set("export_chrome_trace_path", make_schema_prop("string", "Optional path to export Perfetto/Chrome Trace JSON (.json)"));
        p.set("budget_scene", make_schema_prop("string", "Optional scene budget key to evaluate against matched hardware profile (defaults to active scene name or '*' wildcard)"));
        p.set("budget_dir", make_schema_prop("string", "Optional directory containing hardware performance budget JSON profiles"));
        p.set("budget_file", make_schema_prop("string", "Optional explicit hardware performance budget JSON profile file"));
        defs.push_back({"profiler.capture", "Capture N-frame hierarchical CPU zones, ECS SystemScheduler DAG report, asset residency budgets/stats, pipeline & shader cache telemetry, Vulkan per-pass GPU timestamps, MemoryTracker per-tag breakdown, VRAM, RSS, matched hardware performance regression budget pass/fail + headroom, and optional Chrome Trace JSON", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("width", make_schema_prop("integer", "Render width for frame capture (default 640)"));
        p.set("height", make_schema_prop("integer", "Render height for frame capture (default 480)"));
        p.set("nextgen", make_schema_prop("boolean", "Use Next-Gen GPU pipeline if GPU active (default false)"));
        p.set("p3_all", make_schema_prop("boolean", "Enable full Phase 3 GPU stack including temporal upscaling (default false)"));
        p.set("enable_upscaling", make_schema_prop("boolean", "Enable temporal upscaling during frame capture (default false; implied by p3_all or upscaler_backend)"));
        p.set("upscaler_backend", make_schema_prop("string", "Optional upscaler backend override: auto|native_tsr|dlss|fsr|xess|plugin"));
        p.set("upscaler_quality", make_schema_prop("string", "Optional upscaler quality preset: native_aa|ultra_quality|quality|balanced|performance|ultra_performance"));
        p.set("upscaler_circuit_breaker_threshold", make_schema_prop("integer", "Consecutive upscaler dispatch failures before latching NativeTSR circuit breaker (default 1)"));
        p.set("warmup_frames", make_schema_prop("integer", "Number of warmup frames before the captured frame (0..16, default 1)"));
        p.set("include_gpu", make_schema_prop("boolean", "Capture live Vulkan RenderGraph passes/barriers/lifetimes/GPU timestamps when available (default true)"));
        p.set("include_culled_passes", make_schema_prop("boolean", "Include culled RenderGraph passes in output (default true)"));
        p.set("capture_pass_previews", make_schema_prop("boolean", "Export intermediate pass attachment preview PNGs (default false)"));
        p.set("pass_preview_dir", make_schema_prop("string", "Directory for pass preview PNGs when capture_pass_previews=true"));
        p.set("preview_passes", make_schema_prop("array", "Optional list of pass/attachment names to preview (e.g. Shadow, PBR, Tonemap)"));
        p.set("export_json_path", make_schema_prop("string", "Optional file path to write deterministic frame capture JSON"));
        p.set("export_chrome_trace_path", make_schema_prop("string", "Optional file path to write Chrome Trace / Perfetto JSON"));
        p.set("gpu", make_schema_prop("string", "Optional Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)"));
        defs.push_back({"profiler.frame_capture", "Capture a single-frame integrated CPU/GPU frame debugger report: ordered RenderGraph passes with dependencies, reads/writes, explicit Sync2 barriers, draw/dispatch/triangle/pipeline-bind counts, GPU & CPU timings, transient resource lifetimes & aliasing savings, hierarchical CPU flame graph, memory snapshot, and optional pass preview PNGs", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("label", make_schema_prop("string", "Optional snapshot label (default snapshot)"));
        p.set("save_as", make_schema_prop("string", "Optional baseline key to store this snapshot under for future delta diffs"));
        p.set("diff_against", make_schema_prop("string", "Optional previously saved baseline key to compute exact per-tag CPU & GPU growth/leak deltas"));
        p.set("include_gpu", make_schema_prop("boolean", "Include live Vulkan GpuAllocator slab/category VRAM breakdown when GPU backend available (default false)"));
        p.set("width", make_schema_prop("integer", "Render width when include_gpu=true (default 320)"));
        p.set("height", make_schema_prop("integer", "Render height when include_gpu=true (default 240)"));
        p.set("nextgen", make_schema_prop("boolean", "Use Next-Gen GPU pipeline when include_gpu=true (default false)"));
        p.set("gpu", make_schema_prop("string", "Optional Vulkan GPU selector when include_gpu=true"));
        p.set("clear_baselines", make_schema_prop("boolean", "Clear all stored memory snapshot baselines before capturing (default false)"));
        defs.push_back({"memory.snapshot", "Capture live CPU MemoryTracker tag breakdown, process RSS/HWM, optional GPU GpuAllocator slab utilization/fragmentation & VRAM category breakdown, AssetResidencyManager budgets & top resident assets, with named baseline storage and delta leak diff mode", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("direction", make_schema_prop("string", "undo | redo (default undo)"));
        p.set("steps", make_schema_prop("integer", "Number of undo/redo steps to execute (default 1)"));
        p.set("save", make_schema_prop("boolean", "Persist resulting scene atomically to disk (defaults to session auto_save)"));
        defs.push_back({"editor.undo", "Execute UndoStack undo or redo operations and return stack depth and labels", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("scene_path", make_schema_prop("string", "Optional canonical .stscene path (defaults to active session scene)"));
        p.set("recovery_dir", make_schema_prop("string", "Optional override recovery journal store directory"));
        defs.push_back({"editor.journal_status", "Inspect Editor write-ahead recovery journal (WAL), crash sentinel, live peer lock, autosave snapshot, revision divergence, 3-way merge readiness, and undo/redo depths", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("action", make_schema_prop("string", "Recovery action: apply (default) | merge | discard | status"));
        p.set("scene_path", make_schema_prop("string", "Optional canonical .stscene path (defaults to active session scene)"));
        p.set("recovery_dir", make_schema_prop("string", "Optional override recovery journal store directory"));
        p.set("save", make_schema_prop("boolean", "Persist recovered scene to canonical .stscene on disk (default false for active session, true for external scene_path)"));
        p.set("force", make_schema_prop("boolean", "Force recovery override when canonical scene diverged or merge has field conflicts (default false)"));
        defs.push_back({"editor.recover", "Apply, 3-way merge, inspect, or discard Editor crash recovery journal restoring both exact SceneDocument and Undo/Redo stack", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("scene_path", make_schema_prop("string", "Optional .stscene path (defaults to active scene)"));
        p.set("out_dir", make_schema_prop("string", "Output directory for relocatable standalone bundle"));
        p.set("cache_dir", make_schema_prop("string", "Optional persistent cook cache directory"));
        p.set("compression", make_schema_prop("string", "Texture compression override: none | bc1 | bc3 | bc5"));
        p.set("incremental", make_schema_prop("boolean", "Use SHA-256 dependency-tracked incremental cooking (default true)"));
        p.set("check_deps", make_schema_prop("boolean", "Run SHA-256 asset dependency graph diagnostics before packaging (default true)"));
        p.set("strict_deps", make_schema_prop("boolean", "Fail packaging if any missing asset dependencies are detected (default false)"));
        p.set("find_orphans", make_schema_prop("boolean", "Include unreachable project orphan asset paths in dependency_graph.orphans (default false)"));
        p.set("force_recook", make_schema_prop("boolean", "Force recooking all assets"));
        p.set("deploy", make_schema_prop("boolean", "Emit standalone deployment bundle with launchers, checksums, shaders, plugins & binary (default true)"));
        p.set("target", make_schema_prop("string", "Target platform launchers: auto | linux | windows | macos | all (default auto)"));
        p.set("smoke_launch", make_schema_prop("boolean", "Run headless smoke launch during deployment verification (default false)"));
        p.set("relocate_before_smoke", make_schema_prop("boolean", "Relocate bundle into isolated temp dir before smoke launch (default false)"));
        p.set("smoke_frames", make_schema_prop("integer", "Number of smoke launch frames when smoke_launch/relocate_before_smoke is enabled (default 10)"));
        p.set("smoke_backend", make_schema_prop("string", "Smoke launch RHI backend: auto | vulkan | opengl | software (default auto)"));
        defs.push_back({"project.package", "Build a relocatable standalone bundle via cmd_build, run automated deployment verification, and return manifest & verification checklist", make_tool_schema(std::move(p), {"out_dir"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to .stbp Blueprint file (or resolve from entity)"));
        p.set("entity", make_schema_prop("string", "Optional scene entity name whose attached .stbp script is inspected"));
        defs.push_back({"blueprint.inspect", "Inspect a .stbp visual Blueprint graph (variables, nodes, links, validation status, DSL)", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to .stbp Blueprint file (created if missing when create=true)"));
        p.set("entity", make_schema_prop("string", "Optional scene entity name whose attached .stbp script is edited"));
        p.set("ops", make_schema_prop("array", "Atomic batch of Blueprint edit ops (add_var, remove_var, add_node, remove_node, move_node, set_node_prop, add_link, remove_link)"));
        p.set("save", make_schema_prop("boolean", "Save validated .stbp file back to disk (default true)"));
        p.set("create", make_schema_prop("boolean", "Create a new default Blueprint if file does not yet exist (default false)"));
        defs.push_back({"blueprint.edit", "Apply atomic validated edits to a .stbp Blueprint graph (rejecting type mismatches and data cycles)", make_tool_schema(std::move(p), {"ops"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to .stbp Blueprint file"));
        p.set("entity", make_schema_prop("string", "Optional scene entity name whose attached .stbp script is compiled"));
        p.set("source", make_schema_prop("string", "Optional inline .stbp DSL or Blueprint JSON source text"));
        defs.push_back({"blueprint.compile", "Validate and compile a .stbp Blueprint into ScriptVm register bytecode and report stats/source-map", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to .stmat material graph file"));
        p.set("entity", make_schema_prop("string", "Optional scene entity name whose attached material_graph_uri is inspected"));
        p.set("source", make_schema_prop("string", "Optional inline .stmat DSL or JSON source text"));
        p.set("include_dsl", make_schema_prop("boolean", "Include canonical formatted .stmat DSL text (default false)"));
        p.set("include_nodes", make_schema_prop("boolean", "Include full node list with pins and parameters (default true)"));
        p.set("include_links", make_schema_prop("boolean", "Include graph links array (default true)"));
        defs.push_back({"material.inspect", "Inspect a .stmat v1/v2 visual material graph (nodes, links, exposed runtime parameter slots, texture dependencies, baked PBR defaults, validation status, canonical hash)", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Path to .stmat material graph file"));
        p.set("entity", make_schema_prop("string", "Optional scene entity name whose attached material_graph_uri is debugged"));
        p.set("source", make_schema_prop("string", "Optional inline .stmat DSL or JSON source text"));
        p.set("solo_node", make_schema_prop("string", "Optional node id or name to solo-preview as unlit intermediate output without mutating the graph"));
        p.set("solo_pin", make_schema_prop("string", "Optional specific output pin name when solo_node is set"));
        p.set("false_color", make_schema_prop("boolean", "Use false-color heatmap ramp for scalar solo-node previews (default false)"));
        p.set("bindless", make_schema_prop("boolean", "Compile bindless GLSL variant (default true; false emits 64-slot fallback)"));
        p.set("include_glsl", make_schema_prop("boolean", "Include generated line-mapped GLSL 460 fragment source (default false)"));
        p.set("include_line_map", make_schema_prop("boolean", "Include GLSL line -> graph node provenance map (default true)"));
        p.set("compile_spirv", make_schema_prop("boolean", "Compile generated GLSL via glslc to SPIR-V and run static complexity analysis (default true)"));
        p.set("require_spirv", make_schema_prop("boolean", "Require SPIR-V compilation to succeed; return valid=false when glslc is unavailable and no cached SPIR-V exists (default false)"));
        p.set("include_disasm", make_schema_prop("boolean", "Include pure-CPU SPIR-V disassembly output (default false)"));
        p.set("cross_target", make_schema_prop("string", "Optional multi-target cross-compile preview: glsl|hlsl|msl|wgsl|all"));
        p.set("dump_glsl_path", make_schema_prop("string", "Optional output path to write generated GLSL source"));
        defs.push_back({"material.debug", "Compile and debug a .stmat material graph: GLSL line-to-node provenance, structured node-mapped compile diagnostics, solo-node preview codegen, clean-room SPIR-V complexity analyzer (ALU/SFU/tex/branch/VGPR/heat), SPIR-V disassembly, and HLSL/MSL/WGSL previews", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Optional .stseq / .stseq.json path (falls back to active scene intro_sequence or active session sequence)"));
        p.set("source", make_schema_prop("string", "Optional inline .stseq DSL or JSON source text"));
        p.set("time_sec", make_schema_prop("number", "Evaluation timestamp in seconds for camera/post/subtitles/tracks preview (default 0.0)"));
        p.set("fps", make_schema_prop("integer", "Timecode FPS for MM:SS:FF formatting (24|30|60; default 24)"));
        p.set("include_document", make_schema_prop("boolean", "Include full lossless SequenceDocument JSON (default true)"));
        p.set("include_dsl", make_schema_prop("boolean", "Include formatted .stseq DSL text (default false)"));
        defs.push_back({"sequence.inspect", "Inspect a .stseq v1/v2 cinematic sequence: schema version, track counts, deterministic hash, dependencies, and pure-CPU evaluated camera/rig/post-process/subtitle/material-param/anim-blend state at time_sec", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Target .stseq / .stseq.json path to load, edit, and optionally save"));
        p.set("source", make_schema_prop("string", "Optional inline .stseq DSL or JSON source text when not loading from disk"));
        p.set("create_if_missing", make_schema_prop("boolean", "Create a new v2 sequence document if path does not exist (default false)"));
        p.set("save", make_schema_prop("boolean", "Atomically save validated edits to path via save_stseq (default true when path is set)"));
        p.set("label", make_schema_prop("string", "Optional UndoStack action label (default 'MCP sequence.edit')"));
        p.set("ops", make_schema_prop("array", "Atomic edit operations (set_meta, upsert_camera_cut, remove_camera_cut, upsert_camera_rig_key, remove_camera_rig_key, upsert_camera_rail_key, upsert_post_process_key, remove_post_process_key, upsert_material_param_key, upsert_anim_blend_key, upsert_subtitle, remove_subtitle, upsert_event_cue, auto_tangents, replace_document)"));
        defs.push_back({"sequence.edit", "Atomically edit a .stseq v2 cinematic sequence with strict validation, UndoStack ModifySequenceCommand integration, and atomic disk persistence", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Optional .stvfx JSON asset file path"));
        p.set("source", make_schema_prop("string", "Optional inline .stvfx JSON source text"));
        p.set("simulate_ticks", make_schema_prop("integer", "Optional deterministic simulation ticks to step (0..10000; default 0)"));
        p.set("dt", make_schema_prop("number", "Optional fixed timestep in seconds (default 0.0166667)"));
        p.set("ground_y", make_schema_prop("number", "Optional ground plane collision Y override"));
        p.set("include_asset", make_schema_prop("boolean", "Include full parsed .stvfx JSON object (default true)"));
        defs.push_back({"vfx.inspect", "Inspect, strictly validate (cycles/caps/overflows), and optionally simulate a .stvfx multi-stage VFX graph", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("path", make_schema_prop("string", "Target .stvfx asset path to load, edit, and optionally save atomically"));
        p.set("source", make_schema_prop("string", "Optional inline .stvfx JSON source text"));
        p.set("create_if_missing", make_schema_prop("boolean", "Create a new default .stvfx v1 asset if path does not exist (default false)"));
        p.set("save", make_schema_prop("boolean", "Atomically write validated edits to path via save_stvfx_atomic (default true when path is set)"));
        p.set("ops", make_schema_prop("array", "Atomic edit operations (set_meta, upsert_stage, remove_stage, set_stage_field, add_burst, clear_bursts, replace_asset)"));
        defs.push_back({"vfx.edit", "Atomically edit a .stvfx VFX graph with strict schema/cap/cycle validation and atomic disk persistence", make_tool_schema(std::move(p), {"ops"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("entity", make_schema_prop("string", "Entity name to trace across checkpoints and causal events"));
        p.set("trace_path", make_schema_prop("string", "Optional path to .sttrace file (defaults to active Play session trace when enabled)"));
        p.set("trace_json", make_schema_prop("string", "Optional inline .sttrace JSON string"));
        p.set("category", make_schema_prop("string", "Optional GameplayEventCategory filter (Input|PhysicsContact|Trigger|CombatHit|AiTransition|AnimState|MotionWarp|Destruction|NetworkSnapshot|SaveLoad|AssertionFailure|Custom)"));
        p.set("from_tick", make_schema_prop("integer", "Optional inclusive start fixed tick"));
        p.set("to_tick", make_schema_prop("integer", "Optional inclusive end fixed tick"));
        p.set("max_results", make_schema_prop("integer", "Maximum returned samples and events in [1, 4096] (default 256)"));
        defs.push_back({"debug.trace_entity", "Trace an entity's chronological WorldCoord3 pose/velocity timeline and causal gameplay events across ticks", make_tool_schema(std::move(p), {"entity"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("trace_path", make_schema_prop("string", "Optional path to .sttrace file (defaults to active Play session trace when enabled)"));
        p.set("trace_json", make_schema_prop("string", "Optional inline .sttrace JSON string"));
        p.set("entity", make_schema_prop("string", "Optional entity name filter (matches entity_name or peer_entity_name)"));
        p.set("category", make_schema_prop("string", "Optional GameplayEventCategory filter"));
        p.set("state_tag_contains", make_schema_prop("string", "Optional case-insensitive substring filter on state_tag/detail"));
        p.set("from_tick", make_schema_prop("integer", "Optional inclusive start fixed tick"));
        p.set("to_tick", make_schema_prop("integer", "Optional inclusive end fixed tick"));
        p.set("max_results", make_schema_prop("integer", "Maximum returned events in [1, 4096] (default 256)"));
        p.set("include_checkpoints", make_schema_prop("boolean", "Include per-tick entity checkpoints in range (default false)"));
        defs.push_back({"debug.timeline_query", "Query structured causal gameplay events and optional tick checkpoints by tick range, entity, category, or state tag", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("expected_trace_path", make_schema_prop("string", "Path to expected baseline .sttrace file"));
        p.set("expected_trace_json", make_schema_prop("string", "Inline expected baseline .sttrace JSON string"));
        p.set("actual_trace_path", make_schema_prop("string", "Optional path to actual .sttrace file (defaults to active Play session trace when enabled)"));
        p.set("actual_trace_json", make_schema_prop("string", "Optional inline actual .sttrace JSON string"));
        p.set("pos_epsilon_m", make_schema_prop("number", "Position delta threshold in meters in [0, 1000] (default 0.0001)"));
        p.set("vel_epsilon_mps", make_schema_prop("number", "Velocity delta threshold in m/s in [0, 1000] (default 0.001)"));
        p.set("context_window_ticks", make_schema_prop("integer", "Ticks around first_divergent_tick to include in deltas in [0, 1000] (default 8)"));
        p.set("max_deltas", make_schema_prop("integer", "Maximum entity/event divergence entries returned in [1, 2048] (default 256)"));
        defs.push_back({"debug.state_diff", "Diff expected vs actual gameplay traces to pinpoint exact first_divergent_tick, state_hash mismatch, entity pose/velocity/tag deltas, and missing/extra causal events", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("actual_trace_path", make_schema_prop("string", "Optional path to failing .sttrace file (defaults to active Play session trace when enabled)"));
        p.set("actual_trace_json", make_schema_prop("string", "Optional inline failing .sttrace JSON string"));
        p.set("expected_trace_path", make_schema_prop("string", "Optional path to expected baseline .sttrace file for baseline-guided causal attribution"));
        p.set("expected_trace_json", make_schema_prop("string", "Optional inline expected baseline .sttrace JSON string"));
        p.set("target_entity", make_schema_prop("string", "Optional target entity name to focus root-cause analysis"));
        p.set("failure_tag", make_schema_prop("string", "Optional failure state_tag or detail substring to anchor analysis"));
        p.set("failure_tick", make_schema_prop("integer", "Optional explicit failure tick anchor"));
        p.set("max_hypotheses", make_schema_prop("integer", "Maximum ranked hypotheses in [1, 32] (default 5)"));
        defs.push_back({"debug.why_failed", "Walk backward from an assertion failure, defeat, or divergence through the causal event ring (and optional baseline diff) to produce ranked RootCauseHypothesis diagnostics", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("out_dir", make_schema_prop("string", "Output directory for minimal deterministic repro bundle (strictly validated: no '..' or symlink escapes)"));
        p.set("bundle_name", make_schema_prop("string", "Optional bundle identifier (alphanumeric/._- only; default 'repro_bundle')"));
        p.set("actual_trace_path", make_schema_prop("string", "Optional path to actual .sttrace file (defaults to active Play session trace when enabled)"));
        p.set("actual_trace_json", make_schema_prop("string", "Optional inline actual .sttrace JSON string"));
        p.set("expected_trace_path", make_schema_prop("string", "Optional path to expected baseline .sttrace file"));
        p.set("expected_trace_json", make_schema_prop("string", "Optional inline expected baseline .sttrace JSON string"));
        p.set("scene_path", make_schema_prop("string", "Optional .stscene path to include as scene.stscene"));
        p.set("replay_path", make_schema_prop("string", "Optional .streplay/.strep path to include as input_replay.strep"));
        p.set("include_active_scene", make_schema_prop("boolean", "Include serialized active authoring scene when scene_path is omitted (default true)"));
        p.set("target_entity", make_schema_prop("string", "Optional entity filter for embedded causal_analysis.json"));
        p.set("failure_tag", make_schema_prop("string", "Optional failure tag filter for embedded causal_analysis.json"));
        p.set("failure_tick", make_schema_prop("integer", "Optional explicit failure tick for embedded causal_analysis.json"));
        defs.push_back({"debug.repro_bundle", "Export a minimal deterministic zero-host-path repro bundle (repro_manifest.json, actual_trace.sttrace, optional expected_trace.sttrace, scene.stscene, input_replay.strep, divergence_diff.json, causal_analysis.json)", make_tool_schema(std::move(p), {"out_dir"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("component", make_schema_prop("string", "Optional exact component name or short_name filter"));
        p.set("category", make_schema_prop("string", "Optional component category filter (e.g. Core, Rendering, Physics, Lighting, Plugin)"));
        p.set("plugin_only", make_schema_prop("boolean", "Return only dynamically registered plugin components (default false)"));
        p.set("builtin_only", make_schema_prop("boolean", "Return only built-in core engine components (default false)"));
        defs.push_back({"schema.components", "Return declarative reflection metadata for built-in and loaded plugin ECS components (types, ranges, enums, flags, tooltips, defaults)", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("kind", make_schema_prop("string", "Optional asset kind filter: all | mesh | texture (default all)"));
        p.set("state", make_schema_prop("string", "Optional residency state filter: all | Unloaded | Queued | Streaming | Resident | Pinned | Evicting (default all)"));
        p.set("include_assets", make_schema_prop("boolean", "Include per-asset residency records array (default true)"));
        defs.push_back({"asset.query", "Inspect AssetRegistry residency budgets, CPU/GPU byte usage, evictions, reloads, thrash warnings, and per-asset residency records", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("out_path", make_schema_prop("string", "Optional output .stcrash.json path (defaults to project/temp snapshot_<ts>_<pid>.stcrash.json)"));
        p.set("reason", make_schema_prop("string", "Diagnostic snapshot reason label (default mcp.diagnostic.snapshot)"));
        p.set("include_report", make_schema_prop("boolean", "Embed parsed snapshot JSON object in tool response (default false)"));
        defs.push_back({"diagnostic.snapshot", "Capture an atomic non-fatal .stcrash.json diagnostic snapshot with stack frames, crash breadcrumbs, MemoryTracker per-tag stats, process RSS, profiler summary, and recent logs", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("world_dir", make_schema_prop("string", "Collaborative world directory (defaults to session project_dir)"));
        p.set("scope", make_schema_prop("string", "Lease scope: cell_layer | entity"));
        p.set("cell_id", make_schema_prop("string", "Target partition cell identifier (e.g. cell_0_0)"));
        p.set("layer_name", make_schema_prop("string", "Layer name (required for cell_layer; optional layer scope for entity)"));
        p.set("entity_name", make_schema_prop("string", "Target entity name (required for entity scope)"));
        p.set("author_id", make_schema_prop("string", "Author identifier acquiring the lease"));
        p.set("session_id", make_schema_prop("string", "Optional session identifier for re-entrant renewal"));
        p.set("ttl_ms", make_schema_prop("integer", "Lease TTL in milliseconds [100, 86400000] (default 300000)"));
        p.set("hold_kernel_lock", make_schema_prop("boolean", "Hold OS kernel flock/LockFileEx handle in-process (default true)"));
        defs.push_back({"world.lease_acquire", "Acquire a fine-grained kernel-backed CellLayer or Entity collaborative authoring lease without whole-world lock contention", make_tool_schema(std::move(p), {"scope", "cell_id", "author_id"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("world_dir", make_schema_prop("string", "Collaborative world directory (defaults to session project_dir)"));
        p.set("lease_id", make_schema_prop("string", "Lease ID to release"));
        p.set("author_id", make_schema_prop("string", "Author ID owning the lease"));
        p.set("cell_id", make_schema_prop("string", "Optional cell_id hint"));
        defs.push_back({"world.lease_release", "Release a fine-grained collaborative world authoring lease owned by author_id", make_tool_schema(std::move(p), {"lease_id", "author_id"})});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("world_dir", make_schema_prop("string", "Collaborative world directory (defaults to session project_dir)"));
        p.set("cell_id", make_schema_prop("string", "Optional cell_id filter"));
        p.set("layer_name", make_schema_prop("string", "Optional layer_name filter"));
        p.set("author_id", make_schema_prop("string", "Optional author_id filter"));
        p.set("active_only", make_schema_prop("boolean", "List only active leases (default true)"));
        p.set("include_layers", make_schema_prop("boolean", "Include discovered collaborative cell layers summary (default true)"));
        defs.push_back({"world.lease_status", "Inspect active fine-grained collaborative leases and partitioned cell layer state", make_tool_schema(std::move(p))});
    }
    {
        JsonValue p = JsonValue::make_object();
        p.set("world_dir", make_schema_prop("string", "Collaborative world directory (defaults to session project_dir)"));
        p.set("cell_id", make_schema_prop("string", "Target partition cell identifier (e.g. cell_0_0)"));
        p.set("layer_name", make_schema_prop("string", "Target override layer name (e.g. architecture, lighting, gameplay_encounters, vfx_dressing)"));
        p.set("author_id", make_schema_prop("string", "Author identifier committing the layer"));
        p.set("session_id", make_schema_prop("string", "Optional session identifier"));
        p.set("lease_id", make_schema_prop("string", "Optional active lease_id covering this cell/layer or entity"));
        p.set("layer_priority", make_schema_prop("integer", "Optional explicit deterministic layer priority [-1000000, 1000000]"));
        p.set("active", make_schema_prop("boolean", "Whether layer is active during cell composition (default true)"));
        p.set("override_settings", make_schema_prop("boolean", "Apply layer scene.settings during cell composition (default false)"));
        p.set("scene_path", make_schema_prop("string", "Optional path to .stscene file supplying layer contents"));
        p.set("scene_dsl", make_schema_prop("string", "Optional inline .stscene DSL text supplying layer contents"));
        p.set("scene", make_schema_prop("object", "Optional JSON SceneDocument object supplying layer contents"));
        p.set("removed_entities", make_schema_prop("array", "Optional array of entity names to remove from lower layers"));
        p.set("base_revision", make_schema_prop("string", "Expected disk layer revision ('sha256:<64-hex>') or '<absent>' for MustBeAbsent"));
        p.set("policy", make_schema_prop("string", "Conflict policy: fail | merge | force (default fail)"));
        p.set("resolutions", make_schema_prop("array", "Optional array of explicit conflict resolutions {entity_name, field_path, choice, manual_value}"));
        defs.push_back({"world.layer_commit", "Atomically commit a partitioned .stlayer cell override with lease verification, 3-way merge, per-entity/per-field provenance, and conflict resolution", make_tool_schema(std::move(p), {"cell_id", "layer_name", "author_id"})});
    }

    return defs;
}

bool AuthoringSession::is_known_tool(std::string_view tool_name) noexcept {
    static constexpr std::array<std::string_view, 43> kTools = {
        "scene.query", "scene.patch", "scene.diff", "scene.rollback",
        "asset.import", "asset.export_gltf", "asset.reimport_diff", "asset.query",
        "runtime.play", "runtime.step", "runtime.inspect",
        "runtime.assert", "render.capture", "render.capabilities", "render.validate_hardware", "physics.debug",
        "profiler.capture", "profiler.frame_capture", "memory.snapshot",
        "editor.undo", "editor.journal_status", "editor.recover", "project.package",
        "blueprint.inspect", "blueprint.edit", "blueprint.compile",
        "material.inspect", "material.debug",
        "sequence.inspect", "sequence.edit",
        "vfx.inspect", "vfx.edit",
        "debug.trace_entity", "debug.timeline_query", "debug.state_diff",
        "debug.why_failed", "debug.repro_bundle",
        "schema.components", "diagnostic.snapshot",
        "world.lease_acquire", "world.lease_release", "world.lease_status", "world.layer_commit"
    };
    return std::find(kTools.begin(), kTools.end(), tool_name) != kTools.end();
}

std::vector<ToolDefinition> AuthoringSession::all_tool_definitions() const {
    std::vector<ToolDefinition> defs = tool_definitions();
    if (plugin_manager_) {
        for (const plugin::RegisteredMcpToolInfo& pt : plugin_manager_->mcp_tools()) {
            defs.push_back(ToolDefinition{pt.name, pt.description, pt.input_schema});
        }
    }
    return defs;
}

bool AuthoringSession::is_known_tool_in_session(std::string_view tool_name) const noexcept {
    if (is_known_tool(tool_name)) {
        return true;
    }
    return plugin_manager_ != nullptr && plugin_manager_->has_mcp_tool(tool_name);
}

Result<JsonValue> AuthoringSession::call_tool(std::string_view tool_name, const JsonValue& args) {
    if (!initialized_) {
        if (auto st = init(); !st) return std::unexpected(st.error());
    }
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastMcpTool, tool_name);
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastAction, "mcp.call_tool");
    if (!scene_path_.empty()) {
        core::set_crash_breadcrumb(core::CrashBreadcrumbField::ScenePath, scene_path_.string());
    } else if (!doc_.name.empty()) {
        core::set_crash_breadcrumb(core::CrashBreadcrumbField::ScenePath, doc_.name);
    }
    if (play_.active) {
        core::set_crash_breadcrumb_tick(play_.session.clock().fixed_tick());
    }
    const JsonValue empty = JsonValue::make_object();
    const JsonValue& a = args.is_object() ? args : empty;

    if (tool_name == "scene.query") return tool_scene_query(a);
    if (tool_name == "scene.patch") return tool_scene_patch(a);
    if (tool_name == "scene.diff") return tool_scene_diff(a);
    if (tool_name == "scene.rollback") return tool_scene_rollback(a);
    if (tool_name == "asset.import") return tool_asset_import(a);
    if (tool_name == "asset.export_gltf") return tool_asset_export_gltf(a);
    if (tool_name == "asset.reimport_diff") return tool_asset_reimport_diff(a);
    if (tool_name == "asset.query") return tool_asset_query(a);
    if (tool_name == "runtime.play") return tool_runtime_play(a);
    if (tool_name == "runtime.step") return tool_runtime_step(a);
    if (tool_name == "runtime.inspect") return tool_runtime_inspect(a);
    if (tool_name == "runtime.assert") return tool_runtime_assert(a);
    if (tool_name == "render.capture") return tool_render_capture(a);
    if (tool_name == "render.capabilities") return tool_render_capabilities(a);
    if (tool_name == "render.validate_hardware") return tool_render_validate_hardware(a);
    if (tool_name == "physics.debug") return tool_physics_debug(a);
    if (tool_name == "profiler.capture") return tool_profiler_capture(a);
    if (tool_name == "profiler.frame_capture") return tool_profiler_frame_capture(a);
    if (tool_name == "memory.snapshot") return tool_memory_snapshot(a);
    if (tool_name == "editor.undo") return tool_editor_undo(a);
    if (tool_name == "editor.journal_status") return tool_editor_journal_status(a);
    if (tool_name == "editor.recover") return tool_editor_recover(a);
    if (tool_name == "project.package") return tool_project_package(a);
    if (tool_name == "blueprint.inspect") return tool_blueprint_inspect(a);
    if (tool_name == "blueprint.edit") return tool_blueprint_edit(a);
    if (tool_name == "blueprint.compile") return tool_blueprint_compile(a);
    if (tool_name == "material.inspect") return tool_material_inspect(a);
    if (tool_name == "material.debug") return tool_material_debug(a);
    if (tool_name == "sequence.inspect") return tool_sequence_inspect(a);
    if (tool_name == "sequence.edit") return tool_sequence_edit(a);
    if (tool_name == "vfx.inspect") return tool_vfx_inspect(a);
    if (tool_name == "vfx.edit") return tool_vfx_edit(a);
    if (tool_name == "debug.trace_entity") return tool_debug_trace_entity(a);
    if (tool_name == "debug.timeline_query") return tool_debug_timeline_query(a);
    if (tool_name == "debug.state_diff") return tool_debug_state_diff(a);
    if (tool_name == "debug.why_failed") return tool_debug_why_failed(a);
    if (tool_name == "debug.repro_bundle") return tool_debug_repro_bundle(a);
    if (tool_name == "schema.components") return tool_schema_components(a);
    if (tool_name == "diagnostic.snapshot") return tool_diagnostic_snapshot(a);
    if (tool_name == "world.lease_acquire") return tool_world_lease_acquire(a);
    if (tool_name == "world.lease_release") return tool_world_lease_release(a);
    if (tool_name == "world.lease_status") return tool_world_lease_status(a);
    if (tool_name == "world.layer_commit") return tool_world_layer_commit(a);

    if (plugin_manager_ && plugin_manager_->has_mcp_tool(tool_name)) {
        return plugin_manager_->call_mcp_tool(tool_name, a);
    }

    return std::unexpected(make_error(ErrorCode::NotFound, "Unknown tool: " + std::string(tool_name)));
}

// ============================================================================
// Tool 1: scene.query
// ============================================================================

Result<JsonValue> AuthoringSession::tool_scene_query(const JsonValue& args) {
    const ecs::World* live_w = play_.active ? &play_.session.world() : &edit_world_;
    const scene::EntityMap* live_m = play_.active ? &play_.session.entity_map() : &edit_entity_map_;
    auto res = query_scene_document(doc_, args, live_w, live_m);
    if (!res) return res;
    res->set("scene_path", scene_path_.string());

    const std::string mem_rev = scene::compute_scene_revision(doc_).token;
    res->set("revision", mem_rev);
    if (base_revision_.valid()) {
        res->set("base_revision", base_revision_.token);
    }
    std::string disk_rev;
    bool disk_diverged = false;
    if (!scene_path_.empty()) {
        std::error_code sym_ec;
        const auto sym_st = std::filesystem::symlink_status(scene_path_, sym_ec);
        const bool exists = (!sym_ec && sym_st.type() != std::filesystem::file_type::not_found);
        if (exists) {
            if (auto drev = scene::read_scene_revision(scene_path_)) {
                disk_rev = drev->token;
                disk_diverged = (disk_base_state_ == SessionDiskBaseState::Absent) || (disk_rev != mem_rev);
            } else {
                disk_rev = "<unparseable>";
                disk_diverged = true;
            }
        } else if (disk_base_state_ == SessionDiskBaseState::KnownRevision && base_revision_.valid()) {
            disk_diverged = true;
        }
    }
    res->set("disk_revision", disk_rev);
    res->set("disk_diverged", disk_diverged);

    JsonValue ui_arr = JsonValue::make_array();
    for (const auto& sp : ui_specs_) {
        JsonValue u = JsonValue::make_object();
        u.set("name", sp.name);
        u.set("kind", sp.kind);
        u.set("parent", sp.parent);
        u.set("text", sp.text);
        u.set("visible", sp.visible);
        ui_arr.push_back(std::move(u));
    }
    res->set("ui_widgets", std::move(ui_arr));
    return res;
}

// ============================================================================
// Tool 2: scene.patch
// ============================================================================

Result<JsonValue> AuthoringSession::tool_scene_patch(const JsonValue& args) {
    if (play_.active) {
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot apply scene.patch while in Play mode; stop Play mode first"));
    }

    bool dry_run = false;
    bool save = auto_save_;
    bool save_explicit = false;
    bool verify_external_deps = true;
    std::string expected_rev_arg;
    std::string conflict_policy = "fail";

    if (const auto* v = args.find("dry_run")) {
        if (!try_get_bool(v, dry_run)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'dry_run' (expected boolean)"));
    }
    if (const auto* v = args.find("save")) {
        if (!try_get_bool(v, save)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'save' (expected boolean)"));
        save_explicit = true;
    }
    if (const auto* v = args.find("verify_external_deps")) {
        if (!try_get_bool(v, verify_external_deps)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'verify_external_deps' (expected boolean)"));
    }
    if (const auto* v = args.find("expected_revision")) {
        if (!try_get_str(v, expected_rev_arg)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'expected_revision' (expected string)"));
        }
    }
    if (const auto* v = args.find("conflict_policy")) {
        if (!try_get_str(v, conflict_policy)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'conflict_policy' (expected string)"));
        }
    }
    if (conflict_policy != "fail" && conflict_policy != "merge" && conflict_policy != "force") {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Invalid 'conflict_policy' (expected 'fail', 'merge', or 'force'): " + conflict_policy));
    }

    std::string expected_norm;
    if (!expected_rev_arg.empty()) {
        auto parsed_rev = scene::parse_scene_revision(expected_rev_arg);
        if (!parsed_rev) {
            return std::unexpected(parsed_rev.error());
        }
        expected_norm = std::move(parsed_rev->token);
    }

    auto make_conflict_response = [](std::string_view expected_rev,
                                     std::string_view current_rev,
                                     std::string_view disk_rev,
                                     const std::vector<scene::SceneMergeConflict>& conflicts,
                                     JsonValue diff_val,
                                     std::string msg,
                                     bool target_exists = false) -> JsonValue {
        JsonValue out = JsonValue::make_object();
        out.set("ok", false);
        out.set("applied", false);
        out.set("conflict", true);
        out.set("code", "conflict");
        if (target_exists) {
            out.set("target_exists", true);
        }
        out.set("expected_revision", expected_rev);
        out.set("current_revision", current_rev);
        if (!disk_rev.empty()) {
            out.set("disk_revision", disk_rev);
        }
        JsonValue carr = JsonValue::make_array();
        for (const auto& c : conflicts) {
            JsonValue co = JsonValue::make_object();
            co.set("entity_name", c.entity_name);
            co.set("field", c.field);
            co.set("base_value", c.base_value);
            co.set("local_value", c.local_value);
            co.set("remote_value", c.remote_value);
            carr.push_back(std::move(co));
        }
        out.set("conflicts", std::move(carr));
        out.set("diff", std::move(diff_val));
        out.set("message", std::move(msg));
        return out;
    };

    const bool will_save = (!dry_run && save && !scene_path_.empty());
    if (!dry_run && save && save_explicit && scene_path_.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Cannot save scene.patch: no scene_path configured"));
    }
    if (will_save) {
        if (auto pst = verify_scene_target_parent_exists(scene_path_); !pst) {
            return std::unexpected(pst.error());
        }
    }

    // Acquire SceneFileLock across the FULL read-disk -> revision-check -> 3-way-merge ->
    // stage -> atomic-write -> in-memory-commit window (eliminating all TOCTOU races).
    std::optional<scene::SceneFileLock> held_lock;
    if (will_save) {
        auto lock_res = scene::SceneFileLock::acquire(scene_path_, lock_options_);
        if (!lock_res) {
            return std::unexpected(lock_res.error());
        }
        held_lock.emplace(std::move(*lock_res));
    }

    const std::string mem_rev = scene::compute_scene_revision(doc_).token;
    std::optional<scene::SceneDocument> disk_doc;
    std::string disk_rev;
    DiskFileSnapshot prev_disk{};
    bool scene_path_is_dir = false;
    bool disk_exists = false;
    if (!scene_path_.empty()) {
        std::error_code sym_ec;
        const auto sym_st = std::filesystem::symlink_status(scene_path_, sym_ec);
        const bool sym_not_found = (sym_st.type() == std::filesystem::file_type::not_found);
        if (sym_ec && !sym_not_found) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed inspecting scene path '" + scene_path_.string() + "': " + sym_ec.message()));
        }
        if (!sym_not_found) {
            disk_exists = true;
            std::error_code dir_ec;
            if (std::filesystem::is_directory(scene_path_, dir_ec) && !dir_ec) {
                scene_path_is_dir = true;
            } else {
                if (will_save) {
                    prev_disk = capture_disk_file_snapshot(scene_path_);
                }
                auto ddoc = scene::load_stscene(scene_path_);
                if (ddoc) {
                    disk_rev = scene::compute_scene_revision(*ddoc).token;
                    disk_doc = std::move(*ddoc);
                } else {
                    disk_rev = "<unparseable>";
                }
            }
        }
    }
    if (!dry_run && save && scene_path_is_dir) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Target scene path is a directory: " + scene_path_.string()));
    }

    const bool mem_mismatch = (!expected_norm.empty() && expected_norm != mem_rev);
    const bool disk_unparseable = (disk_rev == "<unparseable>");
    const bool target_created_externally =
        (disk_base_state_ == SessionDiskBaseState::Absent) && disk_exists && !scene_path_is_dir;
    const bool disk_missing_externally =
        (disk_base_state_ == SessionDiskBaseState::KnownRevision) && base_revision_.valid() && !disk_exists;
    const bool external_disk_changed =
        target_created_externally ||
        disk_missing_externally ||
        (disk_exists && !scene_path_is_dir &&
         (disk_unparseable ||
          (base_revision_.valid()
               ? (disk_rev != base_revision_.token)
               : (!expected_norm.empty() && disk_rev != expected_norm))));
    const std::string effective_expected_disk =
        (disk_base_state_ == SessionDiskBaseState::Absent)
            ? std::string("<absent>")
            : (base_revision_.valid() ? base_revision_.token : expected_norm);
    const bool disk_diverged =
        external_disk_changed && (save || !expected_norm.empty());

    // Early conflict rejection under "fail" before touching session or disk
    if (conflict_policy == "fail") {
        if (mem_mismatch) {
            JsonValue diff_val = disk_doc ? diff_scene_documents(doc_, *disk_doc) : JsonValue::make_object();
            return make_conflict_response(
                expected_norm,
                mem_rev,
                disk_rev,
                {},
                std::move(diff_val),
                "Scene revision conflict: expected " + expected_norm + ", current " + mem_rev);
        }
        if (disk_diverged) {
            if (disk_missing_externally) {
                return make_conflict_response(
                    effective_expected_disk,
                    "<missing>",
                    "",
                    {scene::SceneMergeConflict{"<scene>", "disk", effective_expected_disk, mem_rev, "<missing>"}},
                    JsonValue::make_object(),
                    "Scene disk revision conflict: expected " + effective_expected_disk + ", actual <missing>");
            }
            std::vector<scene::SceneMergeConflict> probe_conflicts;
            JsonValue diff_val = JsonValue::make_object();
            if (disk_doc) {
                diff_val = diff_scene_documents(doc_, *disk_doc);
                auto probe_built = build_scene_patch(doc_, args, nullptr, &ui_specs_);
                const scene::SceneDocument& probe_local = probe_built ? probe_built->candidate_doc : doc_;
                const scene::SceneDocument& merge_base = has_base_doc_ ? base_doc_ : doc_;
                auto probe_merge = scene::merge_scene_documents(merge_base, probe_local, *disk_doc);
                probe_conflicts = std::move(probe_merge.conflicts);
            } else if (disk_unparseable) {
                probe_conflicts.push_back(scene::SceneMergeConflict{
                    "<scene>", "disk", effective_expected_disk, mem_rev, disk_rev});
            }
            std::string conflict_msg = target_created_externally
                ? ("Scene creation conflict: target file already exists on disk (expected <absent>, current " + disk_rev + ")")
                : ("Scene disk revision conflict: expected " + effective_expected_disk + ", current " + disk_rev);
            return make_conflict_response(
                effective_expected_disk,
                disk_rev,
                disk_rev,
                probe_conflicts,
                std::move(diff_val),
                std::move(conflict_msg),
                target_created_externally);
        }
    }

    auto built = build_scene_patch(doc_, args, nullptr, &ui_specs_);
    if (!built) {
        return std::unexpected(built.error());
    }

    scene::SceneDocument target_doc = built->candidate_doc;
    JsonValue effective_diff = std::move(built->diff);
    bool merged_with_disk = false;

    if (conflict_policy == "merge") {
        if (mem_mismatch) {
            JsonValue diff_val = disk_doc ? diff_scene_documents(doc_, *disk_doc) : JsonValue::make_object();
            return make_conflict_response(
                expected_norm,
                mem_rev,
                disk_rev,
                {},
                std::move(diff_val),
                "Scene in-memory revision conflict (cannot merge without matching base): expected " +
                    expected_norm + ", current " + mem_rev);
        }
        if (disk_diverged) {
            if (disk_missing_externally) {
                return make_conflict_response(
                    effective_expected_disk,
                    "<missing>",
                    "",
                    {scene::SceneMergeConflict{"<scene>", "disk", effective_expected_disk, mem_rev, "<missing>"}},
                    JsonValue::make_object(),
                    "Cannot 3-way merge against missing scene on disk");
            }
            if (!disk_doc) {
                return make_conflict_response(
                    effective_expected_disk,
                    disk_rev,
                    disk_rev,
                    {scene::SceneMergeConflict{"<scene>", "disk", effective_expected_disk, mem_rev, disk_rev}},
                    JsonValue::make_object(),
                    "Cannot 3-way merge against unparseable scene on disk",
                    target_created_externally);
            }
            const scene::SceneDocument& merge_base = has_base_doc_ ? base_doc_ : doc_;
            scene::SceneMergeResult merge_res = scene::merge_scene_documents(merge_base, built->candidate_doc, *disk_doc);
            if (!merge_res.has_conflicts()) {
                if (auto vst = scene::validate_scene(merge_res.merged_doc); !vst) {
                    merge_res.conflicts.push_back(scene::SceneMergeConflict{
                        "<scene>", "validation", "", vst.error().message, disk_rev});
                }
            }
            if (merge_res.has_conflicts()) {
                return make_conflict_response(
                    effective_expected_disk,
                    disk_rev,
                    disk_rev,
                    merge_res.conflicts,
                    diff_scene_documents(built->candidate_doc, *disk_doc),
                    "3-way scene merge encountered overlapping conflicts",
                    target_created_externally);
            }
            target_doc = std::move(merge_res.merged_doc);
            effective_diff = diff_scene_documents(doc_, target_doc);
            merged_with_disk = true;
        }
    }

    // Phase 1: Stage candidate document atomically BEFORE touching live state, UndoStack, or disk!
    auto staged = scene::StagedScene::stage_document(
        target_doc, edit_assets_, resolve_base_dir(), verify_external_deps);
    if (!staged) {
        return std::unexpected(staged.error());
    }

    if (dry_run) {
        staged->rollback();
        const scene::SceneRevision cand_rev = scene::compute_scene_revision(target_doc);
        JsonValue out = JsonValue::make_object();
        out.set("ok", true);
        out.set("applied", false);
        out.set("dry_run", true);
        out.set("valid", true);
        out.set("merged", merged_with_disk);
        out.set("revision", cand_rev.token);
        out.set("disk_revision", disk_rev);
        out.set("ops_applied", built->ops_applied);
        out.set("label", built->label);
        out.set("undo_depth", static_cast<uint64_t>(undo_stack_.undo_count()));
        out.set("diff", std::move(effective_diff));
        return out;
    }

    // Roll back pre-stage probe before atomic disk CAS + UndoStack commit cleanly (no leaked assets)
    staged->rollback();

    if (undo_stack_.is_locked()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }

    // Perform atomic CAS disk write under the SAME held_lock BEFORE mutating live session/UndoStack
    // so any conflict or I/O failure leaves in-memory state, UI, physics, and BOTH undo & redo stacks
    // 100% untouched. Keep held_lock until in-memory commit completes so rollback is invisible to peers.
    scene::SceneRevision saved_rev{};
    bool did_save = false;
    if (will_save) {
        scene::SceneWriteCondition write_cond = scene::SceneWriteCondition::force_replace();
        if (conflict_policy != "force") {
            if (merged_with_disk) {
                write_cond = scene::SceneWriteCondition::expected(disk_rev);
            } else if (disk_base_state_ == SessionDiskBaseState::KnownRevision && base_revision_.valid()) {
                write_cond = scene::SceneWriteCondition::expected(base_revision_.token);
            } else if (disk_base_state_ == SessionDiskBaseState::Absent) {
                write_cond = scene::SceneWriteCondition::must_be_absent();
            } else if (!expected_norm.empty()) {
                write_cond = scene::SceneWriteCondition::expected(expected_norm);
            } else {
                write_cond = scene::SceneWriteCondition::must_be_absent();
            }
        }
        scene::SaveConflictInfo cinfo{};
        if (auto st = scene::save_stscene_atomic_locked(*held_lock, scene_path_, target_doc, write_cond, &saved_rev, &cinfo); !st) {
            if (st.error().code == ErrorCode::Conflict) {
                return make_conflict_response(
                    cinfo.expected_revision,
                    cinfo.actual_revision.empty() ? std::string("<missing>") : cinfo.actual_revision,
                    cinfo.actual_revision,
                    {},
                    std::move(effective_diff),
                    st.error().message,
                    cinfo.target_already_exists);
            }
            return std::unexpected(st.error());
        }
        did_save = true;
    }

    const scene::SceneDocument before_patch_doc = doc_;
    const std::vector<UiWidgetSpec> before_ui = ui_specs_;
    const std::vector<UiWidgetSpec> after_ui = built->candidate_ui;
    const bool before_verify = edit_verify_external_deps_;
    const bool after_verify = verify_external_deps;
    auto commit_doc_cb = [this](const scene::SceneDocument& next_doc, bool verify_deps) -> Status {
        return rebuild_edit_world_from_doc(next_doc, verify_deps);
    };
    auto apply_ui_cb = [this](const std::vector<UiWidgetSpec>& specs) {
        ui_specs_ = specs;
        rebuild_ui_context(edit_ui_, edit_assets_, ui_specs_);
    };

    auto cmd = std::make_unique<SessionPatchCommand>(
        doc_,
        target_doc,
        before_ui,
        after_ui,
        before_verify,
        after_verify,
        std::move(commit_doc_cb),
        std::move(apply_ui_cb),
        built->label);

    editor::EditorCommandContext ctx = make_command_context();
    auto undo_tx = undo_stack_.begin_transaction(&ctx);
    if (auto st = undo_tx.execute_and_push(std::move(cmd), ctx); !st) {
        undo_tx.rollback();
        if (did_save && held_lock) {
            restore_disk_file_snapshot_locked(*held_lock, scene_path_, prev_disk);
        }
        return std::unexpected(st.error());
    }
    undo_tx.commit();
    held_lock.reset();

    const scene::SceneRevision final_rev = did_save ? saved_rev : scene::compute_scene_revision(doc_);
    if (did_save) {
        base_doc_ = doc_;
        base_revision_ = saved_rev;
        has_base_doc_ = true;
        disk_base_state_ = SessionDiskBaseState::KnownRevision;
        disk_rev = saved_rev.token;
        if (recovery_journal_.is_open()) {
            (void)recovery_journal_.record_save_checkpoint(doc_, saved_rev);
            pending_recovery_plan_.reset();
        }
    } else {
        if (merged_with_disk && disk_doc) {
            base_doc_ = *disk_doc;
            base_revision_ = scene::compute_scene_revision(*disk_doc);
            has_base_doc_ = true;
            disk_base_state_ = SessionDiskBaseState::KnownRevision;
        }
        if (recovery_journal_.is_open()) {
            pending_recovery_plan_.reset();
            (void)recovery_journal_.record_execute(
                built->label,
                before_patch_doc,
                doc_,
                {},
                {},
                0u,
                undo_stack_.undo_count(),
                undo_stack_.redo_count());
        }
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("applied", true);
    out.set("dry_run", false);
    out.set("valid", true);
    out.set("saved", did_save);
    out.set("merged", merged_with_disk);
    out.set("forced", conflict_policy == "force");
    out.set("revision", final_rev.token);
    out.set("disk_revision", disk_rev);
    out.set("ops_applied", built->ops_applied);
    out.set("label", built->label);
    out.set("undo_depth", static_cast<uint64_t>(undo_stack_.undo_count()));
    out.set("redo_depth", static_cast<uint64_t>(undo_stack_.redo_count()));
    out.set("ui_widget_count", static_cast<uint64_t>(ui_specs_.size()));
    out.set("diff", std::move(effective_diff));
    return out;
}

// ============================================================================
// Tool 3: scene.diff
// ============================================================================

Result<JsonValue> AuthoringSession::tool_scene_diff(const JsonValue& args) {
    std::string against = "disk";
    (void)try_get_str(args.find("against"), against);
    if (args.find("ops") && !args.find("against")) {
        against = "patch";
    } else if (args.find("checkpoint") && !args.find("against")) {
        against = "checkpoint";
    } else if (args.find("path") && !args.find("against")) {
        against = "file";
    }

    if (against == "patch") {
        auto built = build_scene_patch(doc_, args, nullptr, &ui_specs_);
        if (!built) return std::unexpected(built.error());
        JsonValue out = std::move(built->diff);
        out.set("against", "patch");
        return out;
    }

    if (against == "checkpoint") {
        std::string cp;
        if (!try_get_str(args.find("checkpoint"), cp) || cp.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.diff against='checkpoint' requires 'checkpoint'"));
        }
        auto it = checkpoints_.find(cp);
        if (it == checkpoints_.end()) {
            return std::unexpected(make_error(ErrorCode::NotFound, "Checkpoint not found: " + cp));
        }
        JsonValue out = diff_scene_documents(it->second.doc, doc_);
        out.set("against", "checkpoint");
        out.set("checkpoint", cp);
        return out;
    }

    if (against == "file") {
        std::string p;
        if (!try_get_str(args.find("path"), p) || p.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.diff against='file' requires 'path'"));
        }
        auto other = scene::load_stscene(p);
        if (!other) return std::unexpected(other.error());
        JsonValue out = diff_scene_documents(*other, doc_);
        out.set("against", "file");
        out.set("path", p);
        return out;
    }

    if (against == "disk") {
        if (scene_path_.empty() || !std::filesystem::exists(scene_path_)) {
            return std::unexpected(make_error(ErrorCode::NotFound, "No scene file on disk to diff against"));
        }
        auto disk_doc = scene::load_stscene(scene_path_);
        if (!disk_doc) return std::unexpected(disk_doc.error());
        JsonValue out = diff_scene_documents(*disk_doc, doc_);
        out.set("against", "disk");
        out.set("path", scene_path_.string());
        return out;
    }

    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown scene.diff 'against': " + against));
}

// ============================================================================
// Tool 4: scene.rollback
// ============================================================================

Result<JsonValue> AuthoringSession::tool_scene_rollback(const JsonValue& args) {
    std::string action;
    std::string cp;
    (void)try_get_str(args.find("action"), action);
    (void)try_get_str(args.find("checkpoint"), cp);

    if (action.empty()) {
        action = cp.empty() ? "disk" : "restore";
    }

    if (action == "list") {
        JsonValue arr = JsonValue::make_array();
        std::vector<std::string> names;
        names.reserve(checkpoints_.size());
        for (const auto& [k, _] : checkpoints_) names.push_back(k);
        std::sort(names.begin(), names.end());
        for (const auto& k : names) arr.push_back(k);
        JsonValue out = JsonValue::make_object();
        out.set("action", "list");
        out.set("checkpoints", std::move(arr));
        return out;
    }

    if (action == "create") {
        if (cp.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.rollback action='create' requires 'checkpoint' name"));
        }
        checkpoints_[cp] = CheckpointSnapshot{doc_, ui_specs_, edit_verify_external_deps_};
        JsonValue out = JsonValue::make_object();
        out.set("action", "create");
        out.set("checkpoint", cp);
        out.set("entity_count", static_cast<uint64_t>(doc_.entities.size()));
        return out;
    }

    if (play_.active) {
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot rollback authoring scene while in Play mode; stop Play mode first"));
    }

    if (action == "restore") {
        if (cp.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "scene.rollback action='restore' requires 'checkpoint' name"));
        }
        bool save = auto_save_;
        bool save_explicit = false;
        if (const auto* sv = args.find("save")) {
            if (!try_get_bool(sv, save)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'save' (expected boolean)"));
            }
            save_explicit = true;
        }
        auto it = checkpoints_.find(cp);
        if (it == checkpoints_.end()) {
            return std::unexpected(make_error(ErrorCode::NotFound, "Checkpoint not found: " + cp));
        }
        if (save && save_explicit && scene_path_.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Cannot save scene.rollback: no scene_path configured"));
        }

        // Phase 1: Dry-stage checkpoint document BEFORE touching disk, memory, or UndoStack!
        ensure_asset_database();
        auto probe = scene::StagedScene::stage_document(
            it->second.doc, edit_assets_, resolve_base_dir(), it->second.verify_external_deps);
        if (!probe) {
            return std::unexpected(probe.error());
        }
        probe->rollback();

        // Phase 2: Acquire SceneFileLock and persist atomically BEFORE mutating live session or UndoStack!
        std::optional<scene::SceneFileLock> held_lock;
        DiskFileSnapshot prev_disk{};
        scene::SceneRevision saved_rev{};
        bool did_save = false;
        if (save && !scene_path_.empty()) {
            if (auto pst = verify_scene_target_parent_exists(scene_path_); !pst) {
                return std::unexpected(pst.error());
            }
            auto lock_res = scene::SceneFileLock::acquire(scene_path_, lock_options_);
            if (!lock_res) {
                return std::unexpected(lock_res.error());
            }
            held_lock.emplace(std::move(*lock_res));
            prev_disk = capture_disk_file_snapshot(scene_path_);
            const scene::SceneWriteCondition write_cond =
                default_write_condition_for_path(scene_path_);
            if (auto st = scene::save_stscene_atomic_locked(*held_lock, scene_path_, it->second.doc, write_cond, &saved_rev); !st) {
                return std::unexpected(st.error());
            }
            did_save = true;
        }

        // Phase 3: Commit in-memory world, UI, and clear UndoStack (restoring disk under same lock if commit fails).
        const JsonValue diff = diff_scene_documents(doc_, it->second.doc);
        if (auto st = rebuild_edit_world_from_doc(it->second.doc, it->second.verify_external_deps); !st) {
            if (did_save && held_lock) {
                restore_disk_file_snapshot_locked(*held_lock, scene_path_, prev_disk);
            }
            return std::unexpected(st.error());
        }
        held_lock.reset();
        ui_specs_ = it->second.ui_specs;
        rebuild_ui_context(edit_ui_, edit_assets_, ui_specs_);
        undo_stack_.clear();
        if (did_save) {
            base_doc_ = doc_;
            base_revision_ = saved_rev;
            has_base_doc_ = true;
            disk_base_state_ = SessionDiskBaseState::KnownRevision;
        }

        JsonValue out = JsonValue::make_object();
        out.set("ok", true);
        out.set("action", "restore");
        out.set("checkpoint", cp);
        out.set("restored", true);
        out.set("saved", did_save);
        out.set("revision", scene::compute_scene_revision(doc_).token);
        out.set("entity_count", static_cast<uint64_t>(doc_.entities.size()));
        out.set("diff", diff);
        return out;
    }

    if (action == "disk") {
        if (scene_path_.empty() || !std::filesystem::exists(scene_path_)) {
            return std::unexpected(make_error(ErrorCode::NotFound, "No scene file on disk to rollback to"));
        }
        auto disk_doc = scene::load_stscene(scene_path_);
        if (!disk_doc) return std::unexpected(disk_doc.error());
        const JsonValue diff = diff_scene_documents(doc_, *disk_doc);
        if (auto st = rebuild_edit_world_from_doc(*disk_doc, true); !st) {
            return std::unexpected(st.error());
        }
        ui_specs_.clear();
        edit_ui_.shutdown();
        undo_stack_.clear();
        base_doc_ = doc_;
        base_revision_ = scene::compute_scene_revision(doc_);
        has_base_doc_ = true;
        disk_base_state_ = SessionDiskBaseState::KnownRevision;

        JsonValue out = JsonValue::make_object();
        out.set("action", "disk");
        out.set("path", scene_path_.string());
        out.set("restored", true);
        out.set("revision", base_revision_.token);
        out.set("entity_count", static_cast<uint64_t>(doc_.entities.size()));
        out.set("diff", diff);
        return out;
    }

    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown scene.rollback action: " + action));
}

// ============================================================================
// Tool 5: asset.import
// ============================================================================

Result<JsonValue> AuthoringSession::tool_asset_import(const JsonValue& args) {
    std::string path_str;
    if (!try_get_str(args.find("path"), path_str) || path_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "asset.import requires 'path'"));
    }
    std::filesystem::path input_path(path_str);
    if (input_path.is_relative() && !std::filesystem::exists(input_path) && !project_dir_.empty()) {
        const auto candidate = project_dir_ / input_path;
        if (std::filesystem::exists(candidate)) {
            input_path = candidate;
        }
    }
    if (!std::filesystem::exists(input_path)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Import source file not found: " + path_str));
    }

    std::string ext = input_path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    bool cook = false;
    (void)try_get_bool(args.find("cook"), cook);

    if (ext == ".gltf" || ext == ".glb") {
        scene::GltfImportOptions opts{};
        std::string out_dir_str, target_str, name_str, comp_str;
        if (try_get_str(args.find("out_dir"), out_dir_str) && !out_dir_str.empty()) {
            opts.out_dir = out_dir_str;
        }
        if (try_get_str(args.find("target"), target_str)) {
            if (target_str == "scene") opts.target = scene::GltfImportTarget::Scene;
            else if (target_str == "prefab") opts.target = scene::GltfImportTarget::Prefab;
            else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid target (expected prefab|scene)"));
        }
        if (try_get_str(args.find("name"), name_str) && !name_str.empty()) {
            opts.asset_name = name_str;
        }
        if (try_get_str(args.find("compression"), comp_str)) {
            if (!parse_compression(comp_str, opts.compression)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid compression: " + comp_str));
            }
        }
        if (const auto* wm = args.find("write_meta")) (void)try_get_bool(wm, opts.write_meta);
        if (const auto* po = args.find("preserve_overrides")) (void)try_get_bool(po, opts.preserve_authored_overrides);
        if (const auto* ec_arg = args.find("extract_colliders")) (void)try_get_bool(ec_arg, opts.extract_colliders);

        auto imp = scene::import_gltf_asset(input_path, opts);
        if (!imp) return std::unexpected(imp.error());

        // Scan output dir via AssetDatabase so .stmeta & dependency graph are immediately live
        const std::filesystem::path scan_dir = imp->output_path.has_parent_path()
            ? imp->output_path.parent_path() : resolve_base_dir();
        assets::AssetDatabase db;
        (void)db.scan(scan_dir);

        JsonValue out = JsonValue::make_object();
        out.set("output_path", imp->output_path.string());
        out.set("output_uuid", imp->output_uuid.to_string());
        out.set("meta_path", assets::meta_path_for(imp->output_path).string());
        out.set("target", imp->target == scene::GltfImportTarget::Prefab ? "prefab" : "scene");
        out.set("asset_name", imp->asset_name);
        out.set("entity_count", imp->entity_count);
        out.set("mesh_count", imp->mesh_count);
        out.set("texture_count", imp->texture_count);
        out.set("camera_count", imp->camera_count);
        out.set("light_count", imp->light_count);
        out.set("skin_count", imp->skin_count);
        out.set("animation_count", imp->animation_count);
        out.set("collider_count", imp->collider_count);
        out.set("morph_target_count", imp->morph_target_count);
        out.set("was_reimport", imp->was_reimport);
        if (imp->was_reimport || opts.preserve_authored_overrides) {
            out.set("diff", scene::gltf_reimport_diff_to_json(imp->diff));
        }

        uint64_t generated_bytes = 0ULL;
        auto add_file_size = [&](const std::filesystem::path& p) {
            std::error_code sz_ec;
            const auto sz = std::filesystem::file_size(p, sz_ec);
            if (!sz_ec) generated_bytes += sz;
        };
        add_file_size(imp->output_path);

        JsonValue meshes = JsonValue::make_array();
        for (const auto& mf : imp->mesh_files) {
            add_file_size(mf);
            meshes.push_back(mf.string());
        }
        out.set("mesh_files", std::move(meshes));

        JsonValue textures = JsonValue::make_array();
        for (const auto& tf : imp->texture_files) {
            add_file_size(tf);
            textures.push_back(tf.string());
        }
        out.set("texture_files", std::move(textures));
        out.set("total_cooked_bytes", generated_bytes);

        JsonValue deps = JsonValue::make_array();
        if (imp->target == scene::GltfImportTarget::Prefab) {
            if (auto d = scene::extract_prefab_dependencies(imp->output_path)) {
                for (const auto& uri : *d) deps.push_back(uri);
            }
        } else {
            if (auto d = scene::extract_scene_dependencies(imp->output_path)) {
                for (const auto& uri : *d) deps.push_back(uri);
            }
        }
        out.set("dependencies", std::move(deps));

        if (cook && imp->target == scene::GltfImportTarget::Scene) {
            assets::CookOptions copts{};
            copts.compression_override = opts.compression;
            if (auto crep = cli::cmd_cook(imp->output_path, copts)) {
                JsonValue cj = JsonValue::make_object();
                cj.set("total_assets", crep->stats.total_assets);
                cj.set("cooked_count", crep->stats.cooked_count);
                cj.set("skipped_up_to_date", crep->stats.skipped_up_to_date);
                cj.set("total_cooked_bytes", crep->stats.total_cooked_bytes);
                out.set("cooked_stats", std::move(cj));
            }
        }
        return out;
    }

    // Generic project asset registration via AssetDatabase + optional AssetCooker
    const std::filesystem::path root_dir = input_path.has_parent_path()
        ? input_path.parent_path() : resolve_base_dir();
    assets::AssetDatabase db;
    if (auto st = db.scan(root_dir); !st) return std::unexpected(st.error());

    std::error_code ec;
    const std::filesystem::path rel = std::filesystem::relative(input_path, root_dir, ec);
    const assets::AssetRecord* rec = db.find_by_path(ec ? input_path.filename().string() : rel.generic_string());
    if (!rec) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Asset not recognized by AssetDatabase: " + path_str));
    }

    JsonValue out = JsonValue::make_object();
    out.set("output_path", input_path.string());
    out.set("output_uuid", rec->meta.uuid.to_string());
    out.set("meta_path", assets::meta_path_for(input_path).string());
    out.set("asset_type", assets::asset_type_to_string(rec->meta.asset_type));
    out.set("dependencies", JsonValue::make_array());
    if (cook && ext == ".stscene") {
        if (auto crep = cli::cmd_cook(input_path)) {
            JsonValue cj = JsonValue::make_object();
            cj.set("total_assets", crep->stats.total_assets);
            cj.set("cooked_count", crep->stats.cooked_count);
            cj.set("skipped_up_to_date", crep->stats.skipped_up_to_date);
            cj.set("total_cooked_bytes", crep->stats.total_cooked_bytes);
            out.set("cooked_stats", std::move(cj));
        }
    }
    return out;
}

// ============================================================================
// Tool 6: runtime.play
// ============================================================================

Result<JsonValue> AuthoringSession::tool_runtime_play(const JsonValue& args) {
    bool stop = false;
    if (const auto* v = args.find("stop")) {
        if (!try_get_bool(v, stop)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'stop' (expected boolean)"));
        }
    }

    if (stop) {
        std::string saved_replay;
        bool replay_saved = false;
        if (play_.active && play_.replay_recorder.is_recording() && !play_.replay_path.empty()) {
            play_.replay_recorder.finish();
            if (auto st = play_.replay_recorder.save(play_.replay_path); !st) {
                play_.reset();
                undo_stack_.set_locked(false);
                return std::unexpected(st.error());
            }
            saved_replay = play_.replay_path.string();
            replay_saved = true;
        }
        bool verify_replay = false;
        (void)try_get_bool(args.find("verify_replay"), verify_replay);
        bool replay_verified = true;
        uint32_t checkpoints_checked = 0u;
        std::string verify_error;
        if (play_.active && play_.playing_replay) {
            auto vst = play_.session.verify_active_replay_complete(false);
            const auto& vr = play_.replay_player.verify_result();
            checkpoints_checked = vr.checkpoints_checked;
            replay_verified = vst.has_value() && vr.verified;
            if (!replay_verified) {
                verify_error = vst ? vr.mismatch_reason : vst.error().message;
            }
            if (verify_replay && !replay_verified) {
                play_.reset();
                undo_stack_.set_locked(false);
                return std::unexpected(make_error(ErrorCode::ValidationError, verify_error));
            }
        }
        const bool authoring_preserved = !play_.active || (doc_ == play_.authoring_snapshot);
        const bool was_playing_replay = play_.playing_replay;
        play_.reset();
        undo_stack_.set_locked(false);

        JsonValue out = JsonValue::make_object();
        out.set("playing", false);
        out.set("authoring_preserved", authoring_preserved);
        out.set("replay_saved", replay_saved);
        if (!saved_replay.empty()) out.set("replay_path", saved_replay);
        if (was_playing_replay) {
            out.set("replay_verified", replay_verified);
            out.set("checkpoints_checked", checkpoints_checked);
            if (!verify_error.empty()) out.set("mismatch_reason", verify_error);
        }
        return out;
    }

    double time_scale = play_.active ? static_cast<double>(play_.session.clock().time_scale()) : 1.0;
    double fixed_dt = play_.active ? play_.session.clock().fixed_dt() : runtime::SimulationClock::kDefaultFixedDt;
    bool fixed_dt_explicit = false;
    bool seed_explicit = false;
    bool paused = play_.active ? play_.session.clock().is_paused() : false;
    bool restart = false;
    bool auto_step_cc = true;
    bool play_seq = true;
    bool enable_gameplay_debugger = false;
    bool enable_gameplay_debugger_specified = false;
    uint32_t gameplay_debugger_cap = runtime::kDefaultEventRingCapacity;
    bool gameplay_debugger_cap_specified = false;
    uint64_t seed = 0ULL;
    std::string replay_path_str;
    std::string playback_replay_str;
    std::string resume_save_str;
    std::string sequence_path_str;
    if (const auto* v = args.find("time_scale")) {
        if (!try_get_f64(v, time_scale)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'time_scale' (expected finite number)"));
        }
    }
    if (const auto* v = args.find("fixed_dt")) {
        if (!try_get_f64(v, fixed_dt)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'fixed_dt' (expected finite number)"));
        }
        fixed_dt_explicit = true;
    }
    if (const auto* v = args.find("paused")) {
        if (!try_get_bool(v, paused)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'paused' (expected boolean)"));
        }
    }
    if (const auto* v = args.find("restart")) {
        if (!try_get_bool(v, restart)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'restart' (expected boolean)"));
        }
    }
    if (const auto* v = args.find("auto_step_character_controllers")) {
        if (!try_get_bool(v, auto_step_cc)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'auto_step_character_controllers' (expected boolean)"));
        }
    }
    if (const auto* v = args.find("seed")) {
        if (!try_get_u64(v, seed)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'seed' (expected uint64)"));
        }
        seed_explicit = true;
    }
    if (const auto* v = args.find("record_replay")) {
        if (!try_get_str(v, replay_path_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'record_replay' (expected string path)"));
        }
    }
    if (const auto* v = args.find("playback_replay")) {
        if (!try_get_str(v, playback_replay_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'playback_replay' (expected string path)"));
        }
    }
    if (const auto* v = args.find("resume_from_save")) {
        if (!try_get_str(v, resume_save_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'resume_from_save' (expected string path)"));
        }
    }
    if (!replay_path_str.empty() && !playback_replay_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot use 'record_replay' and 'playback_replay' simultaneously"));
    }
    runtime::ReplayPlayer staged_replay_player;
    if (!playback_replay_str.empty()) {
        std::filesystem::path rp(playback_replay_str);
        if (rp.is_relative()) {
            rp = resolve_base_dir() / rp;
        }
        if (auto st = staged_replay_player.load(rp); !st) {
            return std::unexpected(st.error());
        }
        if (!fixed_dt_explicit) {
            fixed_dt = staged_replay_player.data().header.fixed_dt;
        }
        if (!seed_explicit) {
            seed = staged_replay_player.data().header.seed;
        }
    }
    if (const auto* v = args.find("sequence")) {
        if (!try_get_str(v, sequence_path_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'sequence' (expected string path)"));
        }
    }
    if (const auto* v = args.find("play_sequence")) {
        if (!try_get_bool(v, play_seq)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'play_sequence' (expected boolean)"));
        }
    }
    if (const auto* v = args.find("enable_gameplay_debugger")) {
        if (!try_get_bool(v, enable_gameplay_debugger)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'enable_gameplay_debugger' (expected boolean)"));
        }
        enable_gameplay_debugger_specified = true;
    }
    if (const auto* v = args.find("gameplay_debugger_cap")) {
        if (!try_get_u32(v, gameplay_debugger_cap) ||
            gameplay_debugger_cap == 0u ||
            gameplay_debugger_cap > runtime::kMaxEventRingCapacity) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid 'gameplay_debugger_cap' (expected integer in [1, 65536])"));
        }
        gameplay_debugger_cap_specified = true;
    }
    bool target_tick_specified = false;
    std::optional<uint64_t> target_tick_opt;
    if (const auto* v = args.find("target_tick")) {
        target_tick_specified = true;
        if (!v->is_null()) {
            uint64_t tv = 0ULL;
            if (!try_get_u64(v, tv)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'target_tick' (expected non-negative integer or null)"));
            }
            target_tick_opt = tv;
        }
    }

    if (time_scale < 0.0 ||
        time_scale > static_cast<double>(runtime::SimulationClock::kMaxTimeScale) ||
        fixed_dt < runtime::SimulationClock::kMinFixedDt ||
        fixed_dt > runtime::SimulationClock::kMaxFixedDt) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("Out-of-range time_scale (must be in [0, {}]) or fixed_dt (must be in [{}, {}])",
                        runtime::SimulationClock::kMaxTimeScale,
                        runtime::SimulationClock::kMinFixedDt,
                        runtime::SimulationClock::kMaxFixedDt)));
    }

    // If already in Play mode and caller is toggling pause/time_scale without restart, update in place!
    if (play_.active && !restart && replay_path_str.empty() && playback_replay_str.empty() &&
        resume_save_str.empty() && sequence_path_str.empty()) {
        if (args.find("fixed_dt") && std::abs(fixed_dt - play_.session.clock().fixed_dt()) > 1e-12) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Cannot change 'fixed_dt' while Play mode is active without 'restart': true"));
        }
        play_.session.clock().set_time_scale(static_cast<float>(time_scale));
        play_.session.clock().set_paused(paused);
        if (target_tick_specified) {
            if (target_tick_opt.has_value()) {
                play_.session.set_target_tick(*target_tick_opt);
            } else {
                play_.session.clear_target_tick();
            }
        }
        if (gameplay_debugger_cap_specified) {
            runtime::GameplayDebuggerConfig dcfg = play_.session.gameplay_debugger().config();
            dcfg.enabled = enable_gameplay_debugger_specified
                ? enable_gameplay_debugger
                : play_.session.is_gameplay_debugger_enabled();
            dcfg.event_ring_capacity = gameplay_debugger_cap;
            if (auto dst = play_.session.configure_gameplay_debugger(dcfg); !dst) {
                return std::unexpected(dst.error());
            }
        } else if (enable_gameplay_debugger_specified) {
            play_.session.set_gameplay_debugger_enabled(enable_gameplay_debugger);
        }
        play_.time_scale = static_cast<double>(play_.session.clock().time_scale());
        play_.paused = play_.session.clock().is_paused();

        JsonValue out = JsonValue::make_object();
        out.set("playing", true);
        out.set("paused", play_.session.clock().is_paused());
        out.set("time_scale", static_cast<double>(play_.session.clock().time_scale()));
        out.set("fixed_dt", play_.session.clock().fixed_dt());
        out.set("fixed_tick", play_.session.clock().fixed_tick());
        out.set("sim_time", play_.session.clock().sim_time());
        out.set("entity_count", static_cast<uint64_t>(play_.session.entity_map().entities.size()));
        out.set("character_controller_count", static_cast<uint64_t>(play_.session.character_controllers().size()));
        out.set("gameplay_debugger_enabled", play_.session.is_gameplay_debugger_enabled());
        out.set("authoring_preserved", true);
        return out;
    }

    // Start fresh isolated Play session backed by canonical pure-CPU SimulationSession
    play_.reset();
    play_.authoring_snapshot = doc_;
    ensure_asset_database();

    runtime::SimulationSessionConfig scfg{};
    scfg.headless_audio = true;
    scfg.enable_audio = true;
    scfg.enable_animation = true;
    scfg.enable_ai = true;
    scfg.enable_scripts = true;
    scfg.enable_particles = true;
    scfg.enable_cloth_hair = true;
    scfg.enable_ui = false; // Initialized below only when ui_specs_ is non-empty
    scfg.auto_step_character_controllers = auto_step_cc;
    scfg.start_paused = paused;
    scfg.clock.fixed_dt = fixed_dt;
    scfg.clock.max_frame_dt = std::max(0.1f, static_cast<float>(fixed_dt) * 2.0f);
    scfg.clock.time_scale = static_cast<float>(time_scale);
    scfg.clock.target_tick = target_tick_opt;
    scfg.rng_seed = seed;
    scfg.ui_width = 640u;
    scfg.ui_height = 480u;

    play_.session.set_external_plugin_manager(plugin_manager_);
    if (auto st = play_.session.init(scfg); !st) {
        play_.reset();
        return std::unexpected(st.error());
    }
    if (enable_gameplay_debugger_specified || gameplay_debugger_cap_specified) {
        runtime::GameplayDebuggerConfig dcfg{};
        dcfg.enabled = enable_gameplay_debugger_specified ? enable_gameplay_debugger : true;
        dcfg.event_ring_capacity = gameplay_debugger_cap;
        if (auto dst = play_.session.configure_gameplay_debugger(dcfg); !dst) {
            play_.reset();
            return std::unexpected(dst.error());
        }
    }
    if (edit_assets_.asset_database() != nullptr) {
        play_.session.assets().set_asset_database(edit_assets_.asset_database());
    }

    // Record every physics collision & trigger event (both rigid bodies and managed CharacterControllers)
    play_.session.set_physics_event_observer([this](const physics::ContactEvent& ev) {
        RecordedPhysicsEvent rec{};
        rec.tick = play_.session.clock().fixed_tick();
        rec.type = ev.type;
        rec.body_a = ev.body_a;
        rec.body_b = ev.body_b;
        rec.entity_a = entity_name_for(play_.session.world(), ev.entity_a);
        rec.entity_b = entity_name_for(play_.session.world(), ev.entity_b);
        rec.normal = ev.normal;
        rec.point = ev.point;
        rec.impulse = ev.impulse;
        rec.is_trigger = ev.is_trigger;
        play_.events.push_back(std::move(rec));
    });

    if (auto st = play_.session.load_scene_document_transactional(
            doc_, resolve_base_dir(), runtime::SceneTransitionMode::ReplaceWorld, {},
            edit_verify_external_deps_, scene_path_); !st) {
        play_.reset();
        return std::unexpected(st.error());
    }

    play_.paused = play_.session.clock().is_paused();
    play_.time_scale = static_cast<double>(play_.session.clock().time_scale());

    if (!ui_specs_.empty()) {
        play_.session.ui_storage() = std::make_unique<ui::UiContext>();
        rebuild_ui_context(*play_.session.ui_context(), play_.session.assets(), ui_specs_);
    }

    if (!sequence_path_str.empty()) {
        std::filesystem::path sp(sequence_path_str);
        if (sp.is_relative()) {
            sp = resolve_base_dir() / sp;
        }
        if (auto st = play_.session.load_sequence(sp, sequence_path_str); !st) {
            play_.reset();
            return std::unexpected(st.error());
        }
        if (play_seq) {
            if (auto st = play_.session.play_sequence(true); !st) {
                play_.reset();
                return std::unexpected(st.error());
            }
        }
    }

    if (!resume_save_str.empty()) {
        std::filesystem::path svp(resume_save_str);
        if (svp.is_relative()) {
            svp = resolve_base_dir() / svp;
        }
        if (auto lres = play_.session.load_from_slot(svp); !lres) {
            play_.reset();
            return std::unexpected(lres.error());
        }
    }

    if (!replay_path_str.empty()) {
        play_.replay_path = replay_path_str;
        if (auto st = play_.session.start_replay_recording(&play_.replay_recorder, 1u); !st) {
            play_.reset();
            return std::unexpected(st.error());
        }
    } else if (!playback_replay_str.empty()) {
        play_.replay_player = std::move(staged_replay_player);
        play_.replay_path = playback_replay_str;
        if (!resume_save_str.empty()) {
            if (auto hst = play_.replay_player.validate_header(
                    play_.session.active_scene_hash(),
                    play_.session.clock().fixed_dt(),
                    play_.session.rng_seed()); !hst) {
                play_.reset();
                return std::unexpected(hst.error());
            }
            if (auto sst = play_.replay_player.seek_for_resumed_session(
                    play_.session.clock().fixed_tick(),
                    play_.session.compute_simulation_state_hash()); !sst) {
                play_.reset();
                return std::unexpected(sst.error());
            }
        }
        if (auto st = play_.session.start_replay_playback(&play_.replay_player); !st) {
            play_.reset();
            return std::unexpected(st.error());
        }
        play_.playing_replay = true;
    }

    play_.active = true;
    undo_stack_.set_locked(true);

    JsonValue out = JsonValue::make_object();
    out.set("playing", true);
    out.set("paused", play_.session.clock().is_paused());
    out.set("time_scale", static_cast<double>(play_.session.clock().time_scale()));
    out.set("fixed_dt", play_.session.clock().fixed_dt());
    out.set("fixed_tick", play_.session.clock().fixed_tick());
    out.set("sim_time", play_.session.clock().sim_time());
    out.set("entity_count", static_cast<uint64_t>(play_.session.entity_map().entities.size()));
    out.set("character_controller_count", static_cast<uint64_t>(play_.session.character_controllers().size()));
    out.set("authoring_preserved", true);
    if (!play_.replay_path.empty()) out.set("replay_path", play_.replay_path.string());
    return out;
}

// ============================================================================
// Tool 7: runtime.step
// ============================================================================

Result<JsonValue> AuthoringSession::tool_runtime_step(const JsonValue& args) {
    if (!play_.active) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Call runtime.play before runtime.step"));
    }

    if (const auto* ts = args.find("time_scale")) {
        double v = 1.0;
        if (!try_get_f64(ts, v) || v < 0.0 || v > static_cast<double>(runtime::SimulationClock::kMaxTimeScale)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("Invalid time_scale (must be in [0, {}])", runtime::SimulationClock::kMaxTimeScale)));
        }
        play_.session.clock().set_time_scale(static_cast<float>(v));
        play_.time_scale = static_cast<double>(play_.session.clock().time_scale());
    }
    if (const auto* pv = args.find("paused")) {
        bool p = false;
        if (!try_get_bool(pv, p)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid paused flag"));
        }
        play_.session.clock().set_paused(p);
        play_.paused = play_.session.clock().is_paused();
    }
    if (const auto* ttv = args.find("target_tick")) {
        if (ttv->is_null()) {
            play_.session.clear_target_tick();
        } else {
            uint64_t tv = 0ULL;
            if (!try_get_u64(ttv, tv)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'target_tick' (expected non-negative integer or null)"));
            }
            play_.session.set_target_tick(tv);
        }
    }

    uint32_t ticks = 1u;
    bool use_dt = false;
    double step_dt_sec = 0.0;
    std::optional<uint32_t> max_ticks_opt;
    if (const auto* mtv = args.find("max_ticks")) {
        uint32_t mt = 0u;
        if (!try_get_u32(mtv, mt) || mt > 60000u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'max_ticks' (must be in [0, 60000])"));
        }
        max_ticks_opt = mt;
    }
    if (const auto* tv = args.find("ticks")) {
        if (!try_get_u32(tv, ticks) || ticks > 60000u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'ticks' (must be in [0, 60000])"));
        }
    } else if (const auto* dv = args.find("dt")) {
        if (!try_get_f64(dv, step_dt_sec) || step_dt_sec < 0.0 || step_dt_sec > 60.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'dt' (must be in [0, 60])"));
        }
        use_dt = true;
    }
    if (!use_dt && max_ticks_opt.has_value()) {
        ticks = std::min(ticks, *max_ticks_opt);
    }

    // Parse optional synthetic inputs & entity drives
    std::vector<runtime::SimulationEntityDrive> drives;

    play_.session.input().begin_frame();
    if (const auto* in_arr = args.find("inputs")) {
        if (!in_arr->is_array()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "'inputs' must be an array"));
        }
        for (const auto& item : in_arr->array_val) {
            if (!item.is_object()) continue;
            if (const auto* act = item.find("action")) {
                std::string aname;
                platform::ActionId aid{};
                bool pressed = true;
                (void)try_get_bool(item.find("pressed"), pressed);
                if (try_get_str(act, aname) && parse_action_id(aname, aid)) {
                    play_.session.input().inject_action(aid, pressed);
                }
            }
            if (const auto* key = item.find("key")) {
                int32_t sc = 0;
                bool pressed = true;
                (void)try_get_bool(item.find("pressed"), pressed);
                if (try_get_i32(key, sc) && sc >= 0 && sc < static_cast<int32_t>(platform::InputSystem::kMaxScancodes)) {
                    play_.session.input().inject_key(sc, pressed);
                }
            }
            if (const auto* ax = item.find("axis")) {
                std::string aname;
                platform::AxisId axid{};
                float aval = 0.0f;
                if (try_get_str(ax, aname) && parse_axis_id(aname, axid) && try_get_f32(item.find("value"), aval)) {
                    play_.session.input().inject_axis(axid, aval);
                }
            }
            float mx = 0.0f, my = 0.0f;
            if (try_get_f32(item.find("mouse_x"), mx) && try_get_f32(item.find("mouse_y"), my)) {
                play_.session.input().inject_mouse_position(mx, my);
            }
            uint32_t mb = 0u;
            if (try_get_u32(item.find("mouse_button"), mb)) {
                bool pressed = true;
                (void)try_get_bool(item.find("pressed"), pressed);
                play_.session.input().inject_mouse_button(static_cast<uint8_t>(mb), pressed);
            }
            uint32_t km = 0u;
            if (try_get_u32(item.find("key_mods"), km)) {
                play_.session.input().inject_key_mods(static_cast<uint8_t>(km & 0xFFu));
            }
            std::string txt;
            if (try_get_str(item.find("text"), txt) && !txt.empty()) {
                play_.session.input().inject_text_input(txt);
            }
            std::string ename;
            if (try_get_str(item.find("entity"), ename) && !ename.empty()) {
                runtime::SimulationEntityDrive d{};
                d.entity = ename;
                if (const auto* mv = item.find("move_vel"); mv && try_get_float3(mv, d.move_vel)) {
                    d.has_move_vel = true;
                }
                if (const auto* fv = item.find("force"); fv && try_get_float3(fv, d.force)) {
                    d.has_force = true;
                }
                if (const auto* iv = item.find("impulse"); iv && try_get_float3(iv, d.impulse)) {
                    d.has_impulse = true;
                }
                if (d.has_move_vel || d.has_force || d.has_impulse) {
                    drives.push_back(std::move(d));
                }
            }
        }
    }

    const size_t events_before = play_.events.size();
    uint32_t ticks_executed = 0u;

    play_.session.set_entity_drives(std::move(drives));
    runtime::SimulationStepCallbacks scbs{};
    scbs.ui_width = 640u;
    scbs.ui_height = 480u;

    if (use_dt) {
        const double max_raw_slice = std::max(0.005, static_cast<double>(play_.session.clock().max_frame_dt()) * 0.5);
        const double scale_cap = (play_.time_scale > 1.0)
            ? std::max(0.001, (play_.session.clock().fixed_dt() *
                               static_cast<double>(play_.session.clock().max_substeps()) * 0.5) / play_.time_scale)
            : max_raw_slice;
        const double slice_limit = std::min(max_raw_slice, scale_cap);
        double remaining = step_dt_sec;
        if (remaining == 0.0) {
            auto sres = max_ticks_opt.has_value()
                ? play_.session.step_frame_with_budget(0.0f, *max_ticks_opt, scbs)
                : play_.session.step_frame_simulation(0.0f, scbs);
            play_.session.clear_entity_drives();
            if (!sres) return std::unexpected(sres.error());
            ticks_executed += sres->fixed_ticks_executed;
        } else {
            bool first_slice = true;
            bool ran_variable_update = false;
            bool latched_any_slice = false;
            while (remaining > 1e-9) {
                if (max_ticks_opt.has_value() && ticks_executed >= *max_ticks_opt) {
                    break;
                }
                if (play_.session.target_tick_reached()) {
                    break;
                }
                if (!first_slice) {
                    // Clear discrete press/release edges & look/zoom deltas after slice 1 while
                    // keeping held actions pressed across the remaining multi-slice dt.
                    play_.session.input().begin_frame();
                }
                const double slice = std::min(remaining, slice_limit);
                remaining -= slice;
                scbs.run_variable_update = (remaining <= 1e-9);
                auto sres = max_ticks_opt.has_value()
                    ? play_.session.step_frame_with_budget(
                          static_cast<float>(slice), *max_ticks_opt - ticks_executed, scbs)
                    : play_.session.step_frame_simulation(static_cast<float>(slice), scbs);
                if (!sres) {
                    play_.session.clear_entity_drives();
                    return std::unexpected(sres.error());
                }
                ticks_executed += sres->fixed_ticks_executed;
                latched_any_slice = true;
                ran_variable_update = scbs.run_variable_update;
                first_slice = false;
            }
            if (!ran_variable_update) {
                scbs.run_variable_update = true;
                scbs.input_already_latched = latched_any_slice;
                auto vres = play_.session.step_frame_with_budget(0.0f, 0u, scbs);
                if (!vres) {
                    play_.session.clear_entity_drives();
                    return std::unexpected(vres.error());
                }
            }
            play_.session.clear_entity_drives();
        }
    } else {
        auto sres = play_.session.step_exact_ticks(ticks, scbs);
        play_.session.clear_entity_drives();
        if (!sres) return std::unexpected(sres.error());
        ticks_executed = sres->fixed_ticks_executed;
    }

    const uint64_t hash = play_.session.compute_simulation_state_hash();

    uint32_t new_contacts = 0u;
    uint32_t new_triggers = 0u;
    for (size_t i = events_before; i < play_.events.size(); ++i) {
        if (play_.events[i].is_trigger) ++new_triggers;
        else ++new_contacts;
    }

    JsonValue ents = JsonValue::make_array();
    std::vector<std::string> enames;
    enames.reserve(play_.session.entity_map().entities.size());
    for (const auto& [k, _] : play_.session.entity_map().entities) enames.push_back(k);
    std::sort(enames.begin(), enames.end());
    for (const std::string& ename : enames) {
        const ecs::Entity e = play_.session.entity_map().entities.at(ename);
        JsonValue ej = JsonValue::make_object();
        ej.set("name", ename);
        if (const auto* tf = play_.session.world().get<ecs::TransformComponent>(e)) {
            ej.set("pos", float3_to_json(tf->position));
        }
        if (const auto* rb = play_.session.world().get<ecs::RigidBodyDescComponent>(e);
            rb && rb->body_handle != physics::kInvalidBody) {
            ej.set("vel", vec3_to_json(play_.session.physics().body_linear_velocity(rb->body_handle)));
        }
        if (const auto* cc = play_.session.find_character_controller(ename)) {
            ej.set("grounded", cc->is_grounded());
            ej.set("vel", vec3_to_json(cc->velocity()));
        }
        ents.push_back(std::move(ej));
    }

    JsonValue out = JsonValue::make_object();
    out.set("fixed_tick", play_.session.clock().fixed_tick());
    out.set("ticks_executed", ticks_executed);
    out.set("sim_time", play_.session.clock().sim_time());
    out.set("state_hash", hex_u64(hash));
    out.set("contact_events_count", new_contacts);
    out.set("trigger_events_count", new_triggers);
    out.set("entities", std::move(ents));
    return out;
}

// ============================================================================
// Tool 8: runtime.inspect
// ============================================================================

Result<JsonValue> AuthoringSession::tool_runtime_inspect(const JsonValue& args) {
    std::string entity_filter;
    bool include_physics = true;
    bool include_ui = true;
    bool include_memory = true;
    bool include_scheduler = true;
    bool include_scheduler_dot = false;
    bool include_residency = true;
    (void)try_get_str(args.find("entity"), entity_filter);
    (void)try_get_bool(args.find("include_physics"), include_physics);
    (void)try_get_bool(args.find("include_ui"), include_ui);
    (void)try_get_bool(args.find("include_memory"), include_memory);
    (void)try_get_bool(args.find("include_scheduler"), include_scheduler);
    (void)try_get_bool(args.find("include_scheduler_dot"), include_scheduler_dot);
    (void)try_get_bool(args.find("include_residency"), include_residency);

    const ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    const physics::PhysicsWorld& phys = play_.active ? play_.session.physics() : edit_physics_;
    const scene::EntityMap& emap = play_.active ? play_.session.entity_map() : edit_entity_map_;
    const ui::UiContext& uictx = ui();

    const uint64_t cur_hash = play_.active
        ? play_.session.compute_simulation_state_hash()
        : runtime::compute_simulation_state_hash(w, phys);

    JsonValue out = JsonValue::make_object();
    out.set("mode", play_.active ? "play" : "edit");
    out.set("fixed_tick", play_.active ? play_.session.clock().fixed_tick() : uint64_t{0});
    out.set("sim_time", play_.active ? play_.session.clock().sim_time() : 0.0);
    out.set("state_hash", hex_u64(cur_hash));

    JsonValue ents = JsonValue::make_array();
    std::vector<std::string> enames;
    enames.reserve(emap.entities.size());
    for (const auto& [k, _] : emap.entities) enames.push_back(k);
    std::sort(enames.begin(), enames.end());

    for (const std::string& ename : enames) {
        if (!entity_filter.empty() && ename != entity_filter) continue;
        const ecs::Entity e = emap.entities.at(ename);
        JsonValue ej = JsonValue::make_object();
        ej.set("name", ename);
        if (const auto* pid = w.get<ecs::PersistentIdComponent>(e)) {
            ej.set("id", scene::EntityId{pid->hi, pid->lo}.to_string());
        }
        if (const auto* tf = w.get<ecs::TransformComponent>(e)) {
            ej.set("pos", float3_to_json(tf->position));
            ej.set("rot_quat", quat_to_json(tf->rotation));
            ej.set("scale", float3_to_json(tf->scale));
        }
        if (const auto* rb = w.get<ecs::RigidBodyDescComponent>(e)) {
            JsonValue rj = JsonValue::make_object();
            rj.set("type", body_type_str(rb->type));
            rj.set("mass", rb->mass);
            if (rb->body_handle != physics::kInvalidBody && phys.is_valid_body(rb->body_handle)) {
                rj.set("linear_velocity", vec3_to_json(phys.body_linear_velocity(rb->body_handle)));
                rj.set("angular_velocity", vec3_to_json(phys.body_angular_velocity(rb->body_handle)));
                rj.set("sleeping", phys.is_sleeping(rb->body_handle));
                rj.set("is_trigger", phys.body_is_trigger(rb->body_handle));
            }
            ej.set("rigid_body", std::move(rj));
        }
        if (const auto* ccc = w.get<ecs::CharacterControllerComponent>(e)) {
            JsonValue cj = JsonValue::make_object();
            cj.set("radius", ccc->radius);
            cj.set("half_height", ccc->half_height);
            cj.set("grounded", ccc->grounded);
            cj.set("hit_wall", ccc->hit_wall);
            cj.set("hit_ceiling", ccc->hit_ceiling);
            cj.set("velocity", float3_to_json(ccc->velocity));
            cj.set("ground_normal", float3_to_json(ccc->ground_normal));
            if (play_.active) {
                if (const auto* cc = play_.session.find_character_controller(ename)) {
                    cj.set("grounded", cc->is_grounded());
                    cj.set("stepped_up", cc->stepped_up());
                    cj.set("velocity", vec3_to_json(cc->velocity()));
                }
            }
            ej.set("character_controller", std::move(cj));
        }
        if (const auto* nac = w.get<ecs::NavAgentComponent>(e)) {
            JsonValue nj = JsonValue::make_object();
            nj.set("radius", nac->radius);
            nj.set("height", nac->height);
            nj.set("max_speed", nac->max_speed);
            nj.set("max_acceleration", nac->max_acceleration);
            nj.set("target", float3_to_json(nac->target));
            nj.set("has_target", nac->has_target);
            nj.set("enabled", nac->enabled);
            ej.set("nav_agent", std::move(nj));
        }
        if (const auto* aic = w.get<ecs::AiAgentComponent>(e)) {
            JsonValue aij = JsonValue::make_object();
            aij.set("bt_asset_id", aic->bt_asset_id);
            aij.set("sight_range", aic->sight_range);
            aij.set("fov_deg", aic->fov_deg);
            aij.set("eye_height", aic->eye_height);
            aij.set("hearing_range", aic->hearing_range);
            aij.set("hearing_threshold", aic->hearing_threshold);
            aij.set("memory_duration_sec", aic->memory_duration_sec);
            aij.set("los_collision_mask", aic->los_collision_mask);
            aij.set("team_id", aic->team_id);
            aij.set("patrol_a", float3_to_json(aic->patrol_a));
            aij.set("patrol_b", float3_to_json(aic->patrol_b));
            aij.set("has_patrol", aic->has_patrol);
            aij.set("enabled", aic->enabled);
            ej.set("ai_agent", std::move(aij));
        }
        if (const auto* noc = w.get<ecs::NavObstacleComponent>(e)) {
            JsonValue oj = JsonValue::make_object();
            oj.set("shape", noc->shape == 1u ? "cylinder" : "box");
            oj.set("half_extents", float3_to_json(noc->half_extents));
            oj.set("radius", noc->radius);
            oj.set("height", noc->height);
            oj.set("carve", noc->carve);
            ej.set("nav_obstacle", std::move(oj));
        }
        if (const auto* pec = w.get<ecs::ParticleEmitterComponent>(e)) {
            JsonValue pej = JsonValue::make_object();
            static constexpr const char* kShapes[5] = {"point", "sphere", "cone", "box", "circle"};
            static constexpr const char* kTriggers[3] = {"none", "on_death", "on_birth"};
            pej.set("enabled", pec->enabled);
            pej.set("max_particles", pec->max_particles);
            pej.set("spawn_rate", pec->spawn_rate);
            pej.set("burst_count", pec->burst_count);
            pej.set("shape", kShapes[pec->shape <= 4u ? pec->shape : 0u]);
            pej.set("blend_mode", pec->blend_mode == 1u ? "alpha" : "additive");
            pej.set("space", pec->space == 1u ? "local" : "world");
            pej.set("soft_fade_dist", pec->soft_fade_dist);
            pej.set("sub_emitter_trigger", kTriggers[pec->sub_emitter_trigger <= 2u ? pec->sub_emitter_trigger : 0u]);
            pej.set("sub_emitter_count", pec->sub_emitter_count);
            pej.set("ribbon_enabled", pec->ribbon_enabled);
            pej.set("ribbon_max_points", pec->ribbon_max_points);
            if (!pec->texture_uri.empty()) pej.set("texture_uri", pec->texture_uri);
            if (!pec->vfx_uri.empty()) pej.set("vfx_uri", pec->vfx_uri);
            ej.set("particle_emitter", std::move(pej));
        }
        if (const auto* tc = w.get<ecs::TerrainComponent>(e)) {
            JsonValue tj = JsonValue::make_object();
            tj.set("width", tc->width);
            tj.set("depth", tc->depth);
            tj.set("world_size_x", tc->world_size_x);
            tj.set("world_size_z", tc->world_size_z);
            tj.set("height_scale", tc->height_scale);
            tj.set("visible", tc->visible);
            tj.set("cast_shadows", tc->cast_shadows);
            tj.set("enable_collider", tc->enable_collider);
            ej.set("terrain", std::move(tj));
        }
        if (const auto* fc = w.get<ecs::FoliageComponent>(e)) {
            JsonValue fj = JsonValue::make_object();
            fj.set("foliage_uri", fc->foliage_uri);
            fj.set("terrain_entity", fc->terrain_entity_name);
            fj.set("visible", fc->visible);
            fj.set("cast_shadows", fc->cast_shadows);
            fj.set("global_wind_strength", fc->global_wind_strength);
            fj.set("global_cull_scale", fc->global_cull_scale);
            size_t lcnt = 0u;
            size_t icnt = 0u;
            JsonValue larr = JsonValue::make_array();
            if (auto fd = terrain::foliage_data_from_component(*fc)) {
                lcnt = fd->layer_count();
                icnt = fd->total_instance_count();
                for (const auto& l : fd->layers()) {
                    JsonValue lj = JsonValue::make_object();
                    lj.set("name", l.desc.name);
                    lj.set("mesh", l.desc.mesh_uri);
                    lj.set("instances", static_cast<uint64_t>(l.instances.size()));
                    lj.set("cull_distance", l.desc.cull_distance_m);
                    lj.set("visible", l.desc.visible);
                    larr.push_back(std::move(lj));
                }
            }
            fj.set("layer_count", static_cast<uint64_t>(lcnt));
            fj.set("total_instances", static_cast<uint64_t>(icnt));
            fj.set("layers", std::move(larr));
            ej.set("foliage", std::move(fj));
        }
        if (const auto* mr = w.get<ecs::MeshRendererComponent>(e)) {
            ej.set("visible", mr->visible);
            ej.set("mesh_asset_id", mr->mesh_asset_id);
        }
        if (const auto* mat = w.get<ecs::MaterialComponent>(e)) {
            JsonValue mj = JsonValue::make_object();
            mj.set("base_color", float4_to_json(mat->base_color));
            mj.set("roughness", mat->roughness);
            mj.set("metallic", mat->metallic);
            ej.set("material", std::move(mj));
        }
        if (const auto* au = w.get<ecs::AudioSourceComponent>(e)) {
            JsonValue aj = JsonValue::make_object();
            aj.set("volume", au->volume);
            aj.set("playing", au->playing);
            aj.set("looping", au->looping);
            ej.set("audio", std::move(aj));
        }
        if (const auto* sk = w.get<ecs::SkinnedMeshComponent>(e)) {
            JsonValue sj = JsonValue::make_object();
            sj.set("clip_index", sk->active_clip_index);
            sj.set("playing", sk->playing);
            sj.set("playback_time", sk->time_sec);
            ej.set("skeleton", std::move(sj));
        }
        ents.push_back(std::move(ej));
    }
    out.set("entities", std::move(ents));

    if (include_physics) {
        const physics::PhysicsStats ps = phys.stats();
        JsonValue pj = JsonValue::make_object();
        pj.set("body_count", ps.body_count);
        pj.set("awake_count", ps.awake_count);
        pj.set("sleeping_count", ps.sleeping_count);
        pj.set("active_contacts", ps.active_contacts);
        pj.set("active_triggers", ps.active_triggers);
        pj.set("joint_count", ps.joint_count);
        pj.set("island_count", ps.island_count);
        pj.set("step_ms", ps.step_ms);

        JsonValue evs = JsonValue::make_array();
        if (play_.active) {
            for (const auto& ev : play_.events) {
                JsonValue ej = JsonValue::make_object();
                ej.set("tick", ev.tick);
                ej.set("type", event_type_str(ev.type));
                ej.set("entity_a", ev.entity_a);
                ej.set("entity_b", ev.entity_b);
                ej.set("is_trigger", ev.is_trigger);
                ej.set("impulse", ev.impulse);
                ej.set("point", vec3_to_json(ev.point));
                ej.set("normal", vec3_to_json(ev.normal));
                evs.push_back(std::move(ej));
            }
        }
        pj.set("events", std::move(evs));
        out.set("physics", std::move(pj));
    }

    if (include_ui) {
        JsonValue uj = JsonValue::make_object();
        uj.set("initialized", uictx.is_initialized());
        uj.set("widget_spec_count", static_cast<uint64_t>(ui_specs_.size()));
        uj.set("live_node_count", uictx.is_initialized() ? static_cast<uint64_t>(uictx.tree().live_count()) : uint64_t{0});
        uj.set("draw_command_count", uictx.is_initialized() ? static_cast<uint64_t>(uictx.draw_list().commands().size()) : uint64_t{0});
        uj.set("vertex_count", uictx.is_initialized() ? static_cast<uint64_t>(uictx.draw_list().vertices().size()) : uint64_t{0});
        std::string focused_name;
        if (uictx.is_initialized()) {
            if (const auto* fn = uictx.tree().get(uictx.input_router().focused_node())) {
                focused_name = fn->name;
            }
        }
        uj.set("focused_node", focused_name);
        out.set("ui", std::move(uj));
    }

    if (include_memory) {
        out.set("memory", memory_tracker_to_json());
    }

    if (include_residency) {
        const assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
        const assets::ResidencyStats rs = reg.residency_stats();
        const assets::ResidencyBudgetConfig rcfg = reg.residency_budget();
        const assets::AsyncLoadStats astats = reg.async_stats();
        JsonValue rj = JsonValue::make_object();
        rj.set("tracked_count", rs.tracked_count);
        rj.set("resident_count", rs.resident_count);
        rj.set("pinned_count", rs.pinned_count);
        rj.set("queued_count", rs.queued_count);
        rj.set("streaming_count", rs.streaming_count);
        rj.set("unloaded_count", rs.unloaded_count);
        rj.set("evicting_count", rs.evicting_count);
        rj.set("cpu_used_bytes", rs.cpu_used_bytes);
        rj.set("cpu_peak_bytes", rs.cpu_peak_bytes);
        rj.set("cpu_soft_budget_bytes", rs.cpu_soft_budget_bytes);
        rj.set("cpu_hard_budget_bytes", rs.cpu_hard_budget_bytes);
        rj.set("gpu_used_bytes", rs.gpu_used_bytes);
        rj.set("gpu_peak_bytes", rs.gpu_peak_bytes);
        rj.set("gpu_soft_budget_bytes", rs.gpu_soft_budget_bytes);
        rj.set("gpu_hard_budget_bytes", rs.gpu_hard_budget_bytes);
        rj.set("evictions_total", rs.evictions_total);
        rj.set("reloads_total", rs.reloads_total);
        rj.set("budget_overrun_frames", rs.budget_overrun_frames);
        rj.set("thrash_warnings", rs.thrash_warnings);
        rj.set("current_frame", rs.current_frame);
        rj.set("max_async_loads_in_flight", rcfg.max_async_loads_in_flight);
        rj.set("max_evictions_per_frame", rcfg.max_evictions_per_frame);
        rj.set("min_frames_before_evict", rcfg.min_frames_before_evict);
        rj.set("thrash_window_frames", rcfg.thrash_window_frames);
        rj.set("async_pending", static_cast<uint64_t>(reg.pending_async_count()));
        rj.set("async_cancellations", astats.total_cancelled);
        rj.set("async_dedup_hits", astats.total_dedup_hits);
        out.set("residency", std::move(rj));
    }

    {
        JsonValue sj = JsonValue::make_object();
        const assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
        const assets::AsyncLoadStats astats = reg.async_stats();
        const runtime::WorldStreamer* active_streamer =
            (play_.active && play_.session.world_streamer() && play_.session.world_streamer()->is_initialized())
                ? play_.session.world_streamer()
                : world_streamer_;
        const bool sactive = (active_streamer != nullptr && active_streamer->is_initialized());
        sj.set("active", sactive);
        if (sactive) {
            const runtime::WorldStreamerStats ss = active_streamer->stats();
            sj.set("total_cells", ss.total_cells);
            sj.set("loaded_cells", ss.loaded_cells);
            sj.set("loading_cells", ss.loading_cells);
            sj.set("hlod_cells", ss.hlod_cells);
            sj.set("hlod_active_count", ss.hlod_cells);
            sj.set("unloaded_cells", ss.unloaded_cells);
            sj.set("failed_cells", ss.failed_cells);
            sj.set("in_flight_jobs", active_streamer->pending_job_count());
            sj.set("retired_jobs_in_flight", ss.retired_jobs_in_flight);
            sj.set("loads_dispatched", ss.total_loads_dispatched);
            sj.set("cells_committed", ss.total_cells_committed);
            sj.set("cells_unloaded", ss.total_cells_unloaded);
            sj.set("cancellations", ss.total_loads_cancelled);
            sj.set("failed_loads", ss.total_failed_loads);
            sj.set("corrupt_recoveries", ss.total_corrupt_recoveries);
            sj.set("asset_dedup_hits", ss.total_asset_dedup_hits);
            sj.set("migrations", ss.total_migrations);
            sj.set("hlod_swaps", ss.total_hlod_swaps);
            sj.set("evicted_meshes", ss.evicted_meshes);
            sj.set("evicted_textures", ss.evicted_textures);
            sj.set("evicted_bytes", ss.evicted_bytes);
        } else {
            sj.set("total_cells", uint32_t{0u});
            sj.set("loaded_cells", uint32_t{0u});
            sj.set("loading_cells", uint32_t{0u});
            sj.set("hlod_cells", uint32_t{0u});
            sj.set("hlod_active_count", uint32_t{0u});
            sj.set("unloaded_cells", uint32_t{0u});
            sj.set("failed_cells", uint32_t{0u});
            sj.set("in_flight_jobs", uint32_t{0u});
            sj.set("retired_jobs_in_flight", uint32_t{0u});
            sj.set("loads_dispatched", uint64_t{0u});
            sj.set("cells_committed", uint64_t{0u});
            sj.set("cells_unloaded", uint64_t{0u});
            sj.set("cancellations", uint64_t{0u});
            sj.set("failed_loads", uint64_t{0u});
            sj.set("corrupt_recoveries", uint64_t{0u});
            sj.set("asset_dedup_hits", uint64_t{0u});
            sj.set("migrations", uint64_t{0u});
            sj.set("hlod_swaps", uint64_t{0u});
            sj.set("evicted_meshes", uint64_t{0u});
            sj.set("evicted_textures", uint64_t{0u});
            sj.set("evicted_bytes", uint64_t{0u});
        }
        sj.set("async_registry_pending", static_cast<uint64_t>(reg.pending_async_count()));
        sj.set("async_registry_cancellations", astats.total_cancelled);
        sj.set("async_registry_dedup_hits", astats.total_dedup_hits);
        out.set("streaming", std::move(sj));
    }

    {
        JsonValue qj = JsonValue::make_object();
        const runtime::SequencePlayer* active_seq =
            (play_.active && play_.session.sequence_player().is_loaded())
                ? &play_.session.sequence_player()
                : sequence_player_;
        const bool qloaded = (active_seq != nullptr && active_seq->is_loaded());
        qj.set("loaded", qloaded);
        qj.set("active", qloaded && active_seq->is_active());
        if (qloaded) {
            qj.set("name", active_seq->document().name);
            qj.set("uri", active_seq->source_uri());
            qj.set("time_sec", static_cast<double>(active_seq->time_sec()));
            qj.set("duration_sec", static_cast<double>(active_seq->duration_sec()));
            qj.set("playing", active_seq->is_playing());
            qj.set("paused", active_seq->is_paused());
            qj.set("loop", active_seq->loop());
            qj.set("playback_rate", static_cast<double>(active_seq->playback_rate()));
            qj.set("camera_overridden", active_seq->camera_overridden());
            qj.set("camera_restored", active_seq->camera_restored());
            qj.set("cues_fired", active_seq->cues_fired_total());
        } else {
            qj.set("name", std::string());
            qj.set("uri", std::string());
            qj.set("time_sec", 0.0);
            qj.set("duration_sec", 0.0);
            qj.set("playing", false);
            qj.set("paused", false);
            qj.set("loop", false);
            qj.set("playback_rate", 1.0);
            qj.set("camera_overridden", false);
            qj.set("camera_restored", false);
            qj.set("cues_fired", uint32_t{0u});
        }
        out.set("sequence", std::move(qj));
    }

    if (play_.active) {
        JsonValue sub = JsonValue::make_object();
        const auto pstats = play_.session.particles().stats();
        JsonValue partj = JsonValue::make_object();
        partj.set("particles_alive", pstats.particles_alive);
        partj.set("emitter_count", pstats.emitter_count);
        sub.set("particles", std::move(partj));

        JsonValue animj = JsonValue::make_object();
        animj.set("active", play_.session.animation() != nullptr);
        animj.set("bound_entities", play_.session.animation()
            ? static_cast<uint64_t>(play_.session.animation()->bound_entity_count()) : uint64_t{0});
        animj.set("anim_graphs", play_.session.animation()
            ? static_cast<uint64_t>(play_.session.animation()->anim_graph_count()) : uint64_t{0});
        sub.set("animation", std::move(animj));

        JsonValue aij = JsonValue::make_object();
        aij.set("active", play_.session.ai() != nullptr);
        aij.set("agent_count", play_.session.ai()
            ? static_cast<uint64_t>(play_.session.ai()->agent_count()) : uint64_t{0});
        sub.set("ai", std::move(aij));

        JsonValue scrj = JsonValue::make_object();
        scrj.set("active", play_.session.scripts() != nullptr);
        sub.set("scripts", std::move(scrj));

        JsonValue audj = JsonValue::make_object();
        audj.set("active", play_.session.audio() != nullptr && play_.session.audio()->is_initialized());
        audj.set("headless", play_.session.audio() ? play_.session.audio()->is_headless() : true);
        audj.set("active_voices", (play_.session.audio() && play_.session.audio()->is_initialized())
            ? play_.session.audio()->stats().active_voices : uint32_t{0u});
        sub.set("audio", std::move(audj));

        out.set("subsystems", std::move(sub));
    }

    {
        JsonValue pj = JsonValue::make_object();
        JsonValue pnames = JsonValue::make_array();
        JsonValue ptools = JsonValue::make_array();
        if (plugin_manager_) {
            for (const auto& info : plugin_manager_->loaded_plugins()) {
                pnames.push_back(info.name);
            }
            for (const auto& pt : plugin_manager_->mcp_tools()) {
                ptools.push_back(pt.name);
            }
            pj.set("count", static_cast<uint64_t>(plugin_manager_->plugin_count()));
        } else {
            pj.set("count", uint64_t{0ULL});
        }
        pj.set("names", std::move(pnames));
        pj.set("tools", std::move(ptools));
        out.set("plugins", std::move(pj));
    }

    if (include_scheduler) {
        const ecs::SystemScheduleReport srep = play_.active
            ? play_.session.schedule_report()
            : runtime::SimulationSession::build_canonical_schedule_report(plugin_manager_);
        if (auto parsed_sched = scene::parse_json(srep.to_json())) {
            JsonValue sj = std::move(*parsed_sched);
            if (include_scheduler_dot) {
                sj.set("dot", srep.to_dot());
            }
            out.set("scheduler", std::move(sj));
        }
    }

    return out;
}

// ============================================================================
// Tool 9: runtime.assert
// ============================================================================

Result<JsonValue> AuthoringSession::tool_runtime_assert(const JsonValue& args) {
    const auto* arr = args.find("assertions");
    if (!arr || !arr->is_array()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "runtime.assert requires 'assertions' array"));
    }

    const ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    const physics::PhysicsWorld& phys = play_.active ? play_.session.physics() : edit_physics_;
    const scene::EntityMap& emap = play_.active ? play_.session.entity_map() : edit_entity_map_;

    JsonValue results = JsonValue::make_array();
    uint32_t passed_cnt = 0u;
    uint32_t failed_cnt = 0u;

    for (size_t i = 0; i < arr->array_val.size(); ++i) {
        const JsonValue& a = arr->array_val[i];
        JsonValue r = JsonValue::make_object();
        r.set("index", static_cast<uint64_t>(i));

        std::string type;
        if (!a.is_object() || !try_get_str(a.find("type"), type) || type.empty()) {
            r.set("type", "");
            r.set("passed", false);
            r.set("message", "Assertion missing 'type'");
            ++failed_cnt;
            results.push_back(std::move(r));
            continue;
        }
        r.set("type", type);

        bool ok = false;
        std::string msg;

        if (type == "entity_exists") {
            std::string ename;
            bool expected = true;
            (void)try_get_str(a.find("entity"), ename);
            (void)try_get_bool(a.find("expected"), expected);
            const bool exists = emap.entities.contains(ename);
            ok = (exists == expected);
            msg = ok ? "OK" : std::format("Entity '{}' exists={} (expected {})", ename, exists, expected);
            r.set("actual", exists);
            r.set("expected", expected);
        } else if (type == "entity_count_eq") {
            uint32_t exp = 0u;
            const uint32_t act = static_cast<uint32_t>(emap.entities.size());
            if (!try_get_u32(a.find("expected"), exp)) {
                msg = "entity_count_eq requires uint 'expected'";
            } else {
                ok = (act == exp);
                msg = ok ? "OK" : std::format("entity_count={} (expected {})", act, exp);
                r.set("actual", act);
                r.set("expected", exp);
            }
        } else if (type == "pos_near") {
            std::string ename;
            Float3 exp{};
            float tol = 0.05f;
            (void)try_get_str(a.find("entity"), ename);
            (void)try_get_f32(a.find("tolerance"), tol);
            if (!try_get_float3(a.find("expected"), exp)) {
                msg = "pos_near requires [x,y,z] 'expected'";
            } else if (auto it = emap.entities.find(ename); it == emap.entities.end()) {
                msg = "Entity not found: " + ename;
            } else if (const auto* tf = w.get<ecs::TransformComponent>(it->second)) {
                const float dist = (Vec3(tf->position) - Vec3(exp)).length();
                ok = (dist <= std::max(0.0f, tol));
                msg = ok ? "OK" : std::format("Distance {:.4f} > tolerance {:.4f}", dist, tol);
                r.set("actual", float3_to_json(tf->position));
                r.set("expected", float3_to_json(exp));
                r.set("distance", dist);
            }
        } else if (type == "vel_near") {
            std::string ename;
            Float3 exp{};
            float tol = 0.05f;
            (void)try_get_str(a.find("entity"), ename);
            (void)try_get_f32(a.find("tolerance"), tol);
            if (!try_get_float3(a.find("expected"), exp)) {
                msg = "vel_near requires [x,y,z] 'expected'";
            } else if (auto it = emap.entities.find(ename); it == emap.entities.end()) {
                msg = "Entity not found: " + ename;
            } else {
                Vec3 act_v = Vec3::zero();
                bool has_v = false;
                if (const auto* rb = w.get<ecs::RigidBodyDescComponent>(it->second);
                    rb && rb->body_handle != physics::kInvalidBody && phys.is_valid_body(rb->body_handle)) {
                    act_v = phys.body_linear_velocity(rb->body_handle);
                    has_v = true;
                } else if (play_.active) {
                    if (const auto* cc = play_.session.find_character_controller(ename)) {
                        act_v = cc->velocity();
                        has_v = true;
                    }
                }
                if (!has_v) {
                    msg = "Entity has no velocity source: " + ename;
                } else {
                    const float dist = (act_v - Vec3(exp)).length();
                    ok = (dist <= std::max(0.0f, tol));
                    msg = ok ? "OK" : std::format("Velocity delta {:.4f} > tolerance {:.4f}", dist, tol);
                    r.set("actual", vec3_to_json(act_v));
                    r.set("expected", float3_to_json(exp));
                }
            }
        } else if (type == "grounded") {
            std::string ename;
            bool exp = true;
            (void)try_get_str(a.find("entity"), ename);
            (void)try_get_bool(a.find("expected"), exp);
            bool act = false;
            bool found = false;
            if (play_.active && play_.session.find_character_controller(ename) != nullptr) {
                act = play_.session.find_character_controller(ename)->is_grounded();
                found = true;
            } else if (auto it = emap.entities.find(ename); it != emap.entities.end()) {
                if (const auto* ccc = w.get<ecs::CharacterControllerComponent>(it->second)) {
                    act = ccc->grounded;
                    found = true;
                }
            }
            if (!found) {
                msg = "CharacterController not found on entity: " + ename;
            } else {
                ok = (act == exp);
                msg = ok ? "OK" : std::format("grounded={} (expected {})", act, exp);
                r.set("actual", act);
                r.set("expected", exp);
            }
        } else if (type == "contact_occurred" || type == "trigger_occurred") {
            const bool want_trigger = (type == "trigger_occurred");
            std::string ea, eb;
            bool exp = true;
            (void)try_get_str(a.find("entity"), ea);
            (void)try_get_str(a.find("other_entity"), eb);
            (void)try_get_bool(a.find("expected"), exp);

            bool matched = false;
            if (play_.active) {
                for (const auto& ev : play_.events) {
                    if (ev.is_trigger != want_trigger) continue;
                    const bool match_a = ea.empty() || ev.entity_a == ea || ev.entity_b == ea;
                    const bool match_b = eb.empty() || ev.entity_a == eb || ev.entity_b == eb;
                    if (match_a && match_b) {
                        matched = true;
                        break;
                    }
                }
            }
            ok = (matched == exp);
            msg = ok ? "OK" : std::format("{}={} (expected {})", type, matched, exp);
            r.set("actual", matched);
            r.set("expected", exp);
        } else if (type == "live_bytes_zero") {
            std::string tag_name;
            uint64_t bytes = MemoryTracker::total_live_bytes();
            if (try_get_str(a.find("tag"), tag_name) && !tag_name.empty()) {
                MemoryTag tag{};
                if (parse_memory_tag(tag_name, tag)) {
                    bytes = MemoryTracker::stats(tag).current_bytes;
                } else {
                    msg = "Unknown MemoryTag: " + tag_name;
                    r.set("passed", false);
                    r.set("message", msg);
                    ++failed_cnt;
                    results.push_back(std::move(r));
                    continue;
                }
            }
            ok = (bytes == 0ULL);
            msg = ok ? "OK" : std::format("live_bytes={} (expected 0)", bytes);
            r.set("actual", bytes);
            r.set("expected", uint64_t{0});
        } else if (type == "state_hash_eq") {
            uint64_t exp_hash = 0ULL;
            const JsonValue* hv = a.find("hash") ? a.find("hash") : a.find("expected");
            if (!try_get_u64(hv, exp_hash)) {
                msg = "state_hash_eq requires hex/uint64 'hash' or 'expected'";
            } else {
                const uint64_t act_hash = play_.active
                    ? play_.session.compute_simulation_state_hash()
                    : runtime::compute_simulation_state_hash(w, phys);
                ok = (act_hash == exp_hash);
                msg = ok ? "OK" : std::format("hash {} != expected {}", hex_u64(act_hash), hex_u64(exp_hash));
                r.set("actual", hex_u64(act_hash));
                r.set("expected", hex_u64(exp_hash));
            }
        } else {
            msg = "Unknown assertion type: " + type;
        }

        r.set("passed", ok);
        r.set("message", std::move(msg));
        if (ok) ++passed_cnt;
        else ++failed_cnt;
        results.push_back(std::move(r));
    }

    JsonValue out = JsonValue::make_object();
    out.set("passed", failed_cnt == 0u);
    out.set("passed_count", passed_cnt);
    out.set("failed_count", failed_cnt);
    out.set("results", std::move(results));
    return out;
}

// ============================================================================
// Tool 10: render.capture
// ============================================================================

Result<JsonValue> AuthoringSession::tool_render_capture(const JsonValue& args) {
    if (!gpu_backend_) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "render.capture requires Vulkan GPU backend (unavailable in CPU-only build)"));
    }

    RenderCaptureRequest req{};
    std::string out_path_str;
    if (!try_get_str(args.find("out_path"), out_path_str) || out_path_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render.capture requires 'out_path'"));
    }
    req.out_path = out_path_str;

    (void)try_get_str(args.find("camera"), req.camera_name);
    if (const auto* pv = args.find("pos")) {
        if (!try_get_float3(pv, req.pos)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capture 'pos'"));
        }
        req.has_custom_pose = true;
    }
    if (const auto* lv = args.find("look_at")) {
        if (!try_get_float3(lv, req.look_at)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capture 'look_at'"));
        }
        req.has_custom_pose = true;
    }
    if (const auto* fv = args.find("fov")) {
        if (!try_get_f32(fv, req.fov) || req.fov <= 1.0f || req.fov >= 179.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capture 'fov'"));
        }
    }
    if (const auto* wv = args.find("width")) {
        if (!try_get_u32(wv, req.width) || req.width == 0u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capture 'width'"));
        }
    }
    if (const auto* hv = args.find("height")) {
        if (!try_get_u32(hv, req.height) || req.height == 0u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capture 'height'"));
        }
    }
    (void)try_get_bool(args.find("nextgen"), req.nextgen);
    if (const auto* dvv = args.find("debug_view")) {
        std::string dv_str;
        if (!try_get_str(dvv, dv_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capture 'debug_view'"));
        }
        auto parsed = rhi::parse_debug_view_mode(dv_str);
        if (!parsed) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Unknown render.capture 'debug_view': " + dv_str));
        }
        req.debug_view = *parsed;
    }
    if (const auto* dov = args.find("debug_overlays")) {
        if (!dov->is_array()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "render.capture 'debug_overlays' must be an array of strings"));
        }
        for (const JsonValue& elem : dov->array_val) {
            if (!elem.is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "render.capture 'debug_overlays' elements must be strings"));
            }
            auto bit = editor::parse_debug_overlay_flag(elem.string_val);
            if (!bit) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "Unknown render.capture debug overlay: " + elem.string_val));
            }
            req.debug_overlays |= *bit;
        }
    }
    std::string ref_str, diff_str;
    if (try_get_str(args.find("reference_path"), ref_str)) req.reference_path = ref_str;
    if (try_get_str(args.find("diff_out_path"), diff_str)) req.diff_out_path = diff_str;

    ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
    ui::UiContext* uictx = (play_.active && play_.session.ui_context() != nullptr)
        ? play_.session.ui_context() : &edit_ui_;
    req.debug_physics = play_.active ? &play_.session.physics() : &edit_physics_;
    req.debug_crowd = play_.active ? play_.session.crowd_manager() : nullptr;
    req.debug_ai = play_.active ? play_.session.ai() : nullptr;
    req.debug_world_streamer = play_.active && play_.session.world_streamer() != nullptr
        ? play_.session.world_streamer()
        : world_streamer_;

    auto cap = gpu_backend_->capture_render(doc_, w, reg, uictx, req);
    if (!cap) return std::unexpected(cap.error());

    JsonValue out = JsonValue::make_object();
    out.set("output_path", cap->output_path.string());
    out.set("width", cap->width);
    out.set("height", cap->height);
    out.set("camera_used", cap->camera_used);
    out.set("debug_view", cap->debug_view_used);
    out.set("debug_overlay_lines", cap->debug_overlay_lines);
    out.set("has_ui_overlay", cap->has_ui_overlay);
    if (cap->has_diff) {
        JsonValue dj = JsonValue::make_object();
        dj.set("dimensions_match", cap->dimensions_match);
        dj.set("ssim", cap->ssim);
        dj.set("psnr_db", std::isfinite(cap->psnr_db) ? JsonValue(cap->psnr_db) : JsonValue(999.0));
        dj.set("mae", cap->mae);
        dj.set("max_channel_diff", static_cast<uint32_t>(cap->max_channel_diff));
        out.set("diff", std::move(dj));
    }
    return out;
}

// ============================================================================
// Tool 21: render.capabilities
// ============================================================================

Result<JsonValue> AuthoringSession::tool_render_capabilities(const JsonValue& args) {
    RenderCapabilitiesRequest req;
    std::string gpu_str;
    if (const auto* gv = args.find("gpu")) {
        if (!try_get_str(gv, gpu_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid render.capabilities 'gpu'"));
        }
        auto parsed = rhi::parse_vk_device_selection(gpu_str);
        if (!parsed) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid render.capabilities 'gpu': " + parsed.error().message));
        }
        req.device_selection.gpu_index = parsed->gpu_index;
        req.device_selection.name_substr = std::move(parsed->name_substr);
        req.device_selection.vendor_id = parsed->vendor_id;
        req.device_selection.device_type = parsed->device_type;
    }
    (void)try_get_bool(args.find("nextgen"), req.nextgen);
    (void)try_get_bool(args.find("p3_all"), req.p3_all);
    (void)try_get_bool(args.find("prefer_mesh_shaders"), req.prefer_mesh_shaders);
    (void)try_get_str(args.find("upscaler_backend"), req.upscaler_backend);
    (void)try_get_str(args.find("upscaler_quality"), req.upscaler_quality);
    (void)try_get_u32(args.find("upscaler_circuit_breaker_threshold"), req.upscaler_circuit_breaker_threshold);
    (void)try_get_u32(args.find("probe_frames"), req.probe_frames);
    req.upscaler_circuit_breaker_threshold = std::max(req.upscaler_circuit_breaker_threshold, 1u);
    req.probe_frames = std::min(req.probe_frames, 16u);
    (void)try_get_bool(args.find("enable_sync_validation"), req.enable_sync_validation);
    req.plugin_manager = plugin_manager_;

    rhi::HardwareFeatureReport rep{};
    if (gpu_backend_) {
        auto qres = gpu_backend_->query_capabilities(req);
        if (!qres) {
            return std::unexpected(qres.error());
        }
        rep = std::move(*qres);
    } else {
        if (!req.device_selection.is_empty()) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Vulkan GPU selector '" + req.device_selection.describe() +
                    "' requires Vulkan GPU backend (unavailable in CPU-only session)"));
        }
        rep = rhi::make_non_vulkan_feature_report(
            "software", "Vulkan GPU backend not attached to AuthoringSession (CPU-only mode)");
    }

    std::vector<rhi::RhiBackendInfo> backends = rhi::enumerate_rhi_backends();
    if (rep.vulkan_active && rep.selected_device.has_value()) {
        const rhi::VulkanDeviceSummary& sd = *rep.selected_device;
        for (auto& b : backends) {
            if (b.kind == rhi::RhiBackendKind::Vulkan) {
                b.runtime_available = true;
                b.caps.device_name = sd.device_name;
                b.caps.api_version = "Vulkan " + sd.api_version;
                b.caps.driver_info = sd.driver_info.empty()
                    ? sd.driver_name
                    : (sd.driver_name + " (" + sd.driver_info + ")");
                b.caps.hardware_accelerated = sd.hardware_accelerated;
                b.caps.supports_compute = true;
                b.caps.supports_mesh_shaders = sd.has_mesh_shader;
                b.caps.supports_ray_tracing = sd.has_ray_query || sd.has_ray_tracing_pipeline;
                b.caps.supports_bindless = sd.has_bindless_textures;
                b.caps.max_texture_dim = sd.max_image_dimension_2d;
                b.caps.dedicated_vram_bytes = sd.dedicated_vram_bytes;
                const double vram_mib = static_cast<double>(sd.dedicated_vram_bytes) / (1024.0 * 1024.0);
                b.detail = std::format("{} ({}, {}, {:.0f} MiB VRAM, RT={}, MeshShader={}, Bindless={})",
                                       b.caps.device_name,
                                       b.caps.api_version,
                                       b.caps.driver_info,
                                       vram_mib,
                                       b.caps.supports_ray_tracing ? "yes" : "no",
                                       b.caps.supports_mesh_shaders ? "yes" : "no",
                                       b.caps.supports_bindless ? "yes" : "no");
                break;
            }
        }
    }
    const rhi::RhiBackendKind auto_backend = rhi::resolve_rhi_backend_from(rhi::RhiBackendKind::Auto, backends);

    JsonValue out = JsonValue::make_object();
    out.set("active_backend", rep.backend);
    out.set("auto_backend", std::string(rhi::to_string(auto_backend)));
    out.set("vulkan_active", rep.vulkan_active);

    JsonValue backends_arr = JsonValue::make_array();
    for (const auto& b : backends) {
        JsonValue bj = JsonValue::make_object();
        bj.set("name", b.name);
        bj.set("compiled_in", b.compiled_in);
        bj.set("runtime_available", b.runtime_available);
        bj.set("device_name", b.caps.device_name);
        bj.set("api_version", b.caps.api_version);
        bj.set("driver_info", b.caps.driver_info);
        bj.set("dedicated_vram_bytes", b.caps.dedicated_vram_bytes);
        bj.set("hardware_accelerated", b.caps.hardware_accelerated);
        bj.set("detail", b.detail);
        backends_arr.push_back(std::move(bj));
    }
    out.set("rhi_backends", std::move(backends_arr));

    JsonValue vk_arr = JsonValue::make_array();
    for (const auto& d : rep.enumerated_devices) {
        if (auto parsed = scene::parse_json(rhi::to_json(d, 0))) {
            vk_arr.push_back(std::move(*parsed));
        }
    }
    out.set("vulkan_devices", std::move(vk_arr));

    if (rep.selected_device.has_value()) {
        if (auto parsed = scene::parse_json(rhi::to_json(*rep.selected_device, 0))) {
            out.set("selected_device", std::move(*parsed));
        }
    } else {
        out.set("selected_device", JsonValue(nullptr));
    }

    JsonValue active_arr = JsonValue::make_array();
    for (const std::string& name : rep.active_feature_names()) {
        active_arr.push_back(name);
    }
    out.set("active_features", std::move(active_arr));

    JsonValue fallback_arr = JsonValue::make_array();
    for (const std::string& name : rep.fallback_feature_names()) {
        fallback_arr.push_back(name);
    }
    out.set("fallback_features", std::move(fallback_arr));

    if (auto parsed_rep = scene::parse_json(rhi::to_json(rep, 0))) {
        if (const auto* ut = parsed_rep->find("upscaler_telemetry")) {
            out.set("upscaler_telemetry", *ut);
        }
        if (const auto* ue = parsed_rep->find("upscaler_evidence")) {
            out.set("upscaler_evidence", *ue);
        }
        out.set("hardware_feature_report", std::move(*parsed_rep));
    }
    return out;
}

// ============================================================================
// Tool 30: render.validate_hardware
// ============================================================================

Result<JsonValue> AuthoringSession::tool_render_validate_hardware(const JsonValue& args) {
    render::HardwareRenderValidationConfig cfg{};
    cfg.backend = gpu_backend_ ? std::string("all") : std::string("software");
    cfg.strict = true;
    cfg.width = 256u;
    cfg.height = 144u;
    if (!project_dir_.empty()) {
        cfg.project_root = project_dir_;
    }

    auto parse_opt_bool = [&](std::string_view key, bool& out_b) -> Status {
        if (const auto* val = args.find(key)) {
            if (!try_get_bool(val, out_b)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Invalid render.validate_hardware '" + std::string(key) + "' (expected boolean)"));
            }
        }
        return {};
    };
    auto parse_opt_u32_range = [&](std::string_view key, uint32_t min_v, uint32_t max_v, uint32_t& out_u) -> Status {
        if (const auto* val = args.find(key)) {
            uint32_t parsed_u = 0u;
            if (!try_get_u32(val, parsed_u) || parsed_u < min_v || parsed_u > max_v) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    std::format("Invalid render.validate_hardware '{}' (expected integer in [{}..{}])",
                                key, min_v, max_v)));
            }
            out_u = parsed_u;
        }
        return {};
    };
    auto parse_opt_str = [&](std::string_view key, std::string& out_s) -> Status {
        if (const auto* val = args.find(key)) {
            if (!try_get_str(val, out_s)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Invalid render.validate_hardware '" + std::string(key) + "' (expected string)"));
            }
        }
        return {};
    };

    if (auto st = parse_opt_str("backend", cfg.backend); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_bool("all_gpus", cfg.all_gpus); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_bool("sync_validation", cfg.sync_validation); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_bool("strict", cfg.strict); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_bool("probe_optional_validation", cfg.probe_optional_validation); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_bool("run_cross_gpu_parity", cfg.run_cross_gpu_parity); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_bool("verify_upscaler_recovery", cfg.verify_upscaler_recovery); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_u32_range("width", 64u, 1920u, cfg.width); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_u32_range("height", 64u, 1080u, cfg.height); !st) return std::unexpected(st.error());

    if (const auto* gv = args.find("gpu")) {
        std::string gpu_str;
        if (!try_get_str(gv, gpu_str)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Invalid render.validate_hardware 'gpu'"));
        }
        auto parsed = rhi::parse_vk_device_selection(gpu_str);
        if (!parsed) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid render.validate_hardware 'gpu': " + parsed.error().message));
        }
        cfg.gpu_selection = *parsed;
    }

    if (const auto* fv = args.find("features")) {
        if (!fv->is_array()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "render.validate_hardware 'features' must be an array of strings"));
        }
        for (const auto& item : fv->array_val) {
            if (!item.is_string()) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument, "render.validate_hardware 'features' elements must be strings"));
            }
            cfg.feature_filter.push_back(item.string_val);
        }
    }

    std::string cap_dir_str;
    if (auto st = parse_opt_str("save_captures_dir", cap_dir_str); !st) return std::unexpected(st.error());
    if (!cap_dir_str.empty()) {
        cfg.save_captures_dir = cap_dir_str;
    }
    std::string out_rep_str;
    if (auto st = parse_opt_str("output_report_path", out_rep_str); !st) return std::unexpected(st.error());
    std::string root_str;
    if (auto st = parse_opt_str("project_root", root_str); !st) return std::unexpected(st.error());
    if (!root_str.empty()) {
        cfg.project_root = root_str;
    }

    if (cfg.backend != "all" && cfg.backend != "vulkan" &&
        cfg.backend != "opengl" && cfg.backend != "software") {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Unknown render.validate_hardware 'backend': " + cfg.backend));
    }

    render::HardwareRenderValidationReport report{};
    bool cpu_only_session = false;
    if (gpu_backend_) {
        auto vres = gpu_backend_->validate_hardware(cfg);
        if (!vres) {
            return std::unexpected(vres.error());
        }
        report = std::move(*vres);
    } else {
        cpu_only_session = true;
        if (!cfg.gpu_selection.is_empty()) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Vulkan GPU selector '" + cfg.gpu_selection.describe() +
                    "' requires GPU backend (unavailable in CPU-only session)"));
        }
        if (cfg.sync_validation) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Vulkan synchronization validation requires GPU backend (unavailable in CPU-only session)"));
        }
        if (cfg.backend == "vulkan" || cfg.backend == "opengl") {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Backend '" + cfg.backend + "' requires GPU backend (unavailable in CPU-only session)"));
        }
        auto sw_res = render::run_software_hardware_validation(cfg);
        if (!sw_res) {
            return std::unexpected(sw_res.error());
        }
        report = std::move(*sw_res);
    }

    if (!out_rep_str.empty()) {
        if (auto wst = render::write_hardware_validation_report_json(out_rep_str, report); !wst) {
            return std::unexpected(wst.error());
        }
    }

    JsonValue out = render::to_json_value(report);
    out.set("gpu_backend_attached", !cpu_only_session);
    if (!out_rep_str.empty()) {
        out.set("output_report_path", out_rep_str);
    }
    return out;
}

// ============================================================================
// Tool 11: physics.debug
// ============================================================================

Result<JsonValue> AuthoringSession::tool_physics_debug(const JsonValue& args) {
    bool include_bodies = true;
    bool include_joints = true;
    bool include_events = true;
    bool include_controllers = true;
    (void)try_get_bool(args.find("include_bodies"), include_bodies);
    (void)try_get_bool(args.find("include_joints"), include_joints);
    (void)try_get_bool(args.find("include_events"), include_events);
    (void)try_get_bool(args.find("include_controllers"), include_controllers);

    const ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    const physics::PhysicsWorld& phys = play_.active ? play_.session.physics() : edit_physics_;
    const physics::PhysicsStats ps = phys.stats();

    JsonValue out = JsonValue::make_object();
    JsonValue sj = JsonValue::make_object();
    sj.set("body_count", ps.body_count);
    sj.set("awake_count", ps.awake_count);
    sj.set("sleeping_count", ps.sleeping_count);
    sj.set("active_contacts", ps.active_contacts);
    sj.set("active_triggers", ps.active_triggers);
    sj.set("joint_count", ps.joint_count);
    sj.set("island_count", ps.island_count);
    sj.set("step_ms", ps.step_ms);
    sj.set("gravity", vec3_to_json(phys.gravity()));
    out.set("stats", std::move(sj));

    if (include_bodies) {
        std::vector<physics::PhysicsWorld::BodyDebugInfo> bodies;
        phys.collect_debug_bodies(bodies);
        JsonValue barr = JsonValue::make_array();
        for (const auto& b : bodies) {
            JsonValue bj = JsonValue::make_object();
            bj.set("handle", b.handle);
            bj.set("entity", entity_name_for(w, b.entity));
            bj.set("type", body_type_str(b.type));
            bj.set("shape", shape_type_str(b.shape_type));
            bj.set("pos", vec3_to_json(b.position));
            bj.set("rot_quat", quat_to_json(b.rotation));
            bj.set("linear_velocity", vec3_to_json(b.linear_velocity));
            bj.set("angular_velocity", vec3_to_json(b.angular_velocity));
            bj.set("aabb_min", vec3_to_json(b.aabb_min));
            bj.set("aabb_max", vec3_to_json(b.aabb_max));
            bj.set("mass", b.mass);
            bj.set("sleeping", b.sleeping);
            bj.set("is_trigger", b.is_trigger);
            bj.set("enable_ccd", b.enable_ccd);
            bj.set("collision_layer", b.collision_layer);
            bj.set("collision_mask", b.collision_mask);
            barr.push_back(std::move(bj));
        }
        out.set("bodies", std::move(barr));
    }

    if (include_joints) {
        std::vector<physics::PhysicsWorld::JointDebugInfo> joints;
        phys.collect_debug_joints(joints);
        JsonValue jarr = JsonValue::make_array();
        for (const auto& j : joints) {
            JsonValue jj = JsonValue::make_object();
            jj.set("handle", j.handle);
            jj.set("type", joint_type_str(j.type));
            jj.set("body_a", j.body_a);
            jj.set("body_b", j.body_b);
            jj.set("broken", j.broken);
            jj.set("enable_limits", j.enable_limits);
            jj.set("enable_motor", j.enable_motor);
            jj.set("break_force", j.break_force);
            jarr.push_back(std::move(jj));
        }
        out.set("joints", std::move(jarr));
    }

    if (include_events) {
        JsonValue earr = JsonValue::make_array();
        if (play_.active) {
            for (const auto& ev : play_.events) {
                JsonValue ej = JsonValue::make_object();
                ej.set("tick", ev.tick);
                ej.set("type", event_type_str(ev.type));
                ej.set("entity_a", ev.entity_a);
                ej.set("entity_b", ev.entity_b);
                ej.set("is_trigger", ev.is_trigger);
                ej.set("impulse", ev.impulse);
                ej.set("point", vec3_to_json(ev.point));
                ej.set("normal", vec3_to_json(ev.normal));
                earr.push_back(std::move(ej));
            }
        }
        out.set("events", std::move(earr));
    }

    if (include_controllers) {
        JsonValue carr = JsonValue::make_array();
        if (play_.active) {
            for (const auto& [name, cc] : play_.session.character_controllers()) {
                JsonValue cj = JsonValue::make_object();
                cj.set("entity", name);
                cj.set("pos", vec3_to_json(cc.position()));
                cj.set("velocity", vec3_to_json(cc.velocity()));
                cj.set("grounded", cc.is_grounded());
                cj.set("hit_wall", cc.hit_wall());
                cj.set("hit_ceiling", cc.hit_ceiling());
                cj.set("stepped_up", cc.stepped_up());
                cj.set("ground_normal", vec3_to_json(cc.ground_normal()));
                carr.push_back(std::move(cj));
            }
        }
        out.set("character_controllers", std::move(carr));
    }

    // On-demand raycast query
    if (const auto* rq = args.find("raycast"); rq && rq->is_object()) {
        Float3 orig{}, dir{0.0f, -1.0f, 0.0f};
        float max_dist = 100.0f;
        if (!try_get_float3(rq->find("origin"), orig) || !try_get_float3(rq->find("dir"), dir)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "raycast requires 'origin' and 'dir' [x,y,z]"));
        }
        if (length_sq(Vec3(dir)) <= 1e-12f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "raycast 'dir' must be non-zero"));
        }
        if (const auto* md = rq->find("max_dist")) {
            if (!try_get_f32(md, max_dist) || max_dist <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid raycast 'max_dist'"));
            }
        }
        const physics::QueryFilter qf = parse_query_filter(*rq);
        const physics::RaycastHit hit = phys.raycast(Vec3(orig), Vec3(dir), max_dist, qf);
        JsonValue hj = JsonValue::make_object();
        hj.set("hit", hit.hit);
        if (hit.hit) {
            hj.set("body_handle", hit.body_handle);
            hj.set("entity", entity_name_for(w, hit.entity));
            hj.set("distance", hit.distance);
            hj.set("point", vec3_to_json(hit.point));
            hj.set("normal", vec3_to_json(hit.normal));
            hj.set("is_trigger", hit.is_trigger);
        }
        out.set("raycast_result", std::move(hj));
    }

    // On-demand sweep_shape query
    if (const auto* sq = args.find("sweep"); sq && sq->is_object()) {
        auto shape = parse_query_shape(*sq);
        if (!shape) return std::unexpected(shape.error());
        Float3 start_pos{}, dir{0.0f, -1.0f, 0.0f};
        float max_dist = 50.0f;
        if (!try_get_float3(sq->find("start_pos"), start_pos) || !try_get_float3(sq->find("dir"), dir)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "sweep requires 'start_pos' and 'dir' [x,y,z]"));
        }
        if (length_sq(Vec3(dir)) <= 1e-12f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "sweep 'dir' must be non-zero"));
        }
        if (const auto* md = sq->find("max_dist")) {
            if (!try_get_f32(md, max_dist) || max_dist <= 0.0f) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid sweep 'max_dist'"));
            }
        }
        const physics::QueryFilter qf = parse_query_filter(*sq);
        const physics::SweepHit hit = phys.sweep_shape(*shape, Vec3(start_pos), Quat::identity(), Vec3(dir), max_dist, qf);
        JsonValue hj = JsonValue::make_object();
        hj.set("hit", hit.hit);
        if (hit.hit) {
            hj.set("toi", hit.toi);
            hj.set("distance", hit.distance);
            hj.set("body_handle", hit.body_handle);
            hj.set("entity", entity_name_for(w, hit.entity));
            hj.set("point", vec3_to_json(hit.point));
            hj.set("normal", vec3_to_json(hit.normal));
            hj.set("started_overlapping", hit.started_overlapping);
            hj.set("is_trigger", hit.is_trigger);
        }
        out.set("sweep_result", std::move(hj));
    }

    // On-demand overlap_shape query
    if (const auto* oq = args.find("overlap"); oq && oq->is_object()) {
        auto shape = parse_query_shape(*oq);
        if (!shape) return std::unexpected(shape.error());
        Float3 pos{};
        if (!try_get_float3(oq->find("pos"), pos)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "overlap requires 'pos' [x,y,z]"));
        }
        const physics::QueryFilter qf = parse_query_filter(*oq);
        std::vector<physics::OverlapHit> hits;
        phys.overlap_shape(*shape, Vec3(pos), Quat::identity(), qf, hits);
        JsonValue harr = JsonValue::make_array();
        for (const auto& h : hits) {
            JsonValue hj = JsonValue::make_object();
            hj.set("body_handle", h.body_handle);
            hj.set("entity", entity_name_for(w, h.entity));
            hj.set("penetration", h.penetration);
            hj.set("point", vec3_to_json(h.point));
            hj.set("normal", vec3_to_json(h.normal));
            hj.set("is_trigger", h.is_trigger);
            harr.push_back(std::move(hj));
        }
        out.set("overlap_results", std::move(harr));
    }

    return out;
}

// ============================================================================
// Tool 12: profiler.capture
// ============================================================================

// Enough for a budget verdict on both paths, allowing for the frames-in-flight GPU timestamp lag.
static constexpr uint32_t kDefaultProfilerCaptureFrames = core::kMinPerfBudgetMeasuredFrames + 10u;

Result<JsonValue> AuthoringSession::tool_profiler_capture(const JsonValue& args) {
    uint32_t frames = kDefaultProfilerCaptureFrames;
    uint32_t width = 640u;
    uint32_t height = 480u;
    bool nextgen = false;
    bool include_gpu = true;
    bool include_scheduler_dot = false;
    std::string export_trace_path_str;
    std::string budget_scene_str;
    std::string budget_dir_str;
    std::string budget_file_str;
    (void)try_get_u32(args.find("frames"), frames);
    (void)try_get_u32(args.find("width"), width);
    (void)try_get_u32(args.find("height"), height);
    (void)try_get_bool(args.find("nextgen"), nextgen);
    (void)try_get_bool(args.find("include_gpu"), include_gpu);
    (void)try_get_bool(args.find("include_scheduler_dot"), include_scheduler_dot);
    if (const auto* tp = args.find("export_chrome_trace_path")) {
        if (!try_get_str(tp, export_trace_path_str) || export_trace_path_str.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid profiler.capture 'export_chrome_trace_path'"));
        }
    }
    if (const auto* bs = args.find("budget_scene")) {
        if (!try_get_str(bs, budget_scene_str) || budget_scene_str.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid profiler.capture 'budget_scene'"));
        }
    }
    if (const auto* bd = args.find("budget_dir")) {
        if (!try_get_str(bd, budget_dir_str) || budget_dir_str.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid profiler.capture 'budget_dir'"));
        }
    }
    if (const auto* bf = args.find("budget_file")) {
        if (!try_get_str(bf, budget_file_str) || budget_file_str.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid profiler.capture 'budget_file'"));
        }
    }
    if (!budget_dir_str.empty() && !budget_file_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "profiler.capture accepts either 'budget_dir' or 'budget_file', not both"));
    }
    frames = std::clamp(frames, 1u, 300u);

    const bool prev_prof_enabled = core::Profiler::is_enabled();
    struct ProfilerCaptureGuard {
        bool restore_enabled = false;
        ~ProfilerCaptureGuard() noexcept {
            if (!restore_enabled) {
                core::Profiler::set_enabled(false);
                core::Profiler::clear();
            }
        }
    } prof_guard{prev_prof_enabled};

    core::Profiler::clear();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("McpSession");

    JsonValue out = JsonValue::make_object();
    out.set("frames", frames);

    bool pipeline_cache_warm = false;
    uint64_t pipeline_cache_bytes = 0u;
    double pipeline_cache_warm_load_ms = 0.0;
    bool pipeline_cache_rebuilt = false;
    core::PipelineHitchStats pipeline_hitch{};

    core::HardwareFingerprint hw_fp =
        core::make_host_hardware_fingerprint("software", 0u, 0u, "Stratum CPU Profiler");
    core::PerfBudgetSample budget_sample{};
    budget_sample.scene = budget_scene_str.empty()
        ? (doc_.name.empty() ? std::string("*") : doc_.name)
        : budget_scene_str;

    if (gpu_backend_ && include_gpu) {
        ecs::World& w = play_.active ? play_.session.world() : edit_world_;
        assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
        ui::UiContext* uictx = (play_.active && play_.session.ui_context() != nullptr)
            ? play_.session.ui_context() : &edit_ui_;
        auto gres = gpu_backend_->profile_frames(doc_, w, reg, uictx, frames, width, height, nextgen);
        if (!gres) return std::unexpected(gres.error());

        pipeline_cache_warm = gres->pipeline_cache_warm;
        pipeline_cache_bytes = gres->pipeline_cache_bytes;
        pipeline_cache_warm_load_ms = gres->pipeline_cache_warm_load_ms;
        pipeline_cache_rebuilt = gres->pipeline_cache_rebuilt;
        pipeline_hitch = gres->pipeline_hitch;

        hw_fp = core::make_host_hardware_fingerprint(
            gres->backend.empty() ? std::string_view("vulkan") : std::string_view(gres->backend),
            gres->vendor_id,
            gres->device_id,
            gres->device_name);
        budget_sample.measured_frames = gres->frames;
        budget_sample.measured_gpu_frames = gres->measured_gpu_frames;
        budget_sample.avg_frame_ms = gres->avg_frame_ms;
        budget_sample.p50_frame_ms = gres->p50_frame_ms;
        budget_sample.p95_frame_ms = gres->p95_frame_ms;
        budget_sample.p99_frame_ms = gres->p99_frame_ms;
        budget_sample.avg_cpu_ms = gres->avg_cpu_ms;
        budget_sample.p50_cpu_ms = gres->p50_cpu_ms;
        budget_sample.p95_cpu_ms = gres->p95_cpu_ms;
        budget_sample.p99_cpu_ms = gres->p99_cpu_ms;
        budget_sample.avg_gpu_ms = gres->avg_gpu_ms;
        budget_sample.p50_gpu_ms = gres->p50_gpu_ms;
        budget_sample.p95_gpu_ms = gres->p95_gpu_ms;
        budget_sample.p99_gpu_ms = gres->p99_gpu_ms;
        budget_sample.draw_calls = gres->main_draws + gres->shadow_draws;
        const uint64_t peak_vram_b = std::max(gres->vram_used_bytes, gres->peak_vram_bytes);
        budget_sample.peak_vram_mib = static_cast<double>(peak_vram_b) / (1024.0 * 1024.0);

        JsonValue gj = JsonValue::make_object();
        gj.set("gpu_active", gres->gpu_active);
        gj.set("avg_frame_ms", gres->avg_frame_ms);
        gj.set("avg_gpu_ms", gres->avg_gpu_ms);
        gj.set("main_draw_calls", gres->main_draws);
        gj.set("shadow_draw_calls", gres->shadow_draws);
        gj.set("vram_used_bytes", gres->vram_used_bytes);
        gj.set("vram_budget_bytes", gres->vram_budget_bytes);
        gj.set("pipeline_cache_warm", gres->pipeline_cache_warm);
        gj.set("pipeline_cache_bytes", gres->pipeline_cache_bytes);
        out.set("gpu", std::move(gj));
    } else {
        // Pure-CPU profile over N UI/transform ticks without mutating play simulation state
        std::vector<double> cpu_frame_ms;
        cpu_frame_ms.reserve(frames);
        const auto t0 = std::chrono::steady_clock::now();
        ecs::World& w = play_.active ? play_.session.world() : edit_world_;
        ui::UiContext& uictx = (play_.active && play_.session.ui_context() != nullptr)
            ? *play_.session.ui_context() : edit_ui_;
        for (uint32_t i = 0; i < frames; ++i) {
            const auto f0 = std::chrono::steady_clock::now();
            core::Profiler::begin_frame();
            {
                STRATUM_PROFILE_CAT("McpProfileFrame", "mcp");
                {
                    STRATUM_PROFILE_CAT("ECS::propagate_transforms", "ecs");
                    ecs::propagate_transforms(w);
                }
                if (uictx.is_initialized()) {
                    STRATUM_PROFILE_CAT("UI::layout_and_build", "ui");
                    uictx.layout_and_build(width, height);
                }
            }
            core::Profiler::record_counter("entity_count", static_cast<double>(w.alive_count()));
            core::Profiler::end_frame();
            const auto f1 = std::chrono::steady_clock::now();
            cpu_frame_ms.push_back(std::chrono::duration<double, std::milli>(f1 - f0).count());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::sort(cpu_frame_ms.begin(), cpu_frame_ms.end());
        auto pct_cpu = [&](double p) noexcept -> double {
            if (cpu_frame_ms.empty()) return 0.0;
            if (cpu_frame_ms.size() == 1u) return cpu_frame_ms[0];
            const double idx = p * static_cast<double>(cpu_frame_ms.size() - 1u);
            const size_t lo = static_cast<size_t>(std::floor(idx));
            const size_t hi = std::min(lo + 1u, cpu_frame_ms.size() - 1u);
            const double frac = idx - static_cast<double>(lo);
            return cpu_frame_ms[lo] * (1.0 - frac) + cpu_frame_ms[hi] * frac;
        };

        // budget_sample keeps zero measured frames: this path updates transforms and UI but draws
        // nothing, so its timings say nothing about frame cost.

        pipeline_hitch.p99_frame_ms = pct_cpu(0.99);
        pipeline_hitch.p999_frame_ms = pct_cpu(0.999);
        pipeline_hitch.total_frames_recorded = frames;
        for (double fms : cpu_frame_ms) {
            if (fms > pipeline_hitch.hitch_threshold_ms) {
                ++pipeline_hitch.hitch_count;
            }
        }

        const rhi::CacheDirectorySummary disk_cache = rhi::inspect_cache_directory();
        pipeline_cache_warm = disk_cache.pipeline_cache_warm;
        pipeline_cache_bytes = disk_cache.pipeline_cache_bytes;

        JsonValue gj = JsonValue::make_object();
        gj.set("gpu_active", false);
        gj.set("avg_frame_ms", total_ms / static_cast<double>(frames));
        gj.set("avg_gpu_ms", 0.0);
        gj.set("main_draw_calls", 0u);
        gj.set("shadow_draw_calls", 0u);
        gj.set("vram_used_bytes", uint64_t{0});
        gj.set("vram_budget_bytes", uint64_t{0});
        gj.set("pipeline_cache_warm", pipeline_cache_warm);
        gj.set("pipeline_cache_bytes", pipeline_cache_bytes);
        out.set("gpu", std::move(gj));
    }

    const core::ProfilerSnapshot snap = core::Profiler::snapshot(
        std::min<uint32_t>(frames + 4u, core::Profiler::kMaxHistoryFrames));

    JsonValue timeline = JsonValue::make_object();
    timeline.set("captured_frames", snap.total_frames_recorded);
    timeline.set("total_cpu_events", snap.total_cpu_events);
    timeline.set("total_gpu_spans", snap.total_gpu_spans);
    timeline.set("avg_frame_ms", snap.avg_frame_ms);
    timeline.set("min_frame_ms", snap.min_frame_ms);
    timeline.set("max_frame_ms", snap.max_frame_ms);
    timeline.set("p95_frame_ms", snap.p95_frame_ms);
    timeline.set("dropped_events", snap.dropped_events);
    out.set("timeline", std::move(timeline));

    JsonValue cpu_zones = JsonValue::make_array();
    for (const core::ProfileZoneSummary& z : snap.cpu_zones) {
        JsonValue zj = JsonValue::make_object();
        zj.set("name", z.name);
        zj.set("category", z.category);
        zj.set("call_count", z.call_count);
        zj.set("total_inclusive_ms", z.total_inclusive_ms);
        zj.set("total_exclusive_ms", z.total_exclusive_ms);
        zj.set("avg_inclusive_ms", z.avg_inclusive_ms);
        zj.set("avg_exclusive_ms", z.avg_exclusive_ms);
        zj.set("min_ms", z.min_ms);
        zj.set("max_ms", z.max_ms);
        zj.set("p95_ms", z.p95_ms);
        cpu_zones.push_back(std::move(zj));
    }
    out.set("cpu_zones", std::move(cpu_zones));

    JsonValue gpu_passes = JsonValue::make_array();
    for (const core::ProfileGpuPassSummary& gp : snap.gpu_passes) {
        JsonValue gpj = JsonValue::make_object();
        gpj.set("name", gp.name);
        gpj.set("call_count", gp.call_count);
        gpj.set("total_ms", gp.total_ms);
        gpj.set("avg_ms", gp.avg_ms);
        gpj.set("min_ms", gp.min_ms);
        gpj.set("max_ms", gp.max_ms);
        gpu_passes.push_back(std::move(gpj));
    }
    out.set("gpu_passes", std::move(gpu_passes));

    if (!export_trace_path_str.empty()) {
        std::filesystem::path trace_path(export_trace_path_str);
        if (trace_path.is_relative() && !project_dir_.empty()) {
            trace_path = project_dir_ / trace_path;
        }
        if (auto st = core::Profiler::export_chrome_trace_json(trace_path); !st) {
            return std::unexpected(st.error());
        }
        std::error_code ec;
        const uint64_t fbytes = std::filesystem::file_size(trace_path, ec);
        out.set("chrome_trace_path", trace_path.generic_string());
        out.set("chrome_trace_bytes", ec ? uint64_t{0} : fbytes);
    }

    out.set("memory", memory_tracker_to_json());

    {
        const assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
        const assets::ResidencyStats rs = reg.residency_stats();
        const assets::ResidencyBudgetConfig rcfg = reg.residency_budget();
        const assets::AsyncLoadStats astats = reg.async_stats();
        JsonValue rj = JsonValue::make_object();
        rj.set("tracked_count", rs.tracked_count);
        rj.set("resident_count", rs.resident_count);
        rj.set("pinned_count", rs.pinned_count);
        rj.set("queued_count", rs.queued_count);
        rj.set("streaming_count", rs.streaming_count);
        rj.set("unloaded_count", rs.unloaded_count);
        rj.set("evicting_count", rs.evicting_count);
        rj.set("cpu_used_bytes", rs.cpu_used_bytes);
        rj.set("cpu_peak_bytes", rs.cpu_peak_bytes);
        rj.set("cpu_soft_budget_bytes", rs.cpu_soft_budget_bytes);
        rj.set("cpu_hard_budget_bytes", rs.cpu_hard_budget_bytes);
        rj.set("gpu_used_bytes", rs.gpu_used_bytes);
        rj.set("gpu_peak_bytes", rs.gpu_peak_bytes);
        rj.set("gpu_soft_budget_bytes", rs.gpu_soft_budget_bytes);
        rj.set("gpu_hard_budget_bytes", rs.gpu_hard_budget_bytes);
        rj.set("evictions_total", rs.evictions_total);
        rj.set("reloads_total", rs.reloads_total);
        rj.set("budget_overrun_frames", rs.budget_overrun_frames);
        rj.set("thrash_warnings", rs.thrash_warnings);
        rj.set("current_frame", rs.current_frame);
        rj.set("max_async_loads_in_flight", rcfg.max_async_loads_in_flight);
        rj.set("max_evictions_per_frame", rcfg.max_evictions_per_frame);
        rj.set("min_frames_before_evict", rcfg.min_frames_before_evict);
        rj.set("thrash_window_frames", rcfg.thrash_window_frames);
        rj.set("async_pending", static_cast<uint64_t>(reg.pending_async_count()));
        rj.set("async_cancellations", astats.total_cancelled);
        rj.set("async_dedup_hits", astats.total_dedup_hits);
        out.set("residency", std::move(rj));

        JsonValue sj = JsonValue::make_object();
        const runtime::WorldStreamer* active_streamer =
            (play_.active && play_.session.world_streamer() && play_.session.world_streamer()->is_initialized())
                ? play_.session.world_streamer()
                : world_streamer_;
        const bool sactive = (active_streamer != nullptr && active_streamer->is_initialized());
        sj.set("active", sactive);
        if (sactive) {
            const runtime::WorldStreamerStats ss = active_streamer->stats();
            sj.set("total_cells", ss.total_cells);
            sj.set("loaded_cells", ss.loaded_cells);
            sj.set("loading_cells", ss.loading_cells);
            sj.set("hlod_cells", ss.hlod_cells);
            sj.set("hlod_active_count", ss.hlod_cells);
            sj.set("unloaded_cells", ss.unloaded_cells);
            sj.set("failed_cells", ss.failed_cells);
            sj.set("in_flight_jobs", active_streamer->pending_job_count());
            sj.set("retired_jobs_in_flight", ss.retired_jobs_in_flight);
            sj.set("loads_dispatched", ss.total_loads_dispatched);
            sj.set("cells_committed", ss.total_cells_committed);
            sj.set("cells_unloaded", ss.total_cells_unloaded);
            sj.set("cancellations", ss.total_loads_cancelled);
            sj.set("failed_loads", ss.total_failed_loads);
            sj.set("corrupt_recoveries", ss.total_corrupt_recoveries);
            sj.set("asset_dedup_hits", ss.total_asset_dedup_hits);
            sj.set("migrations", ss.total_migrations);
            sj.set("hlod_swaps", ss.total_hlod_swaps);
            sj.set("evicted_meshes", ss.evicted_meshes);
            sj.set("evicted_textures", ss.evicted_textures);
            sj.set("evicted_bytes", ss.evicted_bytes);
        } else {
            sj.set("total_cells", uint32_t{0u});
            sj.set("loaded_cells", uint32_t{0u});
            sj.set("loading_cells", uint32_t{0u});
            sj.set("hlod_cells", uint32_t{0u});
            sj.set("hlod_active_count", uint32_t{0u});
            sj.set("unloaded_cells", uint32_t{0u});
            sj.set("failed_cells", uint32_t{0u});
            sj.set("in_flight_jobs", uint32_t{0u});
            sj.set("retired_jobs_in_flight", uint32_t{0u});
            sj.set("loads_dispatched", uint64_t{0u});
            sj.set("cells_committed", uint64_t{0u});
            sj.set("cells_unloaded", uint64_t{0u});
            sj.set("cancellations", uint64_t{0u});
            sj.set("failed_loads", uint64_t{0u});
            sj.set("corrupt_recoveries", uint64_t{0u});
            sj.set("asset_dedup_hits", uint64_t{0u});
            sj.set("migrations", uint64_t{0u});
            sj.set("hlod_swaps", uint64_t{0u});
            sj.set("evicted_meshes", uint64_t{0u});
            sj.set("evicted_textures", uint64_t{0u});
            sj.set("evicted_bytes", uint64_t{0u});
        }
        sj.set("async_registry_pending", static_cast<uint64_t>(reg.pending_async_count()));
        sj.set("async_registry_cancellations", astats.total_cancelled);
        sj.set("async_registry_dedup_hits", astats.total_dedup_hits);
        out.set("streaming", std::move(sj));
    }

    const platform::ProcessMemoryStats pm = platform::query_process_memory();
    JsonValue proc = JsonValue::make_object();
    proc.set("rss_bytes", pm.rss_bytes);
    proc.set("peak_rss_bytes", pm.peak_rss_bytes);
    proc.set("virtual_bytes", pm.virtual_bytes);
    out.set("process", std::move(proc));

    {
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        JsonValue cj = JsonValue::make_object();
        cj.set("pipeline_cache_warm", pipeline_cache_warm);
        cj.set("pipeline_cache_bytes", pipeline_cache_bytes);
        cj.set("pipeline_cache_warm_load_ms", pipeline_cache_warm_load_ms);
        cj.set("pipeline_cache_rebuilt", pipeline_cache_rebuilt);
        cj.set("shader_cache_hits", scs.hits);
        cj.set("shader_cache_misses", scs.misses);
        cj.set("shader_cache_disk_loads", scs.disk_loads);
        cj.set("shader_cache_disk_writes", scs.disk_writes);
        cj.set("shader_cache_corrupt_discards", scs.corrupt_discards);
        cj.set("shader_cache_cached_bytes", scs.cached_bytes);
        out.set("cache", std::move(cj));

        JsonValue phj = JsonValue::make_object();
        phj.set("cache_hits", pipeline_hitch.cache_hits);
        phj.set("cache_misses", pipeline_hitch.cache_misses);
        phj.set("cache_invalidations", pipeline_hitch.cache_invalidations);
        phj.set("cache_quarantined", pipeline_hitch.cache_quarantined);
        phj.set("cache_hit_rate", pipeline_hitch.cache_hit_rate());
        phj.set("async_jobs_submitted", pipeline_hitch.async_jobs_submitted);
        phj.set("async_jobs_completed", pipeline_hitch.async_jobs_completed);
        phj.set("async_jobs_failed", pipeline_hitch.async_jobs_failed);
        phj.set("async_jobs_deduped", pipeline_hitch.async_jobs_deduped);
        phj.set("async_jobs_cancelled", pipeline_hitch.async_jobs_cancelled);
        phj.set("async_jobs_pending", pipeline_hitch.async_jobs_pending);
        phj.set("fallback_draws_while_compiling", pipeline_hitch.fallback_draws_while_compiling);
        phj.set("sync_compile_stalls", pipeline_hitch.sync_compile_stalls);
        phj.set("promoted_pipelines", pipeline_hitch.promoted_pipelines);
        phj.set("deferred_pipelines_destroyed", pipeline_hitch.deferred_pipelines_destroyed);
        phj.set("max_main_thread_compile_ms", pipeline_hitch.max_main_thread_compile_ms);
        phj.set("total_bg_compile_ms", pipeline_hitch.total_bg_compile_ms);
        phj.set("p99_frame_ms", pipeline_hitch.p99_frame_ms);
        phj.set("p999_frame_ms", pipeline_hitch.p999_frame_ms);
        phj.set("hitch_count", pipeline_hitch.hitch_count);
        phj.set("hitch_threshold_ms", pipeline_hitch.hitch_threshold_ms);
        phj.set("total_frames_recorded", pipeline_hitch.total_frames_recorded);
        out.set("pipeline_hitch", std::move(phj));
    }

    {
        const ecs::SystemScheduleReport srep = play_.active
            ? play_.session.schedule_report()
            : runtime::SimulationSession::build_canonical_schedule_report(plugin_manager_);
        if (auto parsed_sched = scene::parse_json(srep.to_json())) {
            JsonValue sj = std::move(*parsed_sched);
            if (include_scheduler_dot) {
                sj.set("dot", srep.to_dot());
            }
            out.set("scheduler", std::move(sj));
        }
    }

    // Attach matched hardware performance regression budget pass/fail + headroom metrics
    {
        budget_sample.peak_ram_mib =
            static_cast<double>(std::max(pm.rss_bytes, pm.peak_rss_bytes)) / (1024.0 * 1024.0);
        // Active MCP session holds live scene/asset allocations mid-session; teardown leak check
        // applies only at full process/workload teardown, so record session_live_bytes separately.
        const uint64_t session_live_bytes = MemoryTracker::total_live_bytes();
        budget_sample.teardown_measured = false;

        auto resolve_opt_path = [&](const std::string& raw) -> std::filesystem::path {
            std::filesystem::path p(raw);
            if (p.is_relative() && !project_dir_.empty()) {
                std::error_code ec;
                if (std::filesystem::exists(project_dir_ / p, ec)) {
                    return project_dir_ / p;
                }
            }
            return p;
        };

        std::optional<core::PerfBudgetReport> brep;
        if (!budget_file_str.empty()) {
            const std::filesystem::path bf_path = resolve_opt_path(budget_file_str);
            auto pres = core::load_perf_budget_profile(bf_path);
            if (!pres) {
                return std::unexpected(pres.error());
            }
            const std::array<core::PerfBudgetSample, 1> samples{budget_sample};
            brep = core::evaluate_perf_budget(hw_fp, *pres, samples);
        } else {
            std::filesystem::path bdir;
            if (!budget_dir_str.empty()) {
                bdir = resolve_opt_path(budget_dir_str);
                auto dres = core::load_perf_budget_profiles_dir(bdir);
                if (!dres) {
                    return std::unexpected(dres.error());
                }
                const std::array<core::PerfBudgetSample, 1> samples{budget_sample};
                brep = core::evaluate_perf_budgets(hw_fp, *dres, samples);
            } else {
                const std::filesystem::path hint =
                    project_dir_.empty() ? std::filesystem::path{} : (project_dir_ / "benchmarks" / "budgets");
                bdir = core::resolve_default_budget_dir(hint);
                if (!bdir.empty()) {
                    if (auto dres = core::load_perf_budget_profiles_dir(bdir)) {
                        const std::array<core::PerfBudgetSample, 1> samples{budget_sample};
                        brep = core::evaluate_perf_budgets(hw_fp, *dres, samples);
                    }
                }
            }
        }

        if (brep) {
            if (auto parsed_br = scene::parse_json(core::format_perf_budget_report_json(*brep))) {
                JsonValue bj = std::move(*parsed_br);
                bj.set("available", true);
                if (budget_sample.measured_frames == 0u) {
                    bj.set("reason", "This capture rendered no frames (include_gpu=false or no GPU backend); "
                                     "a frame budget verdict needs a GPU capture");
                }
                bj.set("teardown_leak_checked", false);
                bj.set("session_live_bytes", session_live_bytes);
                out.set("hardware_budget", std::move(bj));
            }
        } else {
            JsonValue bj = JsonValue::make_object();
            bj.set("available", false);
            bj.set("passed", false);
            bj.set("teardown_leak_checked", false);
            bj.set("session_live_bytes", session_live_bytes);
            bj.set("reason", "No default benchmarks/budgets directory found; pass budget_dir or budget_file");
            out.set("hardware_budget", std::move(bj));
        }
    }

    return out;
}

// ============================================================================
// Tool 12b: profiler.frame_capture
// ============================================================================

Result<JsonValue> AuthoringSession::tool_profiler_frame_capture(const JsonValue& args) {
    uint32_t width = 640u;
    uint32_t height = 480u;
    bool nextgen = false;
    bool p3_all = false;
    bool enable_upscaling = false;
    std::string upscaler_backend;
    std::string upscaler_quality;
    uint32_t upscaler_cb_threshold = 1u;
    uint32_t warmup_frames = 1u;
    bool include_gpu = true;
    bool include_culled = true;
    bool capture_previews = false;
    std::string pass_preview_dir_str;
    std::string export_json_path_str;
    std::string export_trace_path_str;
    std::string gpu_selector_str;
    std::vector<std::string> preview_passes;

    (void)try_get_u32(args.find("width"), width);
    (void)try_get_u32(args.find("height"), height);
    (void)try_get_bool(args.find("nextgen"), nextgen);
    (void)try_get_bool(args.find("p3_all"), p3_all);
    (void)try_get_bool(args.find("enable_upscaling"), enable_upscaling);
    (void)try_get_str(args.find("upscaler_backend"), upscaler_backend);
    (void)try_get_str(args.find("upscaler_quality"), upscaler_quality);
    (void)try_get_u32(args.find("upscaler_circuit_breaker_threshold"), upscaler_cb_threshold);
    (void)try_get_u32(args.find("warmup_frames"), warmup_frames);
    (void)try_get_bool(args.find("include_gpu"), include_gpu);
    (void)try_get_bool(args.find("include_culled_passes"), include_culled);
    (void)try_get_bool(args.find("capture_pass_previews"), capture_previews);
    (void)try_get_str(args.find("pass_preview_dir"), pass_preview_dir_str);
    (void)try_get_str(args.find("export_json_path"), export_json_path_str);
    (void)try_get_str(args.find("export_chrome_trace_path"), export_trace_path_str);
    (void)try_get_str(args.find("gpu"), gpu_selector_str);

    if (const auto* pp = args.find("preview_passes")) {
        if (!pp->is_array()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "profiler.frame_capture 'preview_passes' must be an array of strings"));
        }
        for (const auto& item : pp->array_val) {
            std::string s;
            if (!try_get_str(&item, s) || s.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "profiler.frame_capture 'preview_passes' elements must be non-empty strings"));
            }
            preview_passes.push_back(std::move(s));
        }
    }

    rhi::VkDeviceSelection dev_sel{};
    if (!gpu_selector_str.empty()) {
        auto parsed = rhi::parse_vk_device_selection(gpu_selector_str);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }
        dev_sel = *parsed;
    }

    auto resolve_path = [&](const std::string& p_str) -> std::filesystem::path {
        std::filesystem::path p(p_str);
        if (p.is_relative() && !project_dir_.empty()) {
            p = project_dir_ / p;
        }
        return p;
    };

    core::FrameDebugCaptureOptions opts{};
    opts.capture_pass_previews = capture_previews;
    if (!pass_preview_dir_str.empty()) {
        opts.pass_preview_dir = resolve_path(pass_preview_dir_str);
    } else if (capture_previews) {
        opts.pass_preview_dir = !project_dir_.empty()
            ? (project_dir_ / "frame_capture_previews")
            : (core::os_temp_dir() / "stratum_frame_previews");
    }
    opts.preview_passes = std::move(preview_passes);
    opts.include_cpu_flame_graph = true;
    opts.include_memory_snapshot = true;
    opts.include_culled_passes = include_culled;

    const bool prev_prof_enabled = core::Profiler::is_enabled();
    struct ProfGuard {
        bool restore = false;
        ~ProfGuard() noexcept {
            if (!restore) {
                core::Profiler::set_enabled(false);
                core::Profiler::clear();
            }
        }
    } prof_guard{prev_prof_enabled};

    core::Profiler::clear();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("McpSession");

    core::FrameDebugCapture cap{};
    ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
    ui::UiContext* uictx = (play_.active && play_.session.ui_context() != nullptr)
        ? play_.session.ui_context() : &edit_ui_;

    if (gpu_backend_ && include_gpu) {
        FrameDebugMcpRequest req{};
        req.width = std::clamp(width, 16u, 4096u);
        req.height = std::clamp(height, 16u, 4096u);
        req.nextgen = nextgen || p3_all || enable_upscaling || !upscaler_backend.empty();
        req.p3_all = p3_all;
        req.enable_upscaling = enable_upscaling || p3_all || !upscaler_backend.empty();
        req.upscaler_backend = upscaler_backend;
        req.upscaler_quality = upscaler_quality;
        req.upscaler_circuit_breaker_threshold = std::max(upscaler_cb_threshold, 1u);
        req.warmup_frames = std::min(warmup_frames, 16u);
        req.device_selection = dev_sel;
        req.capture_opts = opts;
        req.plugin_manager = plugin_manager_;
        auto gres = gpu_backend_->capture_frame_debug(doc_, w, reg, uictx, req);
        if (!gres) {
            return std::unexpected(gres.error());
        }
        cap = std::move(*gres);
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        core::Profiler::begin_frame();
        {
            STRATUM_PROFILE_CAT("McpFrameDebugCapture", "mcp");
            {
                STRATUM_PROFILE_CAT("ECS::propagate_transforms", "ecs");
                ecs::propagate_transforms(w);
            }
            if (uictx && uictx->is_initialized()) {
                STRATUM_PROFILE_CAT("UI::layout_and_build", "ui");
                uictx->layout_and_build(width, height);
            }
        }
        core::Profiler::end_frame();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        cap.frame_index = play_.active ? play_.session.clock().render_frame() : 1ULL;
        cap.fixed_tick = play_.active ? play_.session.clock().fixed_tick() : 0ULL;
        cap.cpu_frame_ms = ms;
        cap.gpu_frame_ms = 0.0;
        cap.backend = "cpu";
        cap.gpu_name = "None";
        cap.width = width;
        cap.height = height;
        cap.render_width = width;
        cap.render_height = height;

        core::FrameDebugPass p{};
        p.pass_index = 0u;
        p.declaration_index = 0u;
        p.name = "CpuSceneEvaluate";
        p.stage = "Compute";
        p.reads = {"SceneTransforms"};
        p.writes = {"WorldMatrices"};
        p.compute_dispatches = 1u;
        p.instances = static_cast<uint32_t>(w.alive_count());
        p.cpu_submit_ms = ms;
        cap.passes.push_back(std::move(p));
        cap.memory = core::capture_cpu_memory_snapshot("frame_capture", cap.frame_index);
        cap.memory.residency = reg.residency_manager().debug_memory_info(32u);
        cap.recompute_totals();
    }

    cap.fixed_tick = play_.active ? play_.session.clock().fixed_tick() : cap.fixed_tick;
    const core::ProfilerRawFrame raw = core::Profiler::snapshot_raw_frame(0u);
    cap.cpu_flame_roots = core::build_cpu_flame_graph(raw.cpu_events, raw.thread_names, raw.start_ns);

    if (!export_json_path_str.empty()) {
        const std::filesystem::path jp = resolve_path(export_json_path_str);
        if (auto st = core::export_frame_debug_capture_json(jp, cap); !st) {
            return std::unexpected(st.error());
        }
    }
    if (!export_trace_path_str.empty()) {
        const std::filesystem::path tp = resolve_path(export_trace_path_str);
        if (auto st = core::export_frame_debug_chrome_trace(tp, cap); !st) {
            return std::unexpected(st.error());
        }
    }

    const std::string cap_json_str = core::frame_debug_capture_to_json(cap);
    auto parsed = scene::parse_json(cap_json_str);
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    JsonValue out = std::move(*parsed);
    if (!export_json_path_str.empty()) {
        out.set("export_json_path", resolve_path(export_json_path_str).generic_string());
    }
    if (!export_trace_path_str.empty()) {
        out.set("export_chrome_trace_path", resolve_path(export_trace_path_str).generic_string());
    }
    return out;
}

// ============================================================================
// Tool 12c: memory.snapshot
// ============================================================================

Result<JsonValue> AuthoringSession::tool_memory_snapshot(const JsonValue& args) {
    std::string label = "snapshot";
    std::string save_as;
    std::string diff_against;
    std::string gpu_selector_str;
    bool include_gpu = false;
    bool clear_baselines = false;
    bool nextgen = false;
    uint32_t width = 320u;
    uint32_t height = 240u;

    (void)try_get_str(args.find("label"), label);
    (void)try_get_str(args.find("save_as"), save_as);
    (void)try_get_str(args.find("diff_against"), diff_against);
    (void)try_get_str(args.find("gpu"), gpu_selector_str);
    (void)try_get_bool(args.find("include_gpu"), include_gpu);
    (void)try_get_bool(args.find("clear_baselines"), clear_baselines);
    (void)try_get_bool(args.find("nextgen"), nextgen);
    (void)try_get_u32(args.find("width"), width);
    (void)try_get_u32(args.find("height"), height);

    if (clear_baselines) {
        memory_snapshots_.clear();
    }

    rhi::VkDeviceSelection dev_sel{};
    if (!gpu_selector_str.empty()) {
        auto parsed = rhi::parse_vk_device_selection(gpu_selector_str);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }
        dev_sel = *parsed;
    }

    ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
    ui::UiContext* uictx = (play_.active && play_.session.ui_context() != nullptr)
        ? play_.session.ui_context() : &edit_ui_;

    core::MemoryDebugSnapshot snap{};
    if (gpu_backend_ && include_gpu) {
        auto gres = gpu_backend_->capture_gpu_memory_snapshot(
            doc_, w, reg, uictx, std::clamp(width, 16u, 4096u), std::clamp(height, 16u, 4096u),
            nextgen, dev_sel, label);
        if (!gres) {
            return std::unexpected(gres.error());
        }
        snap = std::move(*gres);
    } else {
        const uint64_t fidx = play_.active ? play_.session.clock().render_frame() : 0ULL;
        snap = core::capture_cpu_memory_snapshot(label, fidx);
        snap.residency = reg.residency_manager().debug_memory_info(32u);
    }

    JsonValue out = JsonValue::make_object();
    auto snap_parsed = scene::parse_json(core::memory_snapshot_to_json(snap));
    if (!snap_parsed) {
        return std::unexpected(snap_parsed.error());
    }
    out.set("snapshot", std::move(*snap_parsed));

    if (!diff_against.empty()) {
        auto it = memory_snapshots_.find(diff_against);
        if (it == memory_snapshots_.end()) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Unknown memory.snapshot baseline: " + diff_against));
        }
        const core::MemoryDiffReport diff = core::diff_memory_snapshots(it->second, snap);
        auto diff_parsed = scene::parse_json(core::memory_diff_to_json(diff));
        if (!diff_parsed) {
            return std::unexpected(diff_parsed.error());
        }
        out.set("diff", std::move(*diff_parsed));
        out.set("diff_against", diff_against);
    }

    if (!save_as.empty()) {
        memory_snapshots_[save_as] = snap;
        out.set("saved_as", save_as);
    }
    out.set("baseline_count", static_cast<uint64_t>(memory_snapshots_.size()));
    return out;
}

// ============================================================================
// Tool 13: editor.undo
// ============================================================================

Result<JsonValue> AuthoringSession::tool_editor_undo(const JsonValue& args) {
    if (play_.active) {
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot undo/redo while in Play mode; stop Play mode first"));
    }

    std::string dir = "undo";
    uint32_t steps = 1u;
    bool save = auto_save_;
    bool save_explicit = false;
    (void)try_get_str(args.find("direction"), dir);
    if (const auto* sv = args.find("steps")) {
        if (!try_get_u32(sv, steps) || steps == 0u || steps > 256u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'steps' (must be in [1, 256])"));
        }
    }
    if (const auto* sv_arg = args.find("save")) {
        if (!try_get_bool(sv_arg, save)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'save' (expected boolean)"));
        }
        save_explicit = true;
    }
    if (dir != "undo" && dir != "redo") {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "direction must be 'undo' or 'redo'"));
    }
    if (save && save_explicit && scene_path_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot save editor.undo: no scene_path configured"));
    }

    const bool has_steps = (dir == "undo") ? undo_stack_.can_undo() : undo_stack_.can_redo();
    std::optional<scene::SceneFileLock> held_lock;
    if (has_steps && save && !scene_path_.empty()) {
        if (auto pst = verify_scene_target_parent_exists(scene_path_); !pst) {
            return std::unexpected(pst.error());
        }
        auto lock_res = scene::SceneFileLock::acquire(scene_path_, lock_options_);
        if (!lock_res) {
            return std::unexpected(lock_res.error());
        }
        held_lock.emplace(std::move(*lock_res));
    }

    editor::EditorCommandContext ctx = make_command_context();
    auto undo_tx = undo_stack_.begin_transaction(&ctx);
    uint32_t executed = 0u;
    for (uint32_t i = 0; i < steps; ++i) {
        if (dir == "undo") {
            if (!undo_stack_.can_undo()) break;
            if (auto st = undo_tx.undo(ctx); !st) {
                undo_tx.rollback();
                return std::unexpected(st.error());
            }
        } else {
            if (!undo_stack_.can_redo()) break;
            if (auto st = undo_tx.redo(ctx); !st) {
                undo_tx.rollback();
                return std::unexpected(st.error());
            }
        }
        ++executed;
    }

    bool did_save = false;
    if (executed > 0u && save && !scene_path_.empty()) {
        const scene::SceneWriteCondition write_cond =
            default_write_condition_for_path(scene_path_);
        scene::SceneRevision saved_rev{};
        if (auto st = scene::save_stscene_atomic_locked(*held_lock, scene_path_, doc_, write_cond, &saved_rev); !st) {
            undo_tx.rollback();
            return std::unexpected(st.error());
        }
        base_doc_ = doc_;
        base_revision_ = saved_rev;
        has_base_doc_ = true;
        disk_base_state_ = SessionDiskBaseState::KnownRevision;
        did_save = true;
    }
    undo_tx.commit();
    held_lock.reset();
    if (recovery_journal_.is_open()) {
        if (did_save) {
            (void)recovery_journal_.record_save_checkpoint(doc_, base_revision_);
            pending_recovery_plan_.reset();
        } else if (executed > 0u) {
            if (dir == "undo") {
                (void)recovery_journal_.record_undo(
                    executed, doc_, undo_stack_.undo_count(), undo_stack_.redo_count());
            } else {
                (void)recovery_journal_.record_redo(
                    executed, doc_, undo_stack_.undo_count(), undo_stack_.redo_count());
            }
        }
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("direction", dir);
    out.set("executed_steps", executed);
    out.set("saved", did_save);
    out.set("revision", scene::compute_scene_revision(doc_).token);
    out.set("can_undo", undo_stack_.can_undo());
    out.set("can_redo", undo_stack_.can_redo());
    out.set("undo_count", static_cast<uint64_t>(undo_stack_.undo_count()));
    out.set("redo_count", static_cast<uint64_t>(undo_stack_.redo_count()));
    out.set("undo_label", undo_stack_.undo_label());
    out.set("redo_label", undo_stack_.redo_label());
    return out;
}

// ============================================================================
// Tool 14: project.package
// ============================================================================

Result<JsonValue> AuthoringSession::tool_project_package(const JsonValue& args) {
    std::string out_dir_str;
    if (!try_get_str(args.find("out_dir"), out_dir_str) || out_dir_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "project.package requires 'out_dir'"));
    }

    std::string scene_str;
    (void)try_get_str(args.find("scene_path"), scene_str);
    std::filesystem::path target_scene = scene_str.empty() ? scene_path_ : std::filesystem::path(scene_str);
    if (target_scene.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "project.package requires 'scene_path' or an active loaded scene"));
    }

    bool save_before = scene_str.empty();
    (void)try_get_bool(args.find("save_before_package"), save_before);
    if (save_before && !scene_path_.empty()) {
        if (auto st = save_scene(scene_path_); !st) return std::unexpected(st.error());
    }

    cli::BuildOptions bopts{};
    bopts.out_dir = out_dir_str;
    bopts.deploy = true;
    bopts.target_platform = "auto";
    std::string comp_str, cache_str, target_str;
    if (try_get_str(args.find("compression"), comp_str) && !comp_str.empty()) {
        assets::TextureCompression c = assets::TextureCompression::None;
        if (!parse_compression(comp_str, c)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid compression: " + comp_str));
        }
        bopts.compression_override = c;
    }
    if (try_get_str(args.find("cache_dir"), cache_str) && !cache_str.empty()) {
        bopts.cache_dir = cache_str;
    }
    (void)try_get_bool(args.find("incremental"), bopts.incremental);
    (void)try_get_bool(args.find("check_deps"), bopts.check_deps);
    (void)try_get_bool(args.find("strict_deps"), bopts.strict_deps);
    bool find_orphans = false;
    (void)try_get_bool(args.find("find_orphans"), find_orphans);
    (void)try_get_bool(args.find("force_recook"), bopts.force_recook);
    if (!bopts.incremental) {
        bopts.force_recook = true;
    }
    (void)try_get_bool(args.find("deploy"), bopts.deploy);
    if (try_get_str(args.find("target"), target_str) && !target_str.empty()) {
        bopts.target_platform = target_str;
    }

    if (auto st = cli::cmd_build(target_scene, bopts); !st) {
        return std::unexpected(st.error());
    }

    const std::filesystem::path out_dir(out_dir_str);
    const std::filesystem::path manifest_path = out_dir / "manifest.json";
    const std::filesystem::path main_scene = out_dir / "main.stscene";
    if (!std::filesystem::exists(main_scene) || !std::filesystem::exists(manifest_path)) {
        return std::unexpected(make_error(ErrorCode::IoError, "Packaged bundle missing main.stscene or manifest.json"));
    }

    std::ifstream ifs(manifest_path, std::ios::binary);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    auto manifest_json = scene::parse_json(ss.str());
    if (!manifest_json) return std::unexpected(manifest_json.error());

    // Run full deployment verification checklist (manifest, checksums, relative paths, launchers, dynamic deps, plugin ABI, optional smoke launch)
    scene::DeployVerifyOptions vopts{};
    vopts.bundle_dir = out_dir;
    vopts.target_platform = bopts.target_platform;
    vopts.check_checksums = true;
    vopts.check_launchers = bopts.deploy;
    vopts.check_dynamic_deps = true;
    (void)try_get_bool(args.find("smoke_launch"), vopts.smoke_launch);
    (void)try_get_bool(args.find("relocate_before_smoke"), vopts.relocate_before_smoke);
    if (vopts.relocate_before_smoke) {
        vopts.smoke_launch = true;
    }
    uint32_t smoke_frames_u = vopts.smoke_frames;
    if (try_get_u32(args.find("smoke_frames"), smoke_frames_u) && smoke_frames_u >= 1u) {
        vopts.smoke_frames = smoke_frames_u;
    }
    std::string smoke_backend_str;
    if (try_get_str(args.find("smoke_backend"), smoke_backend_str) && !smoke_backend_str.empty()) {
        vopts.smoke_backend = smoke_backend_str;
    }

    const scene::DeployVerifyReport verify_report = scene::verify_deployment_bundle(vopts);

    JsonValue out = JsonValue::make_object();
    out.set("out_dir", out_dir.string());
    out.set("scene_output", main_scene.string());
    out.set("manifest_path", manifest_path.string());
    out.set("relocatable", verify_report.passed);
    out.set("verification", scene::deploy_verify_report_to_json(verify_report));
    if (const JsonValue* cs = manifest_json->find("cook_stats")) {
        out.set("incremental_cook", *cs);
    }
    if (bopts.check_deps || find_orphans) {
        assets::DependencyGraphBuildOptions gopts{};
        gopts.root_assets = {target_scene};
        gopts.exclude_dirs = {out_dir};
        if (!bopts.cache_dir.empty()) {
            gopts.exclude_dirs.push_back(bopts.cache_dir);
        }
        gopts.scan_project_for_orphans = true;
        gopts.compression_override = bopts.compression_override;
        if (auto gres = assets::AssetDependencyGraph::build(gopts)) {
            JsonValue dg = JsonValue::make_object();
            dg.set("node_count", static_cast<uint64_t>(gres->node_count()));
            dg.set("reachable_node_count", static_cast<uint64_t>(gres->reachable_topological_order().size()));
            dg.set("edge_count", static_cast<uint64_t>(gres->edge_count()));
            dg.set("cycle_count", static_cast<uint64_t>(gres->diagnostics().cycles.size()));
            dg.set("missing_dependency_count", static_cast<uint64_t>(gres->diagnostics().missing_dependencies.size()));
            dg.set("orphan_count", static_cast<uint64_t>(gres->diagnostics().orphan_assets.size()));
            if (!gres->root_uris().empty()) {
                if (const auto* rnode = gres->find_node(gres->root_uris().front())) {
                    dg.set("root_uri", rnode->uri);
                    dg.set("root_content_sha256", rnode->content_sha256);
                    dg.set("root_transitive_sha256", rnode->transitive_sha256);
                }
            }
            if (find_orphans) {
                JsonValue orph_arr = JsonValue::make_array();
                for (const std::string& o : gres->diagnostics().orphan_assets) {
                    orph_arr.push_back(o);
                }
                dg.set("orphans", std::move(orph_arr));
            }
            out.set("dependency_graph", std::move(dg));
        }
    }
    out.set("manifest", std::move(*manifest_json));
    return out;
}

// ============================================================================
// Tools 15-17: blueprint.inspect, blueprint.edit, blueprint.compile (Rank 34)
// ============================================================================

namespace {

Result<std::filesystem::path> resolve_blueprint_path_arg(const JsonValue& args,
                                                         const scene::SceneDocument& doc,
                                                         const std::filesystem::path& base_dir) {
    std::string path_str;
    if (const auto* pj = args.find("path"); pj && pj->is_string() && !pj->string_val.empty()) {
        path_str = pj->string_val;
    } else if (const auto* ej = args.find("entity"); ej && ej->is_string() && !ej->string_val.empty()) {
        for (const auto& ent : doc.entities) {
            if (ent.name == ej->string_val && ent.script && !ent.script->uri.empty()) {
                path_str = ent.script->uri;
                break;
            }
        }
        if (path_str.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                "Entity has no script attached: " + ej->string_val));
        }
    } else {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Expected 'path' or 'entity' argument"));
    }

    std::filesystem::path p(path_str);
    if (!p.is_absolute() && !base_dir.empty()) {
        const std::filesystem::path rel = base_dir / p;
        if (std::filesystem::exists(rel) || !std::filesystem::exists(p)) {
            p = rel;
        }
    }
    return p;
}

} // namespace

Result<JsonValue> AuthoringSession::tool_blueprint_inspect(const JsonValue& args) {
    auto pres = resolve_blueprint_path_arg(args, doc_, resolve_base_dir());
    if (!pres) return std::unexpected(pres.error());

    auto gres = scripting::load_stbp(*pres);
    if (!gres) return std::unexpected(gres.error());

    const Status vst = scripting::validate_blueprint_graph(*gres);
    JsonValue out = JsonValue::make_object();
    out.set("path", pres->string());
    out.set("name", gres->name);
    out.set("version", gres->version);
    out.set("valid", vst.has_value());
    out.set("validation_error", vst.has_value() ? std::string{} : vst.error().message);
    out.set("node_count", static_cast<uint64_t>(gres->nodes.size()));
    out.set("link_count", static_cast<uint64_t>(gres->links.size()));
    out.set("var_count", static_cast<uint64_t>(gres->variables.size()));
    out.set("graph", scripting::blueprint_to_json(*gres));
    out.set("source_stbp", scripting::format_stbp(*gres));
    return out;
}

Result<JsonValue> AuthoringSession::tool_blueprint_edit(const JsonValue& args) {
    auto pres = resolve_blueprint_path_arg(args, doc_, resolve_base_dir());
    if (!pres) return std::unexpected(pres.error());

    const auto* ops_j = args.find("ops");
    if (!ops_j || !ops_j->is_array()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "blueprint.edit requires 'ops' array"));
    }

    bool do_save = true;
    if (const auto* sj = args.find("save"); sj && sj->is_bool()) do_save = sj->bool_val;
    bool allow_create = false;
    if (const auto* cj = args.find("create"); cj && cj->is_bool()) allow_create = cj->bool_val;

    scripting::BlueprintGraph graph{};
    {
        std::error_code bp_ec;
        if (std::filesystem::exists(*pres, bp_ec) && !bp_ec &&
            std::filesystem::is_directory(*pres, bp_ec) && !bp_ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Target Blueprint path is a directory: " + pres->string()));
        }
    }
    if (std::filesystem::exists(*pres)) {
        auto gres = scripting::load_stbp(*pres);
        if (!gres) return std::unexpected(gres.error());
        graph = std::move(*gres);
    } else if (allow_create) {
        std::string bp_name = pres->stem().string();
        if (const auto* nj = args.find("name"); nj && nj->is_string() && !nj->string_val.empty()) {
            bp_name = nj->string_val;
        }
        if (ops_j->array_val.empty()) {
            graph = scripting::make_default_blueprint_graph(bp_name);
        } else {
            graph.name = std::move(bp_name);
            graph.version = 1u;
        }
    } else {
        return std::unexpected(make_error(ErrorCode::NotFound, "Blueprint file not found: " + pres->string()));
    }

    uint32_t ops_applied = 0;
    for (const JsonValue& opj : ops_j->array_val) {
        if (!opj.is_object()) continue;
        const auto* op_name = opj.find("op");
        if (!op_name || !op_name->is_string()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Each blueprint.edit op requires 'op' string"));
        }
        const std::string_view kind = op_name->string_val;

        if (kind == "add_var") {
            const auto* nj = opj.find("name");
            const auto* tj = opj.find("type");
            if (!nj || !nj->is_string() || !tj || !tj->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "add_var requires name and type"));
            }
            scripting::BlueprintVariable v{};
            v.name = nj->string_val;
            if (!scripting::parse_blueprint_pin_type(tj->string_val, v.type)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown BlueprintPinType: " + tj->string_val));
            }
            v.default_value.type = v.type;
            if (const auto* dj = opj.find("default")) {
                if (v.type == scripting::BlueprintPinType::Bool && dj->is_bool()) v.default_value.bool_val = dj->bool_val;
                else if (v.type == scripting::BlueprintPinType::Int && dj->is_number()) v.default_value.int_val = static_cast<int32_t>(std::llround(dj->number_val));
                else if (v.type == scripting::BlueprintPinType::Float && dj->is_number()) v.default_value.float_val = static_cast<float>(dj->number_val);
                else if (v.type == scripting::BlueprintPinType::String && dj->is_string()) v.default_value.string_val = dj->string_val;
                else if (v.type == scripting::BlueprintPinType::Vec3 && dj->is_array() && dj->array_val.size() == 3u) {
                    v.default_value.vec3_val = Float3{
                        static_cast<float>(dj->array_val[0].number_val),
                        static_cast<float>(dj->array_val[1].number_val),
                        static_cast<float>(dj->array_val[2].number_val)
                    };
                }
            }
            std::erase_if(graph.variables, [&](const scripting::BlueprintVariable& x) { return x.name == v.name; });
            graph.variables.push_back(std::move(v));
            ++ops_applied;
        } else if (kind == "remove_var") {
            const auto* nj = opj.find("name");
            if (!nj || !nj->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "remove_var requires name"));
            }
            std::erase_if(graph.variables, [&](const scripting::BlueprintVariable& x) { return x.name == nj->string_val; });
            ++ops_applied;
        } else if (kind == "add_node") {
            const auto* kj = opj.find("kind");
            if (!kj || !kj->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "add_node requires kind"));
            }
            scripting::BlueprintNode n{};
            if (!scripting::parse_blueprint_node_kind(kj->string_val, n.kind)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown BlueprintNodeKind: " + kj->string_val));
            }
            uint32_t next_id = 1u;
            for (const auto& existing : graph.nodes) next_id = std::max(next_id, existing.id + 1u);
            if (const auto* idj = opj.find("id"); idj && idj->is_number() && idj->number_val > 0.0) {
                n.id = static_cast<uint32_t>(idj->number_val);
            } else {
                n.id = next_id;
            }
            if (const auto* tj = opj.find("title"); tj && tj->is_string()) n.title = tj->string_val;
            if (const auto* pj = opj.find("pos"); pj && pj->is_array() && pj->array_val.size() >= 2u) {
                n.pos = Float2{static_cast<float>(pj->array_val[0].number_val), static_cast<float>(pj->array_val[1].number_val)};
            }
            if (const auto* oj = opj.find("math_op"); oj && oj->is_string()) n.op = oj->string_val;
            else if (const auto* onj = opj.find("op_name"); onj && onj->is_string()) n.op = onj->string_val;
            if (const auto* sj = opj.find("str"); sj && sj->is_string()) n.str_param = sj->string_val;
            if (const auto* s2j = opj.find("str2"); s2j && s2j->is_string()) n.str_param2 = s2j->string_val;
            if (const auto* bj = opj.find("bool"); bj && bj->is_bool()) n.bool_param = bj->bool_val;
            if (const auto* ij = opj.find("int"); ij && ij->is_number()) n.int_param = static_cast<int32_t>(std::llround(ij->number_val));
            if (const auto* fj = opj.find("float"); fj && fj->is_number()) n.float_param = static_cast<float>(fj->number_val);
            graph.nodes.push_back(std::move(n));
            ++ops_applied;
        } else if (kind == "remove_node") {
            const auto* idj = opj.find("id");
            if (!idj || !idj->is_number()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "remove_node requires id"));
            }
            const uint32_t nid = static_cast<uint32_t>(idj->number_val);
            std::erase_if(graph.nodes, [&](const scripting::BlueprintNode& n) { return n.id == nid; });
            std::erase_if(graph.links, [&](const scripting::BlueprintLink& l) { return l.from_node == nid || l.to_node == nid; });
            ++ops_applied;
        } else if (kind == "move_node") {
            const auto* idj = opj.find("id");
            const auto* pj = opj.find("pos");
            if (!idj || !idj->is_number() || !pj || !pj->is_array() || pj->array_val.size() < 2u) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "move_node requires id and pos [x,y]"));
            }
            scripting::BlueprintNode* n = graph.find_node(static_cast<uint32_t>(idj->number_val));
            if (!n) return std::unexpected(make_error(ErrorCode::NotFound, "Blueprint node not found"));
            n->pos = Float2{static_cast<float>(pj->array_val[0].number_val), static_cast<float>(pj->array_val[1].number_val)};
            ++ops_applied;
        } else if (kind == "set_node_prop") {
            const auto* idj = opj.find("id");
            if (!idj || !idj->is_number()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "set_node_prop requires id"));
            }
            scripting::BlueprintNode* n = graph.find_node(static_cast<uint32_t>(idj->number_val));
            if (!n) return std::unexpected(make_error(ErrorCode::NotFound, "Blueprint node not found"));
            if (const auto* tj = opj.find("title"); tj && tj->is_string()) n->title = tj->string_val;
            if (const auto* oj = opj.find("math_op"); oj && oj->is_string()) n->op = oj->string_val;
            else if (const auto* onj = opj.find("op_name"); onj && onj->is_string()) n->op = onj->string_val;
            if (const auto* sj = opj.find("str"); sj && sj->is_string()) n->str_param = sj->string_val;
            if (const auto* s2j = opj.find("str2"); s2j && s2j->is_string()) n->str_param2 = s2j->string_val;
            if (const auto* bj = opj.find("bool"); bj && bj->is_bool()) n->bool_param = bj->bool_val;
            if (const auto* ij = opj.find("int"); ij && ij->is_number()) n->int_param = static_cast<int32_t>(std::llround(ij->number_val));
            if (const auto* fj = opj.find("float"); fj && fj->is_number()) n->float_param = static_cast<float>(fj->number_val);
            ++ops_applied;
        } else if (kind == "add_link") {
            const auto* fn = opj.find("from_node");
            const auto* fp = opj.find("from_pin");
            const auto* tn = opj.find("to_node");
            const auto* tp = opj.find("to_pin");
            if (!fn || !fn->is_number() || !fp || !fp->is_string() ||
                !tn || !tn->is_number() || !tp || !tp->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "add_link requires from_node, from_pin, to_node, to_pin"));
            }
            const uint32_t from_id = static_cast<uint32_t>(fn->number_val);
            const uint32_t to_id = static_cast<uint32_t>(tn->number_val);
            scripting::BlueprintPinDesc fpin{};
            const bool found_f = scripting::find_blueprint_pin(graph, from_id, fp->string_val, true, fpin);
            const bool is_exec = opj.find("is_exec") && opj.find("is_exec")->is_bool()
                                     ? opj.find("is_exec")->bool_val
                                     : (found_f && fpin.type == scripting::BlueprintPinType::Exec);
            if (!is_exec) {
                std::erase_if(graph.links, [&](const scripting::BlueprintLink& l) {
                    return !l.is_exec && l.to_node == to_id && l.to_pin == tp->string_val;
                });
            }
            graph.links.push_back(scripting::BlueprintLink{from_id, fp->string_val, to_id, tp->string_val, is_exec});
            ++ops_applied;
        } else if (kind == "remove_link") {
            const auto* fn = opj.find("from_node");
            const auto* fp = opj.find("from_pin");
            const auto* tn = opj.find("to_node");
            const auto* tp = opj.find("to_pin");
            if (!fn || !fn->is_number() || !fp || !fp->is_string() ||
                !tn || !tn->is_number() || !tp || !tp->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "remove_link requires from_node, from_pin, to_node, to_pin"));
            }
            const uint32_t from_id = static_cast<uint32_t>(fn->number_val);
            const uint32_t to_id = static_cast<uint32_t>(tn->number_val);
            std::erase_if(graph.links, [&](const scripting::BlueprintLink& l) {
                return l.from_node == from_id && l.from_pin == fp->string_val &&
                       l.to_node == to_id && l.to_pin == tp->string_val;
            });
            ++ops_applied;
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown blueprint.edit op: " + std::string(kind)));
        }
    }

    if (auto vst = scripting::validate_blueprint_graph(graph); !vst) {
        return std::unexpected(vst.error());
    }
    if (do_save) {
        if (auto sst = scripting::save_stbp(*pres, graph); !sst) {
            return std::unexpected(sst.error());
        }
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("applied", true);
    out.set("path", pres->string());
    out.set("saved", do_save);
    out.set("ops_applied", ops_applied);
    out.set("node_count", static_cast<uint64_t>(graph.nodes.size()));
    out.set("link_count", static_cast<uint64_t>(graph.links.size()));
    out.set("var_count", static_cast<uint64_t>(graph.variables.size()));
    out.set("graph", scripting::blueprint_to_json(graph));
    return out;
}

Result<JsonValue> AuthoringSession::tool_blueprint_compile(const JsonValue& args) {
    Result<scripting::ScriptProgram> cres = std::unexpected(make_error(ErrorCode::InvalidArgument,
        "blueprint.compile requires 'source', 'path', or 'entity'"));
    std::string origin_label;

    if (const auto* sj = args.find("source"); sj && sj->is_string() && !sj->string_val.empty()) {
        origin_label = "<inline>";
        cres = scripting::compile_blueprint_source(sj->string_val);
    } else {
        auto pres = resolve_blueprint_path_arg(args, doc_, resolve_base_dir());
        if (!pres) return std::unexpected(pres.error());
        origin_label = pres->string();
        cres = scripting::compile_blueprint_file(*pres);
    }

    if (!cres) {
        return std::unexpected(cres.error());
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("compiled", true);
    out.set("source", origin_label);
    out.set("is_blueprint", cres->is_blueprint);
    out.set("instruction_count", static_cast<uint64_t>(cres->code.size()));
    out.set("register_count", cres->register_count);
    out.set("string_count", static_cast<uint64_t>(cres->string_offsets.size()));
    out.set("var_count", static_cast<uint64_t>(cres->var_meta.size()));
    out.set("source_map_entries", static_cast<uint64_t>(cres->source_map.size()));
    out.set("has_on_init", cres->on_init_pc != UINT32_MAX);
    out.set("has_on_update", cres->on_update_pc != UINT32_MAX);
    out.set("has_on_trigger_enter", cres->on_trigger_enter_pc != UINT32_MAX);
    out.set("has_on_collision", cres->on_collision_pc != UINT32_MAX);
    out.set("action_hook_count", static_cast<uint64_t>(cres->action_hooks.size()));
    out.set("custom_event_count", static_cast<uint64_t>(cres->custom_event_hooks.size()));
    out.set("source_hash", cres->source_hash);
    return out;
}

Result<JsonValue> AuthoringSession::tool_schema_components(const JsonValue& args) {
    std::string filter_component;
    std::string filter_category;
    bool plugin_only = false;
    bool builtin_only = false;

    if (const auto* v = args.find("component")) {
        if (!try_get_str(v, filter_component)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'component' (expected string)"));
        }
    }
    if (const auto* v = args.find("category")) {
        if (!try_get_str(v, filter_category)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'category' (expected string)"));
        }
    }
    if (const auto* v = args.find("plugin_only")) {
        if (!try_get_bool(v, plugin_only)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'plugin_only' (expected boolean)"));
        }
    }
    if (const auto* v = args.find("builtin_only")) {
        if (!try_get_bool(v, builtin_only)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'builtin_only' (expected boolean)"));
        }
    }
    if (plugin_only && builtin_only) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot set both 'plugin_only' and 'builtin_only' to true"));
    }

    const auto& registry = ecs::TypeRegistry::instance();
    std::vector<std::shared_ptr<const ecs::ComponentTypeDesc>> matched;
    if (!filter_component.empty()) {
        auto desc = registry.find_by_name(filter_component);
        if (!desc) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Reflected component not found: " + filter_component));
        }
        if ((!plugin_only || desc->is_plugin_component) &&
            (!builtin_only || !desc->is_plugin_component) &&
            (filter_category.empty() || desc->category == filter_category)) {
            matched.push_back(std::move(desc));
        }
    } else {
        for (const auto& desc : registry.all_types()) {
            if (!desc) continue;
            if (plugin_only && !desc->is_plugin_component) continue;
            if (builtin_only && desc->is_plugin_component) continue;
            if (!filter_category.empty() && desc->category != filter_category) continue;
            matched.push_back(desc);
        }
    }

    JsonValue arr = JsonValue::make_array();
    uint64_t builtin_count = 0u;
    uint64_t plugin_count = 0u;
    for (const auto& desc : matched) {
        if (desc->is_plugin_component) ++plugin_count;
        else ++builtin_count;
        arr.push_back(scene::component_desc_to_schema_json(*desc));
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("component_count", static_cast<uint64_t>(arr.array_val.size()));
    out.set("builtin_count", builtin_count);
    out.set("plugin_count", plugin_count);
    out.set("components", std::move(arr));
    return out;
}

Result<JsonValue> AuthoringSession::tool_asset_query(const JsonValue& args) {
    std::string kind_filter = "all";
    std::string state_filter = "all";
    bool include_assets = true;

    if (const auto* kv = args.find("kind")) {
        if (!try_get_str(kv, kind_filter) ||
            (kind_filter != "all" && kind_filter != "mesh" && kind_filter != "texture")) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'kind' (expected all|mesh|texture)"));
        }
    }
    if (const auto* sv = args.find("state")) {
        if (!try_get_str(sv, state_filter) ||
            (state_filter != "all" && state_filter != "Unloaded" && state_filter != "Queued" &&
             state_filter != "Streaming" && state_filter != "Resident" &&
             state_filter != "Pinned" && state_filter != "Evicting")) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid 'state' (expected all|Unloaded|Queued|Streaming|Resident|Pinned|Evicting)"));
        }
    }
    if (const auto* iv = args.find("include_assets")) {
        if (!try_get_bool(iv, include_assets)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'include_assets' (expected boolean)"));
        }
    }

    const assets::AssetRegistry& reg = play_.active ? play_.session.assets() : edit_assets_;
    const assets::ResidencyStats rs = reg.residency_stats();
    const assets::ResidencyBudgetConfig rcfg = reg.residency_budget();
    const assets::AsyncLoadStats astats = reg.async_stats();

    JsonValue out = JsonValue::make_object();
    out.set("mode", play_.active ? "play" : "edit");
    out.set("mesh_count", static_cast<uint64_t>(reg.mesh_count()));
    out.set("texture_count", static_cast<uint64_t>(reg.texture_count()));
    out.set("tracked_bytes", reg.tracked_bytes());

    JsonValue rj = JsonValue::make_object();
    rj.set("tracked_count", rs.tracked_count);
    rj.set("resident_count", rs.resident_count);
    rj.set("pinned_count", rs.pinned_count);
    rj.set("queued_count", rs.queued_count);
    rj.set("streaming_count", rs.streaming_count);
    rj.set("unloaded_count", rs.unloaded_count);
    rj.set("evicting_count", rs.evicting_count);
    rj.set("cpu_used_bytes", rs.cpu_used_bytes);
    rj.set("cpu_peak_bytes", rs.cpu_peak_bytes);
    rj.set("cpu_soft_budget_bytes", rs.cpu_soft_budget_bytes);
    rj.set("cpu_hard_budget_bytes", rs.cpu_hard_budget_bytes);
    rj.set("gpu_used_bytes", rs.gpu_used_bytes);
    rj.set("gpu_peak_bytes", rs.gpu_peak_bytes);
    rj.set("gpu_soft_budget_bytes", rs.gpu_soft_budget_bytes);
    rj.set("gpu_hard_budget_bytes", rs.gpu_hard_budget_bytes);
    rj.set("evictions_total", rs.evictions_total);
    rj.set("reloads_total", rs.reloads_total);
    rj.set("budget_overrun_frames", rs.budget_overrun_frames);
    rj.set("thrash_warnings", rs.thrash_warnings);
    rj.set("current_frame", rs.current_frame);
    rj.set("max_async_loads_in_flight", rcfg.max_async_loads_in_flight);
    rj.set("max_evictions_per_frame", rcfg.max_evictions_per_frame);
    rj.set("min_frames_before_evict", rcfg.min_frames_before_evict);
    rj.set("thrash_window_frames", rcfg.thrash_window_frames);
    rj.set("async_pending", static_cast<uint64_t>(reg.pending_async_count()));
    rj.set("async_cancellations", astats.total_cancelled);
    rj.set("async_dedup_hits", astats.total_dedup_hits);
    out.set("residency", std::move(rj));

    if (include_assets) {
        JsonValue arr = JsonValue::make_array();
        const auto recs = reg.residency_manager().all_records();
        for (const assets::ResidencyRecord& rec : recs) {
            const std::string_view kstr = assets::to_string(rec.kind);
            const std::string_view sstr = assets::to_string(rec.state);
            if (kind_filter != "all" && kstr != kind_filter) continue;
            if (state_filter != "all" && sstr != state_filter) continue;

            JsonValue aj = JsonValue::make_object();
            aj.set("id", hex_u64(rec.asset_id));
            aj.set("kind", std::string(kstr));
            aj.set("state", std::string(sstr));
            aj.set("uri", rec.source.uri);
            aj.set("cpu_bytes", rec.cpu_bytes);
            aj.set("gpu_bytes", rec.gpu_bytes);
            aj.set("last_used_frame", rec.last_used_frame);
            aj.set("priority", static_cast<double>(rec.priority));
            aj.set("distance", static_cast<double>(rec.distance));
            aj.set("visible", rec.visible);
            aj.set("pin_count", rec.pin_count);
            aj.set("evict_count", rec.evict_count);
            aj.set("reload_count", rec.reload_count);
            aj.set("restreamable", rec.source.restreamable);
            arr.push_back(std::move(aj));
        }
        out.set("assets", std::move(arr));
    }

    return out;
}

Result<JsonValue> AuthoringSession::tool_diagnostic_snapshot(const JsonValue& args) {
    std::string out_path_str;
    std::string reason = "mcp.diagnostic.snapshot";
    bool include_report = false;

    if (const auto* ov = args.find("out_path")) {
        if (!try_get_str(ov, out_path_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'out_path' (expected string)"));
        }
    }
    if (const auto* rv = args.find("reason")) {
        if (!try_get_str(rv, reason) || reason.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'reason' (expected non-empty string)"));
        }
    }
    if (const auto* iv = args.find("include_report")) {
        if (!try_get_bool(iv, include_report)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'include_report' (expected boolean)"));
        }
    }

    std::filesystem::path out_path;
    if (!out_path_str.empty()) {
        out_path = std::filesystem::path(out_path_str);
        if (out_path.is_relative()) {
            out_path = resolve_base_dir() / out_path;
        }
    } else {
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::filesystem::path base = !project_dir_.empty()
            ? project_dir_
            : core::crash_reporter_dir();
        out_path = base / ("snapshot_" + std::to_string(static_cast<uint64_t>(now_ms)) +
                           "_" + std::to_string(core::os_pid()) + ".stcrash.json");
    }

    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::Backend,
        gpu_backend_ ? std::string_view("vulkan") : std::string_view("cpu"));

    auto snap_res = core::capture_diagnostic_snapshot(out_path, reason);
    if (!snap_res) {
        return std::unexpected(snap_res.error());
    }

    const core::CrashContext bc = core::get_crash_breadcrumbs();
    JsonValue bc_json = JsonValue::make_object();
    bc_json.set("scene_path", bc.scene_path);
    bc_json.set("fixed_tick", bc.fixed_tick);
    bc_json.set("frame_index", bc.frame_index);
    bc_json.set("backend", bc.backend);
    bc_json.set("last_mcp_tool", bc.last_mcp_tool);
    bc_json.set("last_action", bc.last_action);
    bc_json.set("build_config", bc.build_config);
    bc_json.set("engine_version", bc.engine_version);

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("output_path", snap_res->output_path.string());
    out.set("reason", reason);
    out.set("fatal", false);
    out.set("pid", snap_res->pid);
    out.set("timestamp_unix_ms", snap_res->timestamp_unix_ms);
    out.set("stack_frame_count", static_cast<uint64_t>(snap_res->stack_frame_count));
    out.set("log_entry_count", static_cast<uint64_t>(snap_res->log_entry_count));
    out.set("total_live_bytes", snap_res->total_live_bytes);
    out.set("process_rss_bytes", snap_res->process_rss_bytes);
    out.set("profiler_included", snap_res->profiler_included);
    out.set("breadcrumbs", std::move(bc_json));

    if (include_report) {
        std::ifstream ifs(snap_res->output_path, std::ios::binary);
        if (ifs.is_open()) {
            std::ostringstream ss;
            ss << ifs.rdbuf();
            if (auto parsed = scene::parse_json(ss.str())) {
                out.set("snapshot", std::move(*parsed));
            }
        }
    }

    return out;
}

// ============================================================================
// Tool 22: asset.export_gltf
// ============================================================================

Result<JsonValue> AuthoringSession::tool_asset_export_gltf(const JsonValue& args) {
    std::string out_path_str;
    if (!try_get_str(args.find("out_path"), out_path_str) || out_path_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "asset.export_gltf requires non-empty 'out_path'"));
    }
    std::filesystem::path out_path(out_path_str);
    if (out_path.is_relative()) {
        out_path = resolve_base_dir() / out_path;
    }

    assets::GltfExportOptions opts{};
    opts.base_dir = resolve_base_dir();
    if (const auto* v = args.find("include_colliders")) (void)try_get_bool(v, opts.include_colliders);
    if (const auto* v = args.find("embed_textures")) (void)try_get_bool(v, opts.embed_textures);
    if (const auto* v = args.find("include_cameras")) (void)try_get_bool(v, opts.include_cameras);
    if (const auto* v = args.find("include_lights")) (void)try_get_bool(v, opts.include_lights);
    if (const auto* v = args.find("include_stratum_extras")) (void)try_get_bool(v, opts.include_stratum_extras);

    if (const auto* ents = args.find("entities")) {
        if (!ents->is_array()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "asset.export_gltf 'entities' must be an array of strings"));
        }
        for (const JsonValue& item : ents->array_val) {
            if (!item.is_string() || item.string_val.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "asset.export_gltf 'entities' entries must be non-empty strings"));
            }
            opts.entity_filter.push_back(item.string_val);
        }
    }

    std::string scene_path_str;
    Result<assets::GltfExportResult> res = std::unexpected(make_error(ErrorCode::Internal, "Unreachable"));
    if (try_get_str(args.find("scene_path"), scene_path_str) && !scene_path_str.empty()) {
        std::filesystem::path sp(scene_path_str);
        if (sp.is_relative()) sp = resolve_base_dir() / sp;
        opts.base_dir = sp.has_parent_path() ? sp.parent_path() : resolve_base_dir();
        res = assets::export_scene_to_glb(sp, out_path, opts);
    } else {
        res = assets::export_scene_to_glb(doc_, out_path, opts);
    }
    if (!res) {
        return std::unexpected(res.error());
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("output_path", res->output_path.generic_string());
    out.set("bytes_written", res->bytes_written);
    out.set("glb_hash", std::format("{:016x}", res->glb_hash));
    out.set("node_count", static_cast<uint64_t>(res->node_count));
    out.set("mesh_count", static_cast<uint64_t>(res->mesh_count));
    out.set("material_count", static_cast<uint64_t>(res->material_count));
    out.set("texture_count", static_cast<uint64_t>(res->texture_count));
    out.set("collider_count", static_cast<uint64_t>(res->collider_count));
    out.set("camera_count", static_cast<uint64_t>(res->camera_count));
    out.set("light_count", static_cast<uint64_t>(res->light_count));
    out.set("scene_revision", res->scene_revision);
    out.set("is_selection_export", res->is_selection_export);
    return out;
}

// ============================================================================
// Tool 23: asset.reimport_diff
// ============================================================================

Result<JsonValue> AuthoringSession::tool_asset_reimport_diff(const JsonValue& args) {
    std::string path_str;
    if (!try_get_str(args.find("path"), path_str) || path_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "asset.reimport_diff requires non-empty 'path'"));
    }
    std::filesystem::path input_path(path_str);
    if (input_path.is_relative()) {
        input_path = resolve_base_dir() / input_path;
    }

    scene::GltfImportOptions opts{};
    opts.target = scene::GltfImportTarget::Scene;
    opts.preserve_authored_overrides = true;
    opts.extract_colliders = true;

    std::string out_dir_str;
    if (try_get_str(args.find("out_dir"), out_dir_str) && !out_dir_str.empty()) {
        std::filesystem::path od(out_dir_str);
        opts.out_dir = od.is_relative() ? (resolve_base_dir() / od) : od;
    } else {
        opts.out_dir = resolve_base_dir();
    }

    std::string target_str;
    bool use_active_scene = true;
    if (try_get_str(args.find("target"), target_str) && !target_str.empty()) {
        if (target_str == "prefab") {
            opts.target = scene::GltfImportTarget::Prefab;
            use_active_scene = false;
        } else if (target_str == "scene") {
            opts.target = scene::GltfImportTarget::Scene;
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid target (expected scene|prefab): " + target_str));
        }
    }

    std::string name_str;
    if (try_get_str(args.find("name"), name_str) && !name_str.empty()) {
        opts.asset_name = name_str;
    }
    if (const auto* v = args.find("preserve_overrides")) (void)try_get_bool(v, opts.preserve_authored_overrides);
    if (const auto* v = args.find("extract_colliders")) (void)try_get_bool(v, opts.extract_colliders);

    bool apply = false;
    if (const auto* v = args.find("apply")) (void)try_get_bool(v, apply);

    if (use_active_scene && !scene_path_.empty() && opts.asset_name.empty()) {
        opts.target_document_path = scene_path_;
    }

    if (!apply) {
        Result<scene::GltfReimportDiff> dres = use_active_scene
            ? scene::preview_gltf_reimport_diff(input_path, doc_, opts)
            : scene::preview_gltf_reimport_diff(input_path, opts);
        if (!dres) {
            return std::unexpected(dres.error());
        }
        JsonValue out = JsonValue::make_object();
        out.set("ok", true);
        out.set("applied", false);
        out.set("dry_run", true);
        out.set("diff", scene::gltf_reimport_diff_to_json(*dres));
        return out;
    }

    if (play_.active || undo_stack_.is_locked()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot apply asset.reimport_diff during active Play mode"));
    }

    if (use_active_scene) {
        bool save = auto_save_;
        bool save_explicit = false;
        if (const auto* sv = args.find("save")) {
            if (!try_get_bool(sv, save)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid boolean 'save'"));
            }
            save_explicit = true;
        }
        std::string expected_rev;
        (void)try_get_str(args.find("expected_revision"), expected_rev);
        std::string conflict_policy = "fail";
        (void)try_get_str(args.find("conflict_policy"), conflict_policy);
        if (conflict_policy != "fail" && conflict_policy != "force") {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid conflict_policy (expected fail|force): " + conflict_policy));
        }

        const bool will_save = (save && !scene_path_.empty());
        if (save && save_explicit && scene_path_.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Cannot save asset.reimport_diff: no scene_path configured"));
        }
        if (will_save) {
            if (auto pst = verify_scene_target_parent_exists(scene_path_); !pst) {
                return std::unexpected(pst.error());
            }
        }

        // Acquire SceneFileLock across disk-CAS -> cook -> stage -> atomic-write -> UndoStack commit
        std::optional<scene::SceneFileLock> held_lock;
        if (will_save) {
            auto lock_res = scene::SceneFileLock::acquire(scene_path_, lock_options_);
            if (!lock_res) {
                return std::unexpected(lock_res.error());
            }
            held_lock.emplace(std::move(*lock_res));
        }

        const std::string mem_rev = scene::compute_scene_revision(doc_).token;
        std::string expected_norm = expected_rev;
        if (!expected_norm.empty() && !expected_norm.starts_with("rev:")) {
            expected_norm = "rev:" + expected_norm;
        }

        std::string disk_rev;
        DiskFileSnapshot prev_disk{};
        bool disk_unparseable = false;
        bool disk_exists = false;
        if (!scene_path_.empty()) {
            std::error_code sym_ec;
            const auto sym_st = std::filesystem::symlink_status(scene_path_, sym_ec);
            const bool sym_not_found = (sym_st.type() == std::filesystem::file_type::not_found);
            if (sym_ec && !sym_not_found) {
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Failed inspecting scene path '" + scene_path_.string() + "': " + sym_ec.message()));
            }
            if (!sym_not_found) {
                disk_exists = true;
                std::error_code dir_ec;
                if (std::filesystem::is_directory(scene_path_, dir_ec) && !dir_ec) {
                    if (will_save) {
                        return std::unexpected(make_error(
                            ErrorCode::IoError,
                            "Target scene path is a directory: " + scene_path_.string()));
                    }
                } else {
                    if (will_save) {
                        prev_disk = capture_disk_file_snapshot(scene_path_);
                    }
                    if (auto ddoc = scene::load_stscene(scene_path_)) {
                        disk_rev = scene::compute_scene_revision(*ddoc).token;
                    } else {
                        disk_rev = "<unparseable>";
                        disk_unparseable = true;
                    }
                }
            }
        }

        if (conflict_policy != "force") {
            if (!expected_norm.empty() && expected_norm != mem_rev) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    "Scene revision conflict: expected " + expected_norm + ", current " + mem_rev));
            }
            const bool target_created_externally =
                (disk_base_state_ == SessionDiskBaseState::Absent) && disk_exists;
            const bool disk_missing_externally =
                (disk_base_state_ == SessionDiskBaseState::KnownRevision) && base_revision_.valid() && !disk_exists;
            const bool external_disk_changed =
                target_created_externally ||
                disk_missing_externally ||
                (disk_exists &&
                 (disk_unparseable ||
                  (base_revision_.valid()
                       ? (disk_rev != base_revision_.token)
                       : (!expected_norm.empty() && disk_rev != expected_norm))));
            if (external_disk_changed && (will_save || !expected_norm.empty())) {
                if (target_created_externally) {
                    return std::unexpected(make_error(
                        ErrorCode::Conflict,
                        "Scene creation conflict: target file already exists on disk (expected <absent>, current " + disk_rev + ")"));
                }
                if (disk_missing_externally) {
                    return std::unexpected(make_error(
                        ErrorCode::Conflict,
                        "Scene disk revision conflict: expected " + base_revision_.token + ", actual <missing>"));
                }
                const std::string exp_tok = base_revision_.valid() ? base_revision_.token : expected_norm;
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    "Scene disk revision conflict: expected " + exp_tok + ", current " + disk_rev));
            }
        }

        auto merged = scene::import_gltf_into_scene_document(input_path, doc_, opts);
        if (!merged) {
            return std::unexpected(merged.error());
        }

        const std::filesystem::path base_dir = resolve_base_dir();
        auto reload_doc_assets = [this, base_dir](const scene::SceneDocument& target_doc) {
            std::unordered_set<std::string> mesh_uris;
            std::unordered_set<std::string> srgb_tex_uris;
            std::unordered_set<std::string> lin_tex_uris;
            for (const auto& e : target_doc.entities) {
                if (!e.mesh.empty() && !e.mesh.starts_with("proc://")) {
                    mesh_uris.insert(e.mesh);
                }
                if (e.material) {
                    if (!e.material->albedo_tex.empty() && !e.material->albedo_tex.starts_with("tex://")) {
                        srgb_tex_uris.insert(e.material->albedo_tex);
                    }
                    if (!e.material->emissive_tex.empty() && !e.material->emissive_tex.starts_with("tex://")) {
                        srgb_tex_uris.insert(e.material->emissive_tex);
                    }
                    if (!e.material->normal_tex.empty() && !e.material->normal_tex.starts_with("tex://")) {
                        lin_tex_uris.insert(e.material->normal_tex);
                    }
                    if (!e.material->orm_tex.empty() && !e.material->orm_tex.starts_with("tex://")) {
                        lin_tex_uris.insert(e.material->orm_tex);
                    }
                }
            }
            for (const std::string& uri : mesh_uris) {
                if (edit_assets_.find_id(uri, base_dir)) {
                    (void)edit_assets_.reload_mesh(uri, base_dir);
                }
            }
            for (const std::string& uri : srgb_tex_uris) {
                if (edit_assets_.find_texture_id(uri, base_dir, true)) {
                    (void)edit_assets_.reload_texture(uri, base_dir, true);
                }
            }
            for (const std::string& uri : lin_tex_uris) {
                if (edit_assets_.find_texture_id(uri, base_dir, false)) {
                    (void)edit_assets_.reload_texture(uri, base_dir, false);
                }
            }
        };

        // Pre-stage merged document BEFORE touching disk or live session/UndoStack
        reload_doc_assets(merged->merged_doc);
        {
            ensure_asset_database();
            auto staged = scene::StagedScene::stage_document(
                merged->merged_doc, edit_assets_, base_dir, edit_verify_external_deps_);
            if (!staged) {
                return std::unexpected(staged.error());
            }
            staged->rollback();
        }

        // Atomic locked precondition-checked disk write BEFORE mutating live doc_/ECS/UndoStack
        scene::SceneRevision saved_rev{};
        bool did_save = false;
        if (will_save) {
            scene::SceneWriteCondition write_cond = scene::SceneWriteCondition::force_replace();
            if (conflict_policy != "force") {
                if (disk_base_state_ == SessionDiskBaseState::KnownRevision && base_revision_.valid()) {
                    write_cond = scene::SceneWriteCondition::expected(base_revision_.token);
                } else if (disk_base_state_ == SessionDiskBaseState::Absent) {
                    write_cond = scene::SceneWriteCondition::must_be_absent();
                } else if (!expected_norm.empty()) {
                    write_cond = scene::SceneWriteCondition::expected(expected_norm);
                } else {
                    write_cond = scene::SceneWriteCondition::must_be_absent();
                }
            }
            scene::SaveConflictInfo cinfo{};
            if (auto sst = scene::save_stscene_atomic_locked(
                    *held_lock, scene_path_, merged->merged_doc, write_cond, &saved_rev, &cinfo); !sst) {
                return std::unexpected(sst.error());
            }
            did_save = true;
        }

        const std::vector<UiWidgetSpec> cur_ui = ui_specs_;
        const bool cur_verify = edit_verify_external_deps_;
        auto commit_doc_cb = [this, reload_doc_assets](const scene::SceneDocument& next_doc, bool verify_deps) -> Status {
            reload_doc_assets(next_doc);
            return rebuild_edit_world_from_doc(next_doc, verify_deps);
        };
        auto apply_ui_cb = [this](const std::vector<UiWidgetSpec>& specs) {
            ui_specs_ = specs;
            rebuild_ui_context(edit_ui_, edit_assets_, ui_specs_);
        };

        auto cmd = std::make_unique<SessionPatchCommand>(
            doc_,
            merged->merged_doc,
            cur_ui,
            cur_ui,
            cur_verify,
            cur_verify,
            std::move(commit_doc_cb),
            std::move(apply_ui_cb),
            "Reimport " + input_path.filename().string());

        editor::EditorCommandContext ctx = make_command_context();
        auto undo_tx = undo_stack_.begin_transaction(&ctx);
        if (auto st = undo_tx.execute_and_push(std::move(cmd), ctx); !st) {
            undo_tx.rollback();
            if (did_save && held_lock) {
                restore_disk_file_snapshot_locked(*held_lock, scene_path_, prev_disk);
            }
            return std::unexpected(st.error());
        }
        undo_tx.commit();
        held_lock.reset();

        const scene::SceneRevision final_rev = did_save ? saved_rev : scene::compute_scene_revision(doc_);
        if (did_save) {
            base_doc_ = doc_;
            base_revision_ = saved_rev;
            has_base_doc_ = true;
            disk_base_state_ = SessionDiskBaseState::KnownRevision;
            // Persist source GLB path & hash in .stmeta when saved
            const std::filesystem::path mp = assets::meta_path_for(scene_path_);
            assets::AssetMeta meta{};
            if (auto loaded_m = assets::load_asset_meta(mp)) {
                meta = *loaded_m;
            } else {
                meta.uuid = assets::AssetUuid::generate_v4();
                meta.asset_type = assets::AssetType::Scene;
                meta.source_path = scene_path_.filename().generic_string();
            }
            meta.import_source_path = input_path.generic_string();
            meta.import_source_hash = merged->import_result.source_hash;
            (void)assets::save_asset_meta(mp, meta);
        }

        JsonValue out = JsonValue::make_object();
        out.set("ok", true);
        out.set("applied", true);
        out.set("dry_run", false);
        out.set("saved", did_save);
        out.set("output_path", scene_path_.generic_string());
        out.set("entity_count", static_cast<uint64_t>(merged->import_result.entity_count));
        out.set("mesh_count", static_cast<uint64_t>(merged->import_result.mesh_count));
        out.set("texture_count", static_cast<uint64_t>(merged->import_result.texture_count));
        out.set("collider_count", static_cast<uint64_t>(merged->import_result.collider_count));
        out.set("revision", final_rev.token);
        out.set("undo_depth", static_cast<uint64_t>(undo_stack_.undo_count()));
        out.set("diff", scene::gltf_reimport_diff_to_json(merged->import_result.diff));
        return out;
    }

    auto imp = scene::import_gltf_asset(input_path, opts);
    if (!imp) {
        return std::unexpected(imp.error());
    }
    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("applied", true);
    out.set("dry_run", false);
    out.set("output_path", imp->output_path.generic_string());
    out.set("entity_count", static_cast<uint64_t>(imp->entity_count));
    out.set("mesh_count", static_cast<uint64_t>(imp->mesh_count));
    out.set("texture_count", static_cast<uint64_t>(imp->texture_count));
    out.set("collider_count", static_cast<uint64_t>(imp->collider_count));
    out.set("diff", scene::gltf_reimport_diff_to_json(imp->diff));
    return out;
}

// ============================================================================
// Tool 26 & 27: material.inspect & material.debug (Rank 11 P2)
// ============================================================================

namespace {

Result<scene::MaterialGraph> load_material_graph_from_args(
    const JsonValue& args,
    const scene::SceneDocument& doc,
    const std::filesystem::path& base_dir,
    assets::AssetDatabase* asset_db,
    std::filesystem::path& out_resolved_path) {
    out_resolved_path.clear();

    if (const auto* src_j = args.find("source"); src_j && src_j->is_string() && !src_j->string_val.empty()) {
        std::string_view sv = src_j->string_val;
        size_t i = 0u;
        while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
        if (i < sv.size() && sv[i] == '{') {
            auto jv = scene::parse_json(sv);
            if (!jv) return std::unexpected(jv.error());
            return scene::material_graph_from_json(*jv);
        }
        return scene::parse_stmat(sv);
    }

    std::string raw_uri;
    if (const auto* path_j = args.find("path"); path_j && path_j->is_string() && !path_j->string_val.empty()) {
        raw_uri = path_j->string_val;
    } else if (const auto* ent_j = args.find("entity"); ent_j && ent_j->is_string() && !ent_j->string_val.empty()) {
        for (const scene::SceneEntity& se : doc.entities) {
            if (se.name == ent_j->string_val) {
                raw_uri = se.material_graph_uri;
                break;
            }
        }
        if (raw_uri.empty()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Entity '" + ent_j->string_val + "' has no material_graph_uri"));
        }
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Requires 'path', 'entity', or inline 'source'"));
    }

    if (raw_uri.starts_with("asset://") && asset_db) {
        auto r = asset_db->resolve_uri(raw_uri, base_dir);
        if (!r) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Unable to resolve material URI: " + raw_uri));
        }
        out_resolved_path = *r;
    } else {
        std::string_view sv = raw_uri;
        if (sv.starts_with("file://")) sv.remove_prefix(7u);
        std::filesystem::path p(sv);
        if (p.is_relative() && !base_dir.empty()) {
            p = base_dir / p;
        }
        out_resolved_path = p;
    }

    return scene::load_stmat(out_resolved_path);
}

JsonValue param_slots_to_json(const std::vector<scene::MaterialParameterSlot>& slots) {
    JsonValue arr = JsonValue::make_array();
    for (const scene::MaterialParameterSlot& s : slots) {
        JsonValue pj = JsonValue::make_object();
        pj.set("name", s.name);
        pj.set("node_id", static_cast<uint64_t>(s.node_id));
        pj.set("slot_index", static_cast<uint64_t>(s.slot_index));
        pj.set("type", std::string(scene::material_pin_type_name(s.type)));
        JsonValue dv = JsonValue::make_array();
        dv.push_back(s.default_value.x);
        dv.push_back(s.default_value.y);
        dv.push_back(s.default_value.z);
        dv.push_back(s.default_value.w);
        pj.set("default_value", std::move(dv));
        arr.push_back(std::move(pj));
    }
    return arr;
}

} // namespace

Result<JsonValue> AuthoringSession::tool_material_inspect(const JsonValue& args) {
    ensure_asset_database();
    std::filesystem::path resolved_path;
    auto graph_res = load_material_graph_from_args(args, doc_, resolve_base_dir(), &asset_db_, resolved_path);
    if (!graph_res) {
        return std::unexpected(graph_res.error());
    }

    const scene::MaterialGraph& g = *graph_res;
    const bool include_dsl = args.find("include_dsl") && args.find("include_dsl")->is_bool() &&
                             args.find("include_dsl")->bool_val;
    const bool include_nodes = !(args.find("include_nodes") && args.find("include_nodes")->is_bool() &&
                                 !args.find("include_nodes")->bool_val);
    const bool include_links = !(args.find("include_links") && args.find("include_links")->is_bool() &&
                                 !args.find("include_links")->bool_val);

    auto comp = scene::compile_material_graph(g);
    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("valid", static_cast<bool>(comp));
    if (!resolved_path.empty()) {
        out.set("path", resolved_path.generic_string());
    }
    out.set("name", g.name);
    out.set("version", static_cast<uint64_t>(g.version));
    out.set("alpha_mode", g.alpha_mode == 1u ? "mask" : (g.alpha_mode == 2u ? "blend" : "opaque"));
    out.set("alpha_cutoff", static_cast<double>(g.alpha_cutoff));
    out.set("graph_hash", std::format("{:016x}", scene::compute_material_graph_hash(g)));
    out.set("node_count", static_cast<uint64_t>(g.nodes.size()));
    out.set("link_count", static_cast<uint64_t>(g.links.size()));

    JsonValue deps = JsonValue::make_array();
    for (const std::string& uri : scene::extract_material_dependencies(g)) {
        deps.push_back(uri);
    }
    out.set("referenced_textures", std::move(deps));

    if (comp) {
        out.set("parameter_slots", param_slots_to_json(comp->parameter_slots));
        out.set("uses_time", comp->uses_time);
        out.set("uses_fresnel", comp->uses_fresnel);
        out.set("uses_uv_pan", comp->uses_uv_pan);
        out.set("uses_parameters", comp->uses_parameters);
        out.set("uses_triplanar", comp->uses_triplanar);
        out.set("uses_parallax", comp->uses_parallax);
        out.set("uses_procedural_noise", comp->uses_procedural_noise);
        out.set("uses_anisotropy", comp->uses_anisotropy);

        JsonValue bm = JsonValue::make_object();
        JsonValue alb = JsonValue::make_array();
        alb.push_back(comp->baked_material.albedo.x);
        alb.push_back(comp->baked_material.albedo.y);
        alb.push_back(comp->baked_material.albedo.z);
        alb.push_back(comp->baked_material.albedo.w);
        bm.set("albedo", std::move(alb));
        bm.set("metallic", static_cast<double>(comp->baked_material.metallic));
        bm.set("roughness", static_cast<double>(comp->baked_material.roughness));
        bm.set("emissive", static_cast<double>(comp->baked_material.emissive));
        bm.set("clearcoat", static_cast<double>(comp->baked_material.clearcoat));
        bm.set("clearcoat_roughness", static_cast<double>(comp->baked_material.clearcoat_roughness));
        bm.set("sheen", static_cast<double>(comp->baked_material.sheen));
        bm.set("subsurface", static_cast<double>(comp->baked_material.subsurface));
        out.set("baked_material", std::move(bm));
    } else {
        out.set("validation_error", comp.error().message);
        out.set("parameter_slots", JsonValue::make_array());
    }

    if (include_nodes) {
        JsonValue full_j = scene::material_graph_to_json(g);
        if (const auto* nj = full_j.find("nodes")) {
            out.set("nodes", *nj);
        }
    }
    if (include_links) {
        JsonValue full_j = scene::material_graph_to_json(g);
        if (const auto* lj = full_j.find("links")) {
            out.set("links", *lj);
        }
    }
    if (include_dsl) {
        out.set("dsl", scene::format_stmat(g));
    }
    return out;
}

Result<JsonValue> AuthoringSession::tool_material_debug(const JsonValue& args) {
    ensure_asset_database();
    std::filesystem::path resolved_path;
    auto graph_res = load_material_graph_from_args(args, doc_, resolve_base_dir(), &asset_db_, resolved_path);
    if (!graph_res) {
        return std::unexpected(graph_res.error());
    }
    const scene::MaterialGraph& g = *graph_res;

    scene::MaterialCompileOptions opts{};
    opts.bindless_textures = !(args.find("bindless") && args.find("bindless")->is_bool() &&
                               !args.find("bindless")->bool_val);
    opts.nextgen_outputs = true;
    opts.debug_preview_false_color = args.find("false_color") && args.find("false_color")->is_bool() &&
                                     args.find("false_color")->bool_val;

    std::string solo_node_name;
    if (const auto* sn_j = args.find("solo_node")) {
        std::string spec;
        if (sn_j->is_string()) {
            spec = sn_j->string_val;
        } else if (sn_j->is_number() && sn_j->number_val > 0.0) {
            spec = std::to_string(static_cast<uint32_t>(sn_j->number_val));
        }
        if (!spec.empty()) {
            auto nid = scene::resolve_material_node_id(g, spec);
            if (!nid) {
                return std::unexpected(make_error(
                    ErrorCode::NotFound,
                    "material.debug unknown solo_node '" + spec + "'"));
            }
            opts.debug_preview_node_id = *nid;
            for (const auto& n : g.nodes) {
                if (n.id == *nid) {
                    solo_node_name = n.name;
                    break;
                }
            }
        }
    }
    if (const auto* sp_j = args.find("solo_pin"); sp_j && sp_j->is_string()) {
        opts.debug_preview_pin = sp_j->string_val;
    }

    const bool include_glsl = args.find("include_glsl") && args.find("include_glsl")->is_bool() &&
                              args.find("include_glsl")->bool_val;
    const bool include_line_map = !(args.find("include_line_map") && args.find("include_line_map")->is_bool() &&
                                    !args.find("include_line_map")->bool_val);
    const bool compile_spirv = !(args.find("compile_spirv") && args.find("compile_spirv")->is_bool() &&
                                 !args.find("compile_spirv")->bool_val);
    const bool require_spirv = args.find("require_spirv") && args.find("require_spirv")->is_bool() &&
                               args.find("require_spirv")->bool_val;
    const bool include_disasm = args.find("include_disasm") && args.find("include_disasm")->is_bool() &&
                                args.find("include_disasm")->bool_val;
    std::string cross_target;
    if (const auto* ct_j = args.find("cross_target"); ct_j && ct_j->is_string()) {
        cross_target = ct_j->string_val;
    }

    auto compiled = scene::compile_material_graph(g, opts);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }

    if (const auto* dump_j = args.find("dump_glsl_path"); dump_j && dump_j->is_string() && !dump_j->string_val.empty()) {
        std::filesystem::path dp(dump_j->string_val);
        if (dp.is_relative() && !project_dir_.empty()) {
            dp = project_dir_ / dp;
        }
        std::error_code ec;
        if (dp.has_parent_path()) {
            std::filesystem::create_directories(dp.parent_path(), ec);
        }
        std::ofstream ofs(dp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed opening dump_glsl_path: " + dp.string()));
        }
        ofs.write(compiled->glsl_fragment_source.data(),
                  static_cast<std::streamsize>(compiled->glsl_fragment_source.size()));
    }

    uint32_t glsl_line_count = 0u;
    for (char c : compiled->glsl_fragment_source) {
        if (c == '\n') ++glsl_line_count;
    }

    std::vector<scene::MaterialCompileDiagnostic> diagnostics;
    std::string raw_glslc_out;
    bool cache_hit = false;
    bool spirv_compiled = false;
    std::vector<uint32_t> spv_words;
    rhi::ShaderComplexityStats cpx{};
    std::string disasm_text;
    rhi::ShaderMultiTargetPreview multi{};

    const bool glslc_available = !scene::find_glslc_executable().empty();
    const bool has_cached_spv = scene::has_cached_material_spv(compiled->glsl_fragment_source);
    const bool attempt_spirv = compile_spirv || require_spirv;
    bool spirv_attempted = false;
    std::string spirv_skipped_reason;

    if (!attempt_spirv) {
        spirv_skipped_reason = "compile_spirv_disabled";
    } else if (has_cached_spv || glslc_available) {
        spirv_attempted = true;
        auto spv = scene::compile_material_glsl_to_spv_with_diagnostics(
            compiled->glsl_fragment_source,
            compiled->line_map,
            diagnostics,
            &raw_glslc_out,
            resolved_path.empty() ? g.name : resolved_path.filename().string(),
            nullptr,
            &cache_hit);
        if (spv) {
            spirv_compiled = true;
            spv_words = std::move(*spv);
            if (auto cr = rhi::analyze_spirv_complexity(spv_words); cr) {
                cpx = *cr;
            }
            if (include_disasm) {
                if (auto dr = rhi::disassemble_spirv(spv_words, false); dr) {
                    disasm_text = std::move(*dr);
                }
            }
            if (!cross_target.empty()) {
                if (auto mr = rhi::inspect_spirv_multi_target(spv_words, false, true, false); mr) {
                    multi = std::move(*mr);
                }
            }
        } else if (diagnostics.empty()) {
            diagnostics.push_back(scene::MaterialCompileDiagnostic{
                0u, "", 0u, scene::MaterialDiagnosticSeverity::Error, spv.error().message
            });
        }
    } else {
        spirv_skipped_reason = "glslc_unavailable";
        if (require_spirv) {
            diagnostics.push_back(scene::MaterialCompileDiagnostic{
                0u, "", 0u, scene::MaterialDiagnosticSeverity::Error,
                "SPIR-V compilation required (require_spirv=true) but glslc compiler was not found on PATH"
            });
        }
    }

    const bool has_error_diag = std::any_of(
        diagnostics.begin(), diagnostics.end(),
        [](const scene::MaterialCompileDiagnostic& d) {
            return d.severity == scene::MaterialDiagnosticSeverity::Error;
        });
    const bool valid = !has_error_diag && (!spirv_attempted || spirv_compiled) &&
                       (!require_spirv || spirv_compiled);

    JsonValue out = JsonValue::make_object();
    out.set("ok", valid);
    out.set("valid", valid);
    out.set("name", g.name);
    out.set("version", static_cast<uint64_t>(g.version));
    out.set("graph_hash", std::format("{:016x}", compiled->graph_hash));
    out.set("solo_node_id", static_cast<uint64_t>(compiled->solo_preview_node_id));
    out.set("solo_node_name", solo_node_name);
    out.set("solo_pin", compiled->solo_preview_pin);
    out.set("glsl_line_count", static_cast<uint64_t>(glsl_line_count));
    out.set("parameter_slots", param_slots_to_json(compiled->parameter_slots));
    out.set("glslc_available", glslc_available);
    out.set("spirv_compiled", spirv_compiled);
    out.set("spirv_skipped_reason", spirv_skipped_reason);
    out.set("spirv_word_count", static_cast<uint64_t>(spv_words.size()));
    out.set("cache_hit", cache_hit);

    if (include_line_map) {
        JsonValue lm_arr = JsonValue::make_array();
        for (const auto& e : compiled->line_map) {
            JsonValue ej = JsonValue::make_object();
            ej.set("glsl_line_start", static_cast<uint64_t>(e.glsl_line_start));
            ej.set("glsl_line_end", static_cast<uint64_t>(e.glsl_line_end));
            ej.set("node_id", static_cast<uint64_t>(e.node_id));
            ej.set("node_name", e.node_name);
            ej.set("section", e.section);
            lm_arr.push_back(std::move(ej));
        }
        out.set("line_map", std::move(lm_arr));
    }

    JsonValue diag_arr = JsonValue::make_array();
    for (const auto& d : diagnostics) {
        JsonValue dj = JsonValue::make_object();
        dj.set("node_id", static_cast<uint64_t>(d.node_id));
        dj.set("node_name", d.node_name);
        dj.set("glsl_line", static_cast<uint64_t>(d.glsl_line));
        dj.set("severity", std::string(scene::material_diagnostic_severity_name(d.severity)));
        dj.set("message", d.message);
        diag_arr.push_back(std::move(dj));
    }
    out.set("diagnostics", std::move(diag_arr));

    if (spirv_compiled) {
        JsonValue cj = JsonValue::make_object();
        cj.set("tier", std::string(rhi::shader_complexity_tier_name(cpx.tier)));
        cj.set("normalized_heat", static_cast<double>(cpx.normalized_heat));
        cj.set("weighted_cost", static_cast<double>(cpx.weighted_cost));
        cj.set("spirv_words", static_cast<uint64_t>(cpx.spirv_word_count));
        cj.set("ssa_id_bound", static_cast<uint64_t>(cpx.ssa_id_bound));
        cj.set("total_instructions", static_cast<uint64_t>(cpx.total_instructions));
        cj.set("alu_ops", static_cast<uint64_t>(cpx.alu_ops));
        cj.set("sfu_ops", static_cast<uint64_t>(cpx.sfu_ops));
        cj.set("texture_fetches", static_cast<uint64_t>(cpx.texture_fetches));
        cj.set("memory_ops", static_cast<uint64_t>(cpx.memory_ops));
        cj.set("branch_ops", static_cast<uint64_t>(cpx.branch_ops));
        cj.set("estimated_vgprs", static_cast<uint64_t>(cpx.estimated_vgprs));
        out.set("complexity", std::move(cj));
    }
    if (include_glsl) {
        out.set("glsl_source", compiled->glsl_fragment_source);
    }
    if (include_disasm && !disasm_text.empty()) {
        out.set("disassembly", disasm_text);
    }
    if (!cross_target.empty() && spirv_compiled) {
        JsonValue ctj = JsonValue::make_object();
        if (cross_target == "glsl" || cross_target == "all") ctj.set("glsl460", multi.glsl_preview);
        if (cross_target == "hlsl" || cross_target == "all") ctj.set("hlsl_sm6", multi.hlsl_preview);
        if (cross_target == "msl"  || cross_target == "all") ctj.set("msl23", multi.msl_preview);
        if (cross_target == "wgsl" || cross_target == "all") ctj.set("wgsl", multi.wgsl_preview);
        out.set("cross_compiled", std::move(ctj));
    }

    return out;
}

// ============================================================================
// Tool 28 & 29: sequence.inspect & sequence.edit (Rank 12 P2)
// ============================================================================

namespace {

std::string format_mcp_timecode(float time_sec, uint32_t fps) {
    const uint32_t safe_fps = std::clamp(fps, 1u, 240u);
    const double t = (std::isfinite(time_sec) && time_sec > 0.0f) ? static_cast<double>(time_sec) : 0.0;
    const uint64_t total_frames = static_cast<uint64_t>(std::llround(t * static_cast<double>(safe_fps)));
    const uint64_t ff = total_frames % static_cast<uint64_t>(safe_fps);
    const uint64_t total_secs = total_frames / static_cast<uint64_t>(safe_fps);
    const uint64_t ss = total_secs % 60ULL;
    const uint64_t mm = total_secs / 60ULL;
    return std::format("{:02}:{:02}:{:02}", mm, ss, ff);
}

std::filesystem::path resolve_sequence_path(std::string_view raw, const std::filesystem::path& base_dir) {
    std::string_view sv = raw;
    if (sv.starts_with("file://")) sv.remove_prefix(7u);
    std::filesystem::path p(sv);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    return p;
}

JsonValue make_sequence_track_counts_json(const scene::SequenceDocument& seq) {
    JsonValue tc = JsonValue::make_object();
    tc.set("camera_cuts", static_cast<uint64_t>(seq.camera_cuts.size()));
    tc.set("camera_rail", static_cast<uint64_t>(seq.camera_rail.size()));
    tc.set("camera_rig", static_cast<uint64_t>(seq.camera_rig.size()));
    tc.set("post_process_keys", static_cast<uint64_t>(seq.post_process_keys.size()));
    tc.set("transform_tracks", static_cast<uint64_t>(seq.transform_tracks.size()));
    tc.set("material_tracks", static_cast<uint64_t>(seq.material_tracks.size()));
    tc.set("material_param_tracks", static_cast<uint64_t>(seq.material_param_tracks.size()));
    tc.set("anim_blend_tracks", static_cast<uint64_t>(seq.anim_blend_tracks.size()));
    tc.set("atmosphere_tracks", static_cast<uint64_t>(seq.atmosphere_tracks.size()));
    tc.set("subtitles", static_cast<uint64_t>(seq.subtitles.size()));
    tc.set("anim_cues", static_cast<uint64_t>(seq.anim_cues.size()));
    tc.set("audio_cues", static_cast<uint64_t>(seq.audio_cues.size()));
    tc.set("particle_cues", static_cast<uint64_t>(seq.particle_cues.size()));
    tc.set("event_cues", static_cast<uint64_t>(seq.event_cues.size()));
    return tc;
}

bool try_parse_f3(const JsonValue* v, Float3& out) noexcept {
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    for (size_t i = 0u; i < 3u; ++i) {
        if (!v->array_val[i].is_number() || !std::isfinite(v->array_val[i].number_val)) return false;
    }
    out = Float3{
        static_cast<float>(v->array_val[0].number_val),
        static_cast<float>(v->array_val[1].number_val),
        static_cast<float>(v->array_val[2].number_val)
    };
    return true;
}

bool try_parse_f4(const JsonValue* v, Float4& out) noexcept {
    if (!v || !v->is_array() || (v->array_val.size() != 3u && v->array_val.size() != 4u)) return false;
    for (size_t i = 0u; i < v->array_val.size(); ++i) {
        if (!v->array_val[i].is_number() || !std::isfinite(v->array_val[i].number_val)) return false;
    }
    out = Float4{
        static_cast<float>(v->array_val[0].number_val),
        static_cast<float>(v->array_val[1].number_val),
        static_cast<float>(v->array_val[2].number_val),
        v->array_val.size() == 4u ? static_cast<float>(v->array_val[3].number_val) : 1.0f
    };
    return true;
}

} // namespace

Result<JsonValue> AuthoringSession::tool_sequence_inspect(const JsonValue& args) {
    scene::SequenceDocument seq{};
    std::filesystem::path resolved_path;

    if (const auto* src_j = args.find("source"); src_j && src_j->is_string() && !src_j->string_val.empty()) {
        std::string_view sv = src_j->string_val;
        size_t i = 0u;
        while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
        if (i < sv.size() && sv[i] == '{') {
            auto jv = scene::parse_json(sv);
            if (!jv) return std::unexpected(jv.error());
            auto parsed = scene::sequence_from_json(*jv);
            if (!parsed) return std::unexpected(parsed.error());
            seq = std::move(*parsed);
        } else {
            auto parsed = scene::parse_stseq(sv);
            if (!parsed) return std::unexpected(parsed.error());
            seq = std::move(*parsed);
        }
    } else if (const auto* path_j = args.find("path"); path_j && path_j->is_string() && !path_j->string_val.empty()) {
        resolved_path = resolve_sequence_path(path_j->string_val, resolve_base_dir());
        auto loaded = scene::load_stseq(resolved_path);
        if (!loaded) return std::unexpected(loaded.error());
        seq = std::move(*loaded);
    } else if (!active_sequence_doc_.name.empty() && active_sequence_doc_.name != "UntitledSequence") {
        seq = active_sequence_doc_;
        resolved_path = active_sequence_path_;
    } else if (sequence_player_ && sequence_player_->is_loaded()) {
        seq = sequence_player_->document();
    } else if (!doc_.settings.intro_sequence.empty()) {
        resolved_path = resolve_sequence_path(doc_.settings.intro_sequence, resolve_base_dir());
        auto loaded = scene::load_stseq(resolved_path);
        if (!loaded) return std::unexpected(loaded.error());
        seq = std::move(*loaded);
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "sequence.inspect requires 'path', 'source', an active session sequence, or scene intro_sequence"));
    }

    float time_sec = 0.0f;
    if (const auto* tj = args.find("time_sec")) {
        if (!tj->is_number() || !std::isfinite(tj->number_val) || tj->number_val < 0.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'time_sec'"));
        }
        time_sec = static_cast<float>(tj->number_val);
    }
    uint32_t fps = 24u;
    if (const auto* fj = args.find("fps")) {
        if (!fj->is_number() || fj->number_val < 1.0 || fj->number_val > 240.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'fps' (expected 1..240)"));
        }
        fps = static_cast<uint32_t>(std::round(fj->number_val));
    }
    bool include_document = true;
    if (const auto* dj = args.find("include_document"); dj && dj->is_bool()) include_document = dj->bool_val;
    bool include_dsl = false;
    if (const auto* dsj = args.find("include_dsl"); dsj && dsj->is_bool()) include_dsl = dsj->bool_val;

    // Resolve live scene entity/camera lookups when evaluating camera at time_sec
    const ecs::World& w = play_.active ? play_.session.world() : edit_world_;
    const scene::EntityMap& em = play_.active ? play_.session.entity_map() : edit_entity_map_;
    auto find_ent = [&](std::string_view name) -> ecs::Entity {
        const std::string key(name);
        if (auto it = em.entities.find(key); it != em.entities.end() && w.is_alive(it->second)) return it->second;
        if (auto it = em.cameras.find(key); it != em.cameras.end() && w.is_alive(it->second)) return it->second;
        return ecs::Entity::null();
    };
    scene::EntityPositionLookup ent_pos = [&](std::string_view name) -> std::optional<Float3> {
        const ecs::Entity e = find_ent(name);
        if (e.is_valid()) {
            if (const auto* tf = w.get<ecs::TransformComponent>(e)) return tf->position;
        }
        for (const auto& se : doc_.entities) {
            if (se.name == name) return se.pos;
        }
        return std::nullopt;
    };
    scene::CameraPoseLookup cam_pose = [&](std::string_view name) -> std::optional<scene::CameraPose> {
        const ecs::Entity e = find_ent(name);
        if (e.is_valid()) {
            const auto* tf = w.get<ecs::TransformComponent>(e);
            const auto* cc = w.get<ecs::CameraComponent>(e);
            if (tf && cc) return scene::CameraPose{tf->position, tf->rotation, cc->fov_y_deg};
        }
        for (const auto& sc : doc_.cameras) {
            if (sc.name == name) {
                return scene::CameraPose{sc.pos, scene::sequence_look_at_rotation(sc.pos, sc.look_at), sc.fov};
            }
        }
        return std::nullopt;
    };

    const scene::EvaluatedCamera cam = scene::evaluate_sequence_camera_resolved(seq, time_sec, ent_pos, cam_pose);
    const scene::EvaluatedPostProcess pp = scene::evaluate_post_process_track(seq, time_sec);
    const auto subs = scene::evaluate_sequence_subtitles(seq, time_sec);

    JsonValue out = JsonValue::make_object();
    out.set("name", seq.name);
    out.set("version", seq.version);
    out.set("duration_sec", static_cast<double>(seq.duration_sec));
    out.set("loop", seq.loop);
    out.set("sequence_hash", std::format("0x{:016x}", scene::compute_sequence_hash(seq)));
    out.set("time_sec", static_cast<double>(time_sec));
    out.set("fps", fps);
    out.set("timecode", format_mcp_timecode(time_sec, fps));
    if (!resolved_path.empty()) {
        out.set("path", resolved_path.generic_string());
    }
    out.set("tracks", make_sequence_track_counts_json(seq));

    // Evaluated snapshot at time_sec
    JsonValue ev = JsonValue::make_object();
    {
        JsonValue jcam = JsonValue::make_object();
        const char* mode_s = "none";
        switch (cam.mode) {
            case scene::EvaluatedCameraMode::None: mode_s = "none"; break;
            case scene::EvaluatedCameraMode::Cut: mode_s = "cut"; break;
            case scene::EvaluatedCameraMode::Rail: mode_s = "rail"; break;
            case scene::EvaluatedCameraMode::Rig: mode_s = "rig"; break;
            case scene::EvaluatedCameraMode::BlendedCut: mode_s = "blended_cut"; break;
        }
        jcam.set("mode", mode_s);
        jcam.set("cut_camera_entity", cam.cut_camera_entity);
        jcam.set("from_camera_entity", cam.from_camera_entity);
        jcam.set("has_blend", cam.has_blend);
        jcam.set("blend_alpha", static_cast<double>(cam.blend_alpha));
        jcam.set("look_at_entity", cam.look_at_entity);
        jcam.set("fov_deg", static_cast<double>(cam.fov_deg));
        jcam.set("roll_deg", static_cast<double>(cam.roll_deg));
        auto arr3 = [](Float3 v) {
            JsonValue a = JsonValue::make_array();
            a.push_back(static_cast<double>(v.x));
            a.push_back(static_cast<double>(v.y));
            a.push_back(static_cast<double>(v.z));
            return a;
        };
        auto arr4 = [](Float4 v) {
            JsonValue a = JsonValue::make_array();
            a.push_back(static_cast<double>(v.x));
            a.push_back(static_cast<double>(v.y));
            a.push_back(static_cast<double>(v.z));
            a.push_back(static_cast<double>(v.w));
            return a;
        };
        jcam.set("pos", arr3(cam.pos));
        jcam.set("look_at", arr3(cam.look_at));
        jcam.set("rotation", arr4(Float4{cam.rotation.x, cam.rotation.y, cam.rotation.z, cam.rotation.w}));
        ev.set("camera", std::move(jcam));

        JsonValue jpp = JsonValue::make_object();
        jpp.set("active", pp.active);
        jpp.set("exposure", static_cast<double>(pp.exposure));
        jpp.set("dof_focus_dist", static_cast<double>(pp.dof_focus_dist));
        jpp.set("dof_aperture", static_cast<double>(pp.dof_aperture));
        jpp.set("dof_focal_length", static_cast<double>(pp.dof_focal_length));
        jpp.set("bloom_intensity", static_cast<double>(pp.bloom_intensity));
        jpp.set("letterbox_aspect", static_cast<double>(pp.letterbox_aspect));
        jpp.set("fade_rgba", arr4(pp.fade_rgba));
        ev.set("post_process", std::move(jpp));

        JsonValue jsubs = JsonValue::make_array();
        for (const auto& s : subs) {
            JsonValue js = JsonValue::make_object();
            js.set("start_sec", static_cast<double>(s.start_sec));
            js.set("end_sec", static_cast<double>(s.end_sec));
            js.set("speaker", s.speaker);
            js.set("text", s.text);
            js.set("color", arr4(s.color));
            jsubs.push_back(std::move(js));
        }
        ev.set("subtitles", std::move(jsubs));

        JsonValue jmps = JsonValue::make_array();
        for (const auto& tr : seq.material_param_tracks) {
            if (auto mpe = scene::evaluate_material_param_track(tr, time_sec)) {
                JsonValue jm = JsonValue::make_object();
                jm.set("target_entity", mpe->target_entity);
                jm.set("param_name", mpe->param_name);
                jm.set("value", arr4(mpe->value));
                jmps.push_back(std::move(jm));
            }
        }
        ev.set("material_params", std::move(jmps));

        JsonValue jabs = JsonValue::make_array();
        for (const auto& tr : seq.anim_blend_tracks) {
            if (auto abe = scene::evaluate_anim_blend_track(tr, time_sec)) {
                JsonValue ja = JsonValue::make_object();
                ja.set("target_entity", abe->target_entity);
                ja.set("layer_index", abe->layer_index);
                ja.set("layer_weight", static_cast<double>(abe->layer_weight));
                if (abe->has_param) {
                    ja.set("param_name", abe->param_name);
                    ja.set("param_value", static_cast<double>(abe->param_value));
                }
                if (abe->has_morph) {
                    ja.set("morph_index", abe->morph_index);
                    ja.set("morph_weight", static_cast<double>(abe->morph_weight));
                }
                jabs.push_back(std::move(ja));
            }
        }
        ev.set("anim_blends", std::move(jabs));
    }
    out.set("evaluated", std::move(ev));

    JsonValue jdeps = JsonValue::make_array();
    for (const std::string& dep : scene::extract_sequence_dependencies(seq)) {
        jdeps.push_back(dep);
    }
    out.set("dependencies", std::move(jdeps));

    if (include_document) {
        out.set("document", scene::sequence_to_json(seq));
    }
    if (include_dsl) {
        out.set("dsl", scene::format_stseq(seq));
    }
    return out;
}

Result<JsonValue> AuthoringSession::tool_sequence_edit(const JsonValue& args) {
    const auto* ops_j = args.find("ops");
    if (!ops_j || !ops_j->is_array() || ops_j->array_val.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "sequence.edit requires non-empty 'ops' array"));
    }

    bool create_if_missing = false;
    if (const auto* cm = args.find("create_if_missing"); cm && cm->is_bool()) {
        create_if_missing = cm->bool_val;
    }

    std::filesystem::path resolved_path;
    scene::SequenceDocument before{};
    bool loaded_before = false;

    if (const auto* path_j = args.find("path"); path_j && path_j->is_string() && !path_j->string_val.empty()) {
        resolved_path = resolve_sequence_path(path_j->string_val, resolve_base_dir());
        std::error_code ec;
        if (std::filesystem::exists(resolved_path, ec) && !ec) {
            auto loaded = scene::load_stseq(resolved_path);
            if (!loaded) return std::unexpected(loaded.error());
            before = std::move(*loaded);
            loaded_before = true;
        } else if (create_if_missing) {
            before = scene::SequenceDocument{};
            before.name = resolved_path.stem().string();
            if (before.name.empty()) before.name = "NewSequence";
            before.version = scene::kCurrentSequenceSchemaVersion;
            before.duration_sec = 4.0f;
            loaded_before = true;
        } else {
            return std::unexpected(make_error(
                ErrorCode::NotFound, "Sequence file not found: " + resolved_path.string()));
        }
    } else if (const auto* src_j = args.find("source"); src_j && src_j->is_string() && !src_j->string_val.empty()) {
        std::string_view sv = src_j->string_val;
        size_t i = 0u;
        while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
        if (i < sv.size() && sv[i] == '{') {
            auto jv = scene::parse_json(sv);
            if (!jv) return std::unexpected(jv.error());
            auto parsed = scene::sequence_from_json(*jv);
            if (!parsed) return std::unexpected(parsed.error());
            before = std::move(*parsed);
        } else {
            auto parsed = scene::parse_stseq(sv);
            if (!parsed) return std::unexpected(parsed.error());
            before = std::move(*parsed);
        }
        loaded_before = true;
    } else if (!active_sequence_doc_.name.empty() && active_sequence_doc_.name != "UntitledSequence") {
        before = active_sequence_doc_;
        resolved_path = active_sequence_path_;
        loaded_before = true;
    }

    if (!loaded_before) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "sequence.edit requires 'path', 'source', or an active session sequence"));
    }

    bool save_disk = !resolved_path.empty();
    if (const auto* sj = args.find("save"); sj && sj->is_bool()) {
        save_disk = sj->bool_val;
    }
    std::string action_label = "MCP sequence.edit";
    if (const auto* lj = args.find("label"); lj && lj->is_string() && !lj->string_val.empty()) {
        action_label = lj->string_val;
    }

    scene::SequenceDocument candidate = before;
    uint32_t ops_applied = 0u;

    auto sort_by_time = [](auto& vec) {
        std::stable_sort(vec.begin(), vec.end(),
                         [](const auto& a, const auto& b) noexcept { return a.time_sec < b.time_sec; });
    };

    auto strict_f32 = [](const JsonValue* v, std::string_view field, float& out) -> Status {
        if (!v || !v->is_number() || !std::isfinite(v->number_val) ||
            std::abs(v->number_val) > static_cast<double>(std::numeric_limits<float>::max())) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Invalid finite float for '{}'", field)));
        }
        out = static_cast<float>(v->number_val);
        return {};
    };
    auto strict_opt_f32 = [&](const JsonValue& op, std::string_view field, float& out) -> Status {
        const auto* v = op.find(field);
        if (!v) return {};
        return strict_f32(v, field, out);
    };
    auto strict_opt_u32 = [](const JsonValue& op, std::string_view field, uint32_t& out) -> Status {
        const auto* v = op.find(field);
        if (!v) return {};
        if (!v->is_number() || !std::isfinite(v->number_val) ||
            v->number_val < 0.0 || v->number_val > static_cast<double>(UINT32_MAX)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Invalid non-negative integer for '{}'", field)));
        }
        const double rounded = std::round(v->number_val);
        if (std::abs(rounded - v->number_val) > 1e-6) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Expected integer for '{}'", field)));
        }
        out = static_cast<uint32_t>(rounded);
        return {};
    };
    auto strict_index = [](const JsonValue& op, size_t max_len, std::string_view op_name, size_t& out) -> Status {
        const auto* idx_j = op.find("index");
        if (!idx_j || !idx_j->is_number() || !std::isfinite(idx_j->number_val) || idx_j->number_val < 0.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("{} invalid index", op_name)));
        }
        const double rounded = std::round(idx_j->number_val);
        if (std::abs(rounded - idx_j->number_val) > 1e-6 ||
            rounded >= static_cast<double>(max_len)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("{} index out of bounds", op_name)));
        }
        out = static_cast<size_t>(rounded);
        return {};
    };
    auto strict_opt_f3 = [](const JsonValue& op, std::string_view field, Float3& out) -> Status {
        const auto* v = op.find(field);
        if (!v) return {};
        if (!try_parse_f3(v, out)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Invalid 3-element float array for '{}'", field)));
        }
        return {};
    };
    auto strict_opt_f4 = [](const JsonValue& op, std::string_view field, Float4& out) -> Status {
        const auto* v = op.find(field);
        if (!v) return {};
        if (!try_parse_f4(v, out)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Invalid 3/4-element float array for '{}'", field)));
        }
        return {};
    };
    auto strict_opt_tangent = [](const JsonValue& op, scene::KeyTangent& out) -> Status {
        const auto* v = op.find("tangent");
        if (!v) return {};
        if (!v->is_object()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'tangent' (expected object)"));
        }
        if (const auto* jm = v->find("mode")) {
            if (!jm->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid tangent.mode"));
            }
            auto m = scene::parse_tangent_mode(jm->string_val);
            if (!m) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown tangent.mode"));
            out.mode = *m;
        }
        auto read_tf = [&](std::string_view k, float& dst) -> Status {
            const auto* fv = v->find(k);
            if (!fv) return {};
            if (!fv->is_number() || !std::isfinite(fv->number_val) ||
                std::abs(fv->number_val) > static_cast<double>(std::numeric_limits<float>::max())) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  std::format("Invalid finite float for tangent.{}", k)));
            }
            dst = static_cast<float>(fv->number_val);
            return {};
        };
        if (auto st = read_tf("in_tangent", out.in_tangent); !st) return st;
        if (auto st = read_tf("out_tangent", out.out_tangent); !st) return st;
        if (auto st = read_tf("in_weight", out.in_weight); !st) return st;
        if (auto st = read_tf("out_weight", out.out_weight); !st) return st;
        return {};
    };
    auto strict_opt_easing = [](const JsonValue& op, std::string_view field, scene::SequenceEasing& out) -> Status {
        const auto* v = op.find(field);
        if (!v) return {};
        if (!v->is_string()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Invalid string for '{}'", field)));
        }
        auto e = scene::parse_sequence_easing(v->string_val);
        if (!e) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              std::format("Unknown {} '{}'", field, v->string_val)));
        }
        out = *e;
        return {};
    };
    auto strict_opt_curve_mode = [](const JsonValue& op, scene::CurveInterpMode& out) -> Status {
        const auto* v = op.find("curve_mode");
        if (!v) return {};
        if (!v->is_string()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid string for 'curve_mode'"));
        }
        auto cm = scene::parse_curve_interp_mode(v->string_val);
        if (!cm) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown curve_mode '" + v->string_val + "'"));
        }
        out = *cm;
        return {};
    };

    for (size_t oi = 0u; oi < ops_j->array_val.size(); ++oi) {
        const JsonValue& op = ops_j->array_val[oi];
        if (!op.is_object()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "sequence.edit op must be an object"));
        }
        const auto* kind_j = op.find("op");
        if (!kind_j || !kind_j->is_string()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "sequence.edit op missing string 'op'"));
        }
        const std::string& kind = kind_j->string_val;

        if (kind == "set_meta") {
            if (const auto* v = op.find("name")) {
                if (!v->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "set_meta 'name' must be string"));
                candidate.name = v->string_val;
            }
            if (auto st = strict_opt_u32(op, "version", candidate.version); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "duration_sec", candidate.duration_sec); !st) return std::unexpected(st.error());
            if (const auto* v = op.find("loop")) {
                if (!v->is_bool()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "set_meta 'loop' must be boolean"));
                candidate.loop = v->bool_val;
            }
        } else if (kind == "replace_document") {
            const auto* doc_j = op.find("document");
            if (!doc_j) return std::unexpected(make_error(ErrorCode::InvalidArgument, "replace_document requires 'document'"));
            auto parsed = scene::sequence_from_json(*doc_j);
            if (!parsed) return std::unexpected(parsed.error());
            candidate = std::move(*parsed);
        } else if (kind == "upsert_camera_cut") {
            scene::CameraCutKey ck{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", ck.time_sec); !st) return std::unexpected(st.error());
            if (const auto* v = op.find("camera_entity")) {
                if (!v->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "camera_entity must be string"));
                ck.camera_entity = v->string_val;
            }
            if (auto st = strict_opt_f32(op, "blend_duration_sec", ck.blend_duration_sec); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_easing(op, "blend_easing", ck.blend_easing); !st) return std::unexpected(st.error());
            bool replaced = false;
            for (auto& existing : candidate.camera_cuts) {
                if (std::abs(existing.time_sec - ck.time_sec) <= 1e-4f) { existing = ck; replaced = true; break; }
            }
            if (!replaced) { candidate.camera_cuts.push_back(std::move(ck)); sort_by_time(candidate.camera_cuts); }
        } else if (kind == "remove_camera_cut") {
            size_t idx = 0u;
            if (auto st = strict_index(op, candidate.camera_cuts.size(), "remove_camera_cut", idx); !st) {
                return std::unexpected(st.error());
            }
            candidate.camera_cuts.erase(candidate.camera_cuts.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (kind == "upsert_camera_rail_key") {
            scene::CameraRailKey rk{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", rk.time_sec); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f3(op, "pos", rk.pos); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f3(op, "look_at", rk.look_at); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "fov_deg", rk.fov_deg); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "roll_deg", rk.roll_deg); !st) return std::unexpected(st.error());
            if (rk.roll_deg != 0.0f) {
                candidate.version = std::max(candidate.version, 2u);
            }
            bool replaced = false;
            for (auto& existing : candidate.camera_rail) {
                if (std::abs(existing.time_sec - rk.time_sec) <= 1e-4f) { existing = rk; replaced = true; break; }
            }
            if (!replaced) { candidate.camera_rail.push_back(rk); sort_by_time(candidate.camera_rail); }
        } else if (kind == "upsert_camera_rig_key") {
            scene::CameraRigKey rk{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", rk.time_sec); !st) return std::unexpected(st.error());
            if (const auto* v = op.find("mode")) {
                if (!v->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "camera_rig mode must be string"));
                auto m = scene::parse_camera_rig_mode(v->string_val);
                if (!m) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown camera_rig mode"));
                rk.mode = *m;
            }
            if (auto st = strict_opt_f3(op, "pos", rk.pos); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f3(op, "look_at", rk.look_at); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f3(op, "crane_pivot", rk.crane_pivot); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "crane_arm_length", rk.crane_arm_length); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "crane_pitch_deg", rk.crane_pitch_deg); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "crane_yaw_deg", rk.crane_yaw_deg); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "crane_roll_deg", rk.crane_roll_deg); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "fov_deg", rk.fov_deg); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "roll_deg", rk.roll_deg); !st) return std::unexpected(st.error());
            if (const auto* v = op.find("look_at_entity")) {
                if (!v->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "look_at_entity must be string"));
                rk.look_at_entity = v->string_val;
            }
            if (auto st = strict_opt_f3(op, "look_at_offset", rk.look_at_offset); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "shake_amplitude", rk.shake_amplitude); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "shake_frequency", rk.shake_frequency); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_u32(op, "shake_seed", rk.shake_seed); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_easing(op, "easing", rk.easing); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_curve_mode(op, rk.curve_mode); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_tangent(op, rk.tangent); !st) return std::unexpected(st.error());
            candidate.version = std::max(candidate.version, 2u);
            bool replaced = false;
            for (auto& existing : candidate.camera_rig) {
                if (std::abs(existing.time_sec - rk.time_sec) <= 1e-4f) { existing = rk; replaced = true; break; }
            }
            if (!replaced) { candidate.camera_rig.push_back(std::move(rk)); sort_by_time(candidate.camera_rig); }
        } else if (kind == "remove_camera_rig_key") {
            size_t idx = 0u;
            if (auto st = strict_index(op, candidate.camera_rig.size(), "remove_camera_rig_key", idx); !st) {
                return std::unexpected(st.error());
            }
            candidate.camera_rig.erase(candidate.camera_rig.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (kind == "upsert_post_process_key") {
            scene::PostProcessKey pk{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", pk.time_sec); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "exposure", pk.exposure); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "dof_focus_dist", pk.dof_focus_dist); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "dof_aperture", pk.dof_aperture); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "dof_focal_length", pk.dof_focal_length); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "bloom_intensity", pk.bloom_intensity); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "letterbox_aspect", pk.letterbox_aspect); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f4(op, "fade_rgba", pk.fade_rgba); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_easing(op, "easing", pk.easing); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_curve_mode(op, pk.curve_mode); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_tangent(op, pk.tangent); !st) return std::unexpected(st.error());
            candidate.version = std::max(candidate.version, 2u);
            bool replaced = false;
            for (auto& existing : candidate.post_process_keys) {
                if (std::abs(existing.time_sec - pk.time_sec) <= 1e-4f) { existing = pk; replaced = true; break; }
            }
            if (!replaced) { candidate.post_process_keys.push_back(pk); sort_by_time(candidate.post_process_keys); }
        } else if (kind == "remove_post_process_key") {
            size_t idx = 0u;
            if (auto st = strict_index(op, candidate.post_process_keys.size(), "remove_post_process_key", idx); !st) {
                return std::unexpected(st.error());
            }
            candidate.post_process_keys.erase(candidate.post_process_keys.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (kind == "upsert_material_param_key") {
            const auto* te = op.find("target_entity");
            const auto* pn = op.find("param_name");
            if (!te || !te->is_string() || !pn || !pn->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "upsert_material_param_key requires target_entity, param_name, time_sec"));
            }
            scene::MaterialParamKey mk{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", mk.time_sec); !st) return std::unexpected(st.error());
            uint32_t vk_u32 = 0u;
            bool has_vk = false;
            if (const auto* vk = op.find("value_kind")) {
                has_vk = true;
                if (vk->is_string()) {
                    if (vk->string_val == "scalar" || vk->string_val == "float") vk_u32 = 0u;
                    else if (vk->string_val == "vec3") vk_u32 = 2u;
                    else if (vk->string_val == "vec4" || vk->string_val == "color") vk_u32 = 3u;
                    else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown material_param value_kind"));
                } else {
                    if (auto st = strict_opt_u32(op, "value_kind", vk_u32); !st) return std::unexpected(st.error());
                    if (vk_u32 != 0u && vk_u32 != 2u && vk_u32 != 3u) {
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid value_kind (expected 0, 2, or 3)"));
                    }
                }
            }
            if (const auto* val = op.find("value")) {
                if (val->is_number()) {
                    float f = 0.0f;
                    if (auto st = strict_f32(val, "value", f); !st) return std::unexpected(st.error());
                    mk.value = Float4{f, 0.0f, 0.0f, 1.0f};
                } else if (!try_parse_f4(val, mk.value)) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'value' for upsert_material_param_key"));
                }
            }
            if (auto st = strict_opt_easing(op, "easing", mk.easing); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_curve_mode(op, mk.curve_mode); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_tangent(op, mk.tangent); !st) return std::unexpected(st.error());

            scene::MaterialParamTrack* target_tr = nullptr;
            for (auto& tr : candidate.material_param_tracks) {
                if (tr.target_entity == te->string_val && tr.param_name == pn->string_val) {
                    target_tr = &tr;
                    break;
                }
            }
            if (!target_tr) {
                scene::MaterialParamTrack ntr{};
                ntr.target_entity = te->string_val;
                ntr.param_name = pn->string_val;
                if (has_vk) ntr.value_kind = static_cast<uint8_t>(vk_u32);
                candidate.material_param_tracks.push_back(std::move(ntr));
                target_tr = &candidate.material_param_tracks.back();
            } else if (has_vk) {
                target_tr->value_kind = static_cast<uint8_t>(vk_u32);
            }
            candidate.version = std::max(candidate.version, 2u);
            bool replaced = false;
            for (auto& existing : target_tr->keys) {
                if (std::abs(existing.time_sec - mk.time_sec) <= 1e-4f) { existing = mk; replaced = true; break; }
            }
            if (!replaced) { target_tr->keys.push_back(mk); sort_by_time(target_tr->keys); }
        } else if (kind == "upsert_anim_blend_key") {
            const auto* te = op.find("target_entity");
            if (!te || !te->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "upsert_anim_blend_key requires target_entity and time_sec"));
            }
            scene::AnimBlendKey ak{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", ak.time_sec); !st) return std::unexpected(st.error());
            if (op.find("clip_index") != nullptr) {
                if (auto st = strict_opt_u32(op, "clip_index", ak.clip_index); !st) return std::unexpected(st.error());
                ak.has_clip = true;
            }
            if (auto st = strict_opt_f32(op, "clip_time_sec", ak.clip_time_sec); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_u32(op, "layer_index", ak.layer_index); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_f32(op, "layer_weight", ak.layer_weight); !st) return std::unexpected(st.error());
            if (const auto* v = op.find("param_name")) {
                if (!v->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "param_name must be string"));
                ak.param_name = v->string_val;
                ak.has_param = true;
            }
            if (op.find("param_value") != nullptr) {
                if (auto st = strict_opt_f32(op, "param_value", ak.param_value); !st) return std::unexpected(st.error());
                ak.has_param = true;
            }
            if (op.find("morph_index") != nullptr) {
                if (auto st = strict_opt_u32(op, "morph_index", ak.morph_index); !st) return std::unexpected(st.error());
                ak.has_morph = true;
            }
            if (op.find("morph_weight") != nullptr) {
                if (auto st = strict_opt_f32(op, "morph_weight", ak.morph_weight); !st) return std::unexpected(st.error());
                ak.has_morph = true;
            }
            if (auto st = strict_opt_easing(op, "easing", ak.easing); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_curve_mode(op, ak.curve_mode); !st) return std::unexpected(st.error());
            if (auto st = strict_opt_tangent(op, ak.tangent); !st) return std::unexpected(st.error());

            scene::AnimBlendTrack* target_tr = nullptr;
            for (auto& tr : candidate.anim_blend_tracks) {
                if (tr.target_entity == te->string_val) { target_tr = &tr; break; }
            }
            if (!target_tr) {
                candidate.anim_blend_tracks.push_back(scene::AnimBlendTrack{te->string_val, {}});
                target_tr = &candidate.anim_blend_tracks.back();
            }
            candidate.version = std::max(candidate.version, 2u);
            bool replaced = false;
            for (auto& existing : target_tr->keys) {
                if (std::abs(existing.time_sec - ak.time_sec) <= 1e-4f) { existing = ak; replaced = true; break; }
            }
            if (!replaced) { target_tr->keys.push_back(std::move(ak)); sort_by_time(target_tr->keys); }
        } else if (kind == "upsert_subtitle") {
            scene::SubtitleEntry se{};
            if (auto st = strict_f32(op.find("start_sec"), "start_sec", se.start_sec); !st) return std::unexpected(st.error());
            if (auto st = strict_f32(op.find("end_sec"), "end_sec", se.end_sec); !st) return std::unexpected(st.error());
            const auto* tx = op.find("text");
            if (!tx || !tx->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "upsert_subtitle requires start_sec, end_sec, text"));
            }
            se.text = tx->string_val;
            if (const auto* sp = op.find("speaker")) {
                if (!sp->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "speaker must be string"));
                se.speaker = sp->string_val;
            }
            if (auto st = strict_opt_f4(op, "color", se.color); !st) return std::unexpected(st.error());
            candidate.version = std::max(candidate.version, 2u);
            bool replaced = false;
            for (auto& existing : candidate.subtitles) {
                if (std::abs(existing.start_sec - se.start_sec) <= 1e-4f) { existing = se; replaced = true; break; }
            }
            if (!replaced) {
                candidate.subtitles.push_back(std::move(se));
                std::stable_sort(candidate.subtitles.begin(), candidate.subtitles.end(),
                                 [](const auto& a, const auto& b) noexcept { return a.start_sec < b.start_sec; });
            }
        } else if (kind == "remove_subtitle") {
            size_t idx = 0u;
            if (auto st = strict_index(op, candidate.subtitles.size(), "remove_subtitle", idx); !st) {
                return std::unexpected(st.error());
            }
            candidate.subtitles.erase(candidate.subtitles.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (kind == "auto_tangents") {
            scene::TangentMode tmode = scene::TangentMode::ClampedAuto;
            if (const auto* mj = op.find("mode")) {
                if (!mj->is_string()) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "auto_tangents 'mode' must be string"));
                }
                auto parsed = scene::parse_tangent_mode(mj->string_val);
                if (!parsed) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown auto_tangents mode '" + mj->string_val + "'"));
                }
                tmode = *parsed;
            }
            auto apply_to_keys = [&](auto& keys, auto getter) {
                if (keys.size() < 2u) return;
                std::vector<float> ts, vs;
                std::vector<scene::KeyTangent> tans;
                ts.reserve(keys.size());
                vs.reserve(keys.size());
                tans.reserve(keys.size());
                for (auto& k : keys) {
                    k.tangent.mode = tmode;
                    if (k.curve_mode == scene::CurveInterpMode::Easing) {
                        k.curve_mode = scene::CurveInterpMode::Hermite;
                    }
                    ts.push_back(k.time_sec);
                    vs.push_back(getter(k));
                    tans.push_back(k.tangent);
                }
                scene::compute_auto_tangents(ts, vs, tans);
                for (size_t i = 0u; i < keys.size(); ++i) {
                    keys[i].tangent = tans[i];
                }
            };
            apply_to_keys(candidate.camera_rig, [](const scene::CameraRigKey& k) { return k.fov_deg; });
            apply_to_keys(candidate.post_process_keys, [](const scene::PostProcessKey& k) { return k.exposure; });
            for (auto& tr : candidate.material_param_tracks) {
                apply_to_keys(tr.keys, [](const scene::MaterialParamKey& k) { return k.value.x; });
            }
            for (auto& tr : candidate.anim_blend_tracks) {
                apply_to_keys(tr.keys, [](const scene::AnimBlendKey& k) { return k.layer_weight; });
            }
            candidate.version = std::max(candidate.version, 2u);
        } else if (kind == "upsert_event_cue") {
            scene::EventCueKey ev{};
            if (auto st = strict_f32(op.find("time_sec"), "time_sec", ev.time_sec); !st) return std::unexpected(st.error());
            const auto* nj = op.find("event_name");
            if (!nj || !nj->is_string()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "upsert_event_cue requires time_sec and event_name"));
            }
            ev.event_name = nj->string_val;
            if (const auto* pj = op.find("payload")) {
                if (!pj->is_string()) return std::unexpected(make_error(ErrorCode::InvalidArgument, "payload must be string"));
                ev.payload = pj->string_val;
            }
            candidate.event_cues.push_back(std::move(ev));
            sort_by_time(candidate.event_cues);
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown sequence.edit op '" + kind + "'"));
        }
        ++ops_applied;
    }

    if (auto vst = scene::validate_sequence(candidate); !vst) {
        return std::unexpected(vst.error());
    }

    scene::SequenceDocument prev_doc = active_sequence_doc_;
    std::filesystem::path prev_path = active_sequence_path_;
    active_sequence_doc_ = before;
    active_sequence_path_ = resolved_path;

    auto on_apply = [save_disk, resolved_path](const scene::SequenceDocument& updated) -> Status {
        if (save_disk && !resolved_path.empty()) {
            return scene::save_stseq(resolved_path, updated);
        }
        return {};
    };

    auto cmd = std::make_unique<editor::ModifySequenceCommand>(
        &active_sequence_doc_,
        before,
        candidate,
        action_label,
        0u,
        std::move(on_apply));
    auto ctx = make_command_context();
    if (auto st = undo_stack_.execute_and_push(std::move(cmd), ctx); !st) {
        active_sequence_doc_ = std::move(prev_doc);
        active_sequence_path_ = std::move(prev_path);
        return std::unexpected(st.error());
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("ops_applied", ops_applied);
    out.set("saved", save_disk && !resolved_path.empty());
    if (!resolved_path.empty()) {
        out.set("path", resolved_path.generic_string());
    }
    out.set("name", active_sequence_doc_.name);
    out.set("version", active_sequence_doc_.version);
    out.set("duration_sec", static_cast<double>(active_sequence_doc_.duration_sec));
    out.set("sequence_hash", std::format("0x{:016x}", scene::compute_sequence_hash(active_sequence_doc_)));
    out.set("tracks", make_sequence_track_counts_json(active_sequence_doc_));
    out.set("undo_depth", static_cast<uint64_t>(undo_stack_.undo_count()));
    return out;
}

// ============================================================================
// Tools 31 & 32: editor.journal_status & editor.recover (Rank 12)
// ============================================================================

Result<JsonValue> AuthoringSession::tool_editor_journal_status(const JsonValue& args) {
    std::string scene_str;
    std::string rec_dir_str;
    if (const auto* sv = args.find("scene_path")) {
        if (!try_get_str(sv, scene_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'scene_path' (expected string)"));
        }
    }
    if (const auto* rv = args.find("recovery_dir")) {
        if (!try_get_str(rv, rec_dir_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'recovery_dir' (expected string)"));
        }
    }

    const std::filesystem::path target_scene = scene_str.empty()
        ? scene_path_
        : std::filesystem::path(scene_str);
    if (target_scene.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "editor.journal_status requires 'scene_path' or an active loaded scene"));
    }

    editor::RecoveryJournalOptions opts{};
    opts.scene_path = target_scene;
    opts.recovery_dir = !rec_dir_str.empty()
        ? std::filesystem::path(rec_dir_str)
        : (paths_match_scene_target(target_scene, scene_path_) ? recovery_dir_ : std::filesystem::path{});

    const bool self_attached = recovery_journal_.is_open() &&
                               paths_match_scene_target(target_scene, recovery_journal_.scene_path());
    if (self_attached && pending_recovery_plan_.has_value()) {
        JsonValue out = editor::RecoveryJournal::status_to_json(pending_recovery_plan_->status);
        out.set("ok", true);
        out.set("session_journal_attached", true);
        out.set("session_wal_last_seq", recovery_journal_.last_seq());
        out.set("session_autosave_count", recovery_journal_.autosave_count());
        return out;
    }

    auto st = editor::RecoveryJournal::inspect(opts);
    if (!st) {
        return std::unexpected(st.error());
    }

    JsonValue out = editor::RecoveryJournal::status_to_json(*st);
    out.set("ok", true);
    out.set("session_journal_attached", self_attached);
    if (self_attached) {
        out.set("session_wal_last_seq", recovery_journal_.last_seq());
        out.set("session_autosave_count", recovery_journal_.autosave_count());
    }
    return out;
}

Result<JsonValue> AuthoringSession::tool_editor_recover(const JsonValue& args) {
    std::string action = "apply";
    std::string scene_str;
    std::string rec_dir_str;
    bool save_explicit = false;
    bool save_disk = false;
    bool force = false;

    if (const auto* av = args.find("action")) {
        if (!try_get_str(av, action)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'action' (expected string)"));
        }
    }
    if (const auto* sv = args.find("scene_path")) {
        if (!try_get_str(sv, scene_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'scene_path' (expected string)"));
        }
    }
    if (const auto* rv = args.find("recovery_dir")) {
        if (!try_get_str(rv, rec_dir_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'recovery_dir' (expected string)"));
        }
    }
    if (const auto* sav = args.find("save")) {
        if (!try_get_bool(sav, save_disk)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'save' (expected boolean)"));
        }
        save_explicit = true;
    }
    if (const auto* fv = args.find("force")) {
        if (!try_get_bool(fv, force)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'force' (expected boolean)"));
        }
    }

    if (action != "apply" && action != "merge" && action != "discard" && action != "status") {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Invalid 'action' (expected 'apply', 'merge', 'discard', or 'status'): " + action));
    }

    if (action == "status") {
        return tool_editor_journal_status(args);
    }

    const std::filesystem::path target_scene = scene_str.empty()
        ? scene_path_
        : std::filesystem::path(scene_str);
    if (target_scene.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "editor.recover requires 'scene_path' or an active loaded scene"));
    }

    const bool is_active_scene = !scene_path_.empty() &&
                                 (scene_str.empty() || paths_match_scene_target(target_scene, scene_path_));
    if (!save_explicit) {
        save_disk = !is_active_scene;
    }

    editor::RecoveryJournalOptions opts{};
    opts.scene_path = target_scene;
    opts.recovery_dir = !rec_dir_str.empty()
        ? std::filesystem::path(rec_dir_str)
        : (is_active_scene ? recovery_dir_ : std::filesystem::path{});

    if (action == "discard") {
        if (is_active_scene && recovery_journal_.is_open()) {
            if (auto st = recovery_journal_.discard_pending_and_start_fresh(
                    doc_, base_revision_, disk_base_state_ == SessionDiskBaseState::Absent); !st) {
                return std::unexpected(st.error());
            }
            pending_recovery_plan_.reset();
        } else {
            if (auto st = editor::RecoveryJournal::discard(opts); !st) {
                return std::unexpected(st.error());
            }
        }
        JsonValue out = JsonValue::make_object();
        out.set("ok", true);
        out.set("action", "discard");
        out.set("discarded", true);
        out.set("scene_path", target_scene.string());
        out.set("recovery_dir", editor::RecoveryJournal::resolve_recovery_dir(opts).string());
        return out;
    }

    if (!is_active_scene) {
        editor::RecoveryApplyMode mode = editor::RecoveryApplyMode::Strict;
        if (action == "merge") {
            mode = force ? editor::RecoveryApplyMode::ForceMerge : editor::RecoveryApplyMode::Merge;
        } else if (force) {
            mode = editor::RecoveryApplyMode::ForceLocal;
        }
        auto apply_res = editor::RecoveryJournal::recover_to_disk(opts, mode, lock_options_);
        if (!apply_res) {
            return std::unexpected(apply_res.error());
        }
        JsonValue out = editor::RecoveryJournal::status_to_json(apply_res->status);
        out.set("ok", true);
        out.set("action", action);
        out.set("applied", true);
        out.set("merged", apply_res->merged);
        out.set("saved", apply_res->wrote_disk);
        out.set("revision", apply_res->new_revision.token);
        out.set("undo_count", apply_res->restored_undo_depth);
        out.set("redo_count", apply_res->restored_redo_depth);
        return out;
    }

    if (play_.active) {
        return std::unexpected(make_error(
            ErrorCode::EditorError,
            "Cannot recover active scene while in Play mode; stop Play mode first"));
    }

    editor::RecoveryPlan plan{};
    if (pending_recovery_plan_.has_value()) {
        // Refresh cached plan against current canonical disk state so external edits made
        // between init() and editor.recover are always detected!
        editor::RecoveryJournal::refresh_plan_against_disk(*pending_recovery_plan_);
        plan = *pending_recovery_plan_;
    } else {
        auto plan_res = editor::RecoveryJournal::build_recovery_plan(opts);
        if (!plan_res) {
            return std::unexpected(plan_res.error());
        }
        plan = std::move(*plan_res);
    }

    if (plan.status.live_peer_active) {
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            "Cannot recover scene while a live peer session holds the recovery lock"));
    }
    if (!plan.status.recovery_available || !plan.has_recovered_doc) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "No pending crash recovery found for scene: " + target_scene.string()));
    }

    scene::SceneDocument target_doc{};
    bool used_merge = false;
    if (plan.status.external_revision_changed) {
        if (action == "apply" && !force) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Canonical scene changed externally (base={}, disk={}); use action='merge' or force=true",
                            plan.status.base_revision, plan.status.disk_revision)));
        }
        if (action == "merge") {
            if (!plan.has_merged_doc) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    "Cannot 3-way merge recovery: missing base or canonical disk document"));
            }
            if (!plan.status.merge_clean && !force) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    std::format("3-way recovery merge has {} overlapping conflict(s)",
                                plan.status.merge_conflicts.size())));
            }
            target_doc = plan.merged_doc;
            used_merge = true;
        } else {
            target_doc = plan.recovered_doc;
        }
    } else {
        target_doc = plan.recovered_doc;
    }

    if (auto vst = scene::validate_scene(target_doc); !vst) {
        return std::unexpected(vst.error());
    }

    // Dry-stage candidate BEFORE touching disk or live session so validation/asset failures are 100% atomic!
    {
        auto probe = scene::StagedScene::stage_document(
            target_doc, edit_assets_, resolve_base_dir(), edit_verify_external_deps_);
        if (!probe) {
            return std::unexpected(probe.error());
        }
        probe->rollback();
    }

    // If save_disk == true, perform atomic CAS write to canonical disk FIRST before mutating
    // live session state, base_doc_, or undo_stack_ (zero partial state on CAS conflict!).
    scene::SceneRevision saved_rev{};
    bool did_save = false;
    if (save_disk) {
        if (auto pst = verify_scene_target_parent_exists(target_scene); !pst) {
            return std::unexpected(pst.error());
        }
        scene::SceneWriteCondition cond = scene::SceneWriteCondition::force_replace();
        if (!force) {
            if (plan.status.base_absent && plan.status.disk_revision.empty()) {
                cond = scene::SceneWriteCondition::must_be_absent();
            } else if (!plan.status.disk_revision.empty() && plan.status.disk_revision != "<unparseable>") {
                cond = scene::SceneWriteCondition::expected(plan.status.disk_revision);
            }
        }
        if (auto sst = scene::save_stscene_atomic(
                target_scene, target_doc, cond, &saved_rev, nullptr, lock_options_); !sst) {
            return std::unexpected(sst.error());
        }
        did_save = true;
    }

    if (auto st = rebuild_edit_world_from_doc(target_doc, edit_verify_external_deps_); !st) {
        return std::unexpected(st.error());
    }

    if (used_merge) {
        if (plan.has_disk_doc) {
            base_doc_ = plan.disk_doc;
            base_revision_ = scene::compute_scene_revision(plan.disk_doc);
            has_base_doc_ = true;
            disk_base_state_ = SessionDiskBaseState::KnownRevision;
        }
        std::vector<std::unique_ptr<editor::IEditorCommand>> ucmds;
        if (plan.has_disk_doc) {
            ucmds.push_back(std::make_unique<editor::SceneSnapshotCommand>(
                plan.disk_doc, target_doc, "Merged Crash Recovery"));
        }
        undo_stack_.restore_stacks(std::move(ucmds), {});
    } else {
        plan.populate_undo_stack(undo_stack_);
    }

    if (did_save) {
        scene_path_ = target_scene;
        base_doc_ = doc_;
        base_revision_ = saved_rev;
        has_base_doc_ = true;
        disk_base_state_ = SessionDiskBaseState::KnownRevision;
        if (recovery_journal_.is_open()) {
            (void)recovery_journal_.record_save_checkpoint(doc_, saved_rev);
        } else {
            (void)editor::RecoveryJournal::discard(opts);
        }
    } else if (recovery_journal_.is_open()) {
        if (used_merge) {
            std::vector<editor::RecoveredUndoEntry> adopted_undo;
            if (plan.has_disk_doc) {
                adopted_undo.push_back(editor::RecoveredUndoEntry{
                    "Merged Crash Recovery", plan.disk_doc, target_doc, {}, {}, 0u
                });
            }
            const scene::SceneDocument adopt_base = plan.has_disk_doc ? plan.disk_doc : target_doc;
            const scene::SceneRevision adopt_rev = scene::compute_scene_revision(adopt_base);
            (void)recovery_journal_.adopt_recovered_state(
                doc_, adopt_base, adopt_rev, false, adopted_undo, {}, {});
        } else {
            const scene::SceneDocument adopt_base = plan.has_base_doc ? plan.base_doc : base_doc_;
            scene::SceneRevision adopt_rev = base_revision_;
            bool adopt_absent = (disk_base_state_ == SessionDiskBaseState::Absent);
            if (plan.status.external_revision_changed) {
                adopt_absent = plan.status.base_absent;
                if (plan.has_base_doc) {
                    adopt_rev = scene::compute_scene_revision(plan.base_doc);
                } else if (!plan.status.base_revision.empty()) {
                    if (auto prev = scene::parse_scene_revision(plan.status.base_revision)) {
                        adopt_rev = *prev;
                    }
                }
            }
            (void)recovery_journal_.adopt_recovered_state(
                doc_, adopt_base, adopt_rev, adopt_absent, plan.undo_entries, plan.redo_entries, {});
        }
    }
    pending_recovery_plan_.reset();

    JsonValue out = editor::RecoveryJournal::status_to_json(plan.status);
    out.set("ok", true);
    out.set("action", action);
    out.set("applied", true);
    out.set("merged", used_merge);
    out.set("saved", did_save);
    out.set("revision", scene::compute_scene_revision(doc_).token);
    out.set("undo_count", static_cast<uint64_t>(undo_stack_.undo_count()));
    out.set("redo_count", static_cast<uint64_t>(undo_stack_.redo_count()));
    out.set("can_undo", undo_stack_.can_undo());
    out.set("can_redo", undo_stack_.can_redo());
    out.set("undo_label", undo_stack_.undo_label());
    out.set("redo_label", undo_stack_.redo_label());
    return out;
}

// ============================================================================
// Tool 33 & 34: vfx.inspect & vfx.edit (Rank 18 P2)
// ============================================================================

Result<JsonValue> AuthoringSession::tool_vfx_inspect(const JsonValue& args) {
    std::string path_str;
    std::string inline_src;
    uint32_t sim_ticks = 0u;
    float dt_sec = 1.0f / 60.0f;
    bool has_ground_y = false;
    float ground_y = 0.0f;
    bool include_asset = true;

    if (const auto* v = args.find("path")) {
        if (!try_get_str(v, path_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.inspect 'path' must be a string"));
        }
    }
    if (const auto* v = args.find("source")) {
        if (!try_get_str(v, inline_src)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.inspect 'source' must be a string"));
        }
    }
    if (const auto* v = args.find("simulate_ticks")) {
        if (!try_get_u32(v, sim_ticks) || sim_ticks > particles::kMaxVfxSimTicksPerCall) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.inspect 'simulate_ticks' must be in [0, 10000]"));
        }
    }
    if (const auto* v = args.find("dt")) {
        if (!try_get_f32(v, dt_sec) || dt_sec <= 0.0f || dt_sec > 1.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.inspect 'dt' must be in (0, 1]"));
        }
    }
    if (const auto* v = args.find("ground_y")) {
        if (!try_get_f32(v, ground_y) || std::abs(ground_y) > 1.0e5f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.inspect 'ground_y' out of range"));
        }
        has_ground_y = true;
    }
    if (const auto* v = args.find("include_asset")) {
        if (!try_get_bool(v, include_asset)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.inspect 'include_asset' must be boolean"));
        }
    }

    Result<particles::VfxAsset> loaded = std::unexpected(make_error(
        ErrorCode::InvalidArgument, "vfx.inspect requires 'path' or 'source'"));
    if (!inline_src.empty()) {
        loaded = particles::parse_stvfx_json(inline_src);
    } else if (!path_str.empty()) {
        const std::filesystem::path raw(path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        loaded = particles::load_stvfx_file(full);
    }
    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    particles::VfxAsset asset = std::move(*loaded);
    if (has_ground_y) {
        for (auto& s : asset.stages) {
            if (s.collision.collide_ground_plane) {
                s.collision.ground_plane_y = ground_y;
            }
        }
    }

    const std::vector<std::string> deps = particles::collect_vfx_asset_dependencies(asset);
    particles::VfxGraphInstance graph;
    if (auto st = graph.init(asset); !st) {
        return std::unexpected(st.error());
    }
    graph.set_origin(Vec3(0.0f, 1.5f, 0.0f));
    for (uint32_t t = 0u; t < sim_ticks; ++t) {
        graph.step(dt_sec);
    }
    const auto st = graph.stats();
    const uint64_t hash = graph.compute_state_hash();
    graph.clear();

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("name", asset.name);
    out.set("schema_version", asset.schema_version);
    out.set("stage_count", st.stage_count);
    out.set("simulated_ticks", sim_ticks);
    out.set("total_alive", st.total_alive);
    out.set("billboard_alive", st.billboard_alive);
    out.set("mesh_alive", st.mesh_alive);
    out.set("active_ribbons", st.active_ribbons);
    out.set("ribbon_verts", st.ribbon_verts);
    out.set("total_spawned", st.total_spawned);
    out.set("collision_events", st.collision_events);
    out.set("sub_emitter_events", st.sub_emitter_events);
    out.set("state_hash", std::format("0x{:016x}", hash));
    JsonValue dep_arr = JsonValue::make_array();
    for (const std::string& d : deps) dep_arr.array_val.push_back(JsonValue(d));
    out.set("dependencies", std::move(dep_arr));
    JsonValue stages_arr = JsonValue::make_array();
    for (const auto& s : asset.stages) {
        JsonValue sj = JsonValue::make_object();
        sj.set("name", s.name);
        sj.set("render_mode", std::string(particles::vfx_render_mode_to_string(s.render_mode)));
        sj.set("shape", std::string(particles::vfx_shape_to_string(s.shape)));
        sj.set("max_particles", s.max_particles);
        sj.set("spawn_rate", static_cast<double>(s.spawn_rate));
        sj.set("curl_strength", static_cast<double>(s.force_field.curl_strength));
        sj.set("soft_fade_dist", static_cast<double>(s.soft_fade_dist));
        sj.set("collision_enabled", s.collision.enabled);
        stages_arr.array_val.push_back(std::move(sj));
    }
    out.set("stages", std::move(stages_arr));
    if (include_asset) {
        auto parsed_doc = scene::parse_json(particles::serialize_stvfx_json(asset, false));
        if (parsed_doc) {
            out.set("asset", std::move(*parsed_doc));
        }
    }
    return out;
}

Result<JsonValue> AuthoringSession::tool_vfx_edit(const JsonValue& args) {
    const JsonValue* ops = args.find("ops");
    if (!ops || !ops->is_array() || ops->array_val.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "vfx.edit requires non-empty 'ops' array"));
    }

    std::string path_str;
    std::string inline_src;
    bool create_if_missing = false;
    bool has_save = false;
    bool save_disk = true;

    if (const auto* v = args.find("path")) {
        if (!try_get_str(v, path_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.edit 'path' must be a string"));
        }
    }
    if (const auto* v = args.find("source")) {
        if (!try_get_str(v, inline_src)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.edit 'source' must be a string"));
        }
    }
    if (const auto* v = args.find("create_if_missing")) {
        if (!try_get_bool(v, create_if_missing)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.edit 'create_if_missing' must be boolean"));
        }
    }
    if (const auto* v = args.find("save")) {
        if (!try_get_bool(v, save_disk)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.edit 'save' must be boolean"));
        }
        has_save = true;
    }

    std::filesystem::path resolved_path;
    if (!path_str.empty()) {
        const std::filesystem::path raw(path_str);
        resolved_path = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
    }

    particles::VfxAsset working{};
    if (!inline_src.empty()) {
        auto parsed = particles::parse_stvfx_json(inline_src);
        if (!parsed) return std::unexpected(parsed.error());
        working = std::move(*parsed);
    } else if (!resolved_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(resolved_path, ec) && !ec) {
            auto parsed = particles::load_stvfx_file(resolved_path);
            if (!parsed) return std::unexpected(parsed.error());
            working = std::move(*parsed);
        } else if (create_if_missing) {
            particles::VfxEmitterStage def_stage{};
            def_stage.name = "main";
            working.stages.push_back(std::move(def_stage));
        } else {
            return std::unexpected(make_error(
                ErrorCode::NotFound, "vfx.edit target file does not exist: " + resolved_path.string()));
        }
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "vfx.edit requires 'path' or 'source'"));
    }

    auto find_stage = [&](std::string_view name) -> particles::VfxEmitterStage* {
        for (auto& s : working.stages) {
            if (s.name == name) return &s;
        }
        return nullptr;
    };

    for (const JsonValue& op : ops->array_val) {
        if (!op.is_object()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.edit op must be an object"));
        }
        std::string kind;
        if (!try_get_str(op.find("op"), kind)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "vfx.edit op missing string 'op'"));
        }
        if (kind == "set_meta") {
            if (const auto* v = op.find("name")) { if (!try_get_str(v, working.name)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid set_meta.name")); }
            if (const auto* v = op.find("seed")) { if (!try_get_u32(v, working.seed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid set_meta.seed")); }
            if (const auto* v = op.find("looping")) { if (!try_get_bool(v, working.looping)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid set_meta.looping")); }
            if (const auto* v = op.find("max_total_particles")) { if (!try_get_u32(v, working.max_total_particles)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid set_meta.max_total_particles")); }
            if (const auto* v = op.find("max_sub_emitter_depth")) { if (!try_get_u32(v, working.max_sub_emitter_depth)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid set_meta.max_sub_emitter_depth")); }
        } else if (kind == "upsert_stage") {
            const JsonValue* sj = op.find("stage");
            if (!sj || !sj->is_object()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "upsert_stage requires object 'stage'"));
            }
            // Validate stage schema/ranges/types by splicing it into a copy of `working`
            // so cross-stage `sub_emitters` targeting other stages in `working` succeed,
            // while still rejecting unknown/duplicate keys, overflows, and cycles atomically!
            auto base_json = scene::parse_json(particles::serialize_stvfx_json(working, false));
            if (!base_json) {
                return std::unexpected(make_error(ErrorCode::Internal, "Failed serializing working .stvfx state"));
            }
            auto* stages_arr = base_json->find("stages");
            if (!stages_arr || !stages_arr->is_array()) {
                return std::unexpected(make_error(ErrorCode::Internal, "Working .stvfx missing stages array"));
            }
            const auto* name_v = sj->find("name");
            std::string target_name;
            if (!try_get_str(name_v, target_name) || target_name.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "upsert_stage requires non-empty string 'stage.name'"));
            }
            bool replaced = false;
            for (JsonValue& elem : stages_arr->array_val) {
                if (const auto* en = elem.find("name"); en && en->is_string() && en->string_val == target_name) {
                    elem = *sj;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                stages_arr->array_val.push_back(*sj);
            }
            auto parsed = particles::parse_stvfx_json(scene::dump_json(*base_json, 0));
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            working = std::move(*parsed);
        } else if (kind == "remove_stage") {
            std::string sname;
            if (!try_get_str(op.find("name"), sname)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "remove_stage requires string 'name'"));
            }
            auto it = std::remove_if(working.stages.begin(), working.stages.end(),
                                     [&](const auto& s) { return s.name == sname; });
            if (it == working.stages.end()) {
                return std::unexpected(make_error(ErrorCode::NotFound, "remove_stage unknown stage: " + sname));
            }
            working.stages.erase(it, working.stages.end());
        } else if (kind == "set_stage_field") {
            std::string sname, field;
            if (!try_get_str(op.find("stage"), sname) || !try_get_str(op.find("field"), field)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "set_stage_field requires 'stage' and 'field'"));
            }
            auto* s = find_stage(sname);
            if (!s) return std::unexpected(make_error(ErrorCode::NotFound, "Unknown stage: " + sname));
            const JsonValue* val = op.find("value");
            if (!val) return std::unexpected(make_error(ErrorCode::InvalidArgument, "set_stage_field missing 'value'"));
            if (field == "enabled") { if (!try_get_bool(val, s->enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid bool")); }
            else if (field == "spawn_rate") { if (!try_get_f32(val, s->spawn_rate)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "max_particles") { if (!try_get_u32(val, s->max_particles)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid u32")); }
            else if (field == "soft_fade_dist") { if (!try_get_f32(val, s->soft_fade_dist)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "curl_strength") { if (!try_get_f32(val, s->force_field.curl_strength)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "curl_frequency") { if (!try_get_f32(val, s->force_field.curl_frequency)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "curl_speed") { if (!try_get_f32(val, s->force_field.curl_speed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "gravity_scale") { if (!try_get_f32(val, s->force_field.gravity_scale)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "drag") { if (!try_get_f32(val, s->force_field.drag)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "vortex_strength") { if (!try_get_f32(val, s->force_field.vortex_strength)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "attractor_strength") { if (!try_get_f32(val, s->force_field.attractor_strength)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "collision_enabled") { if (!try_get_bool(val, s->collision.enabled)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid bool")); }
            else if (field == "ground_plane_y") { if (!try_get_f32(val, s->collision.ground_plane_y)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "bounce_restitution") { if (!try_get_f32(val, s->collision.bounce_restitution)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "friction") { if (!try_get_f32(val, s->collision.friction)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "kill_on_collision") { if (!try_get_bool(val, s->collision.kill_on_collision)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid bool")); }
            else if (field == "uv_scroll_speed") { if (!try_get_f32(val, s->ribbon.uv_scroll_speed)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float")); }
            else if (field == "texture_uri") { if (!try_get_str(val, s->texture_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid string")); }
            else if (field == "mesh_uri") { if (!try_get_str(val, s->mesh.mesh_uri)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid string")); }
            else if (field == "wind") {
                Float3 w{};
                if (!try_get_float3(val, w)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid float3"));
                s->force_field.wind = w;
            } else {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown set_stage_field field: " + field));
            }
        } else if (kind == "add_burst") {
            std::string sname;
            float t = 0.0f;
            uint32_t cnt = 0u;
            if (!try_get_str(op.find("stage"), sname) ||
                !try_get_f32(op.find("time_sec"), t) ||
                !try_get_u32(op.find("count"), cnt)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "add_burst requires 'stage', 'time_sec', 'count'"));
            }
            auto* s = find_stage(sname);
            if (!s) return std::unexpected(make_error(ErrorCode::NotFound, "Unknown stage: " + sname));
            s->bursts.push_back(particles::VfxBurstEvent{t, cnt});
        } else if (kind == "clear_bursts") {
            std::string sname;
            if (!try_get_str(op.find("stage"), sname)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "clear_bursts requires 'stage'"));
            }
            auto* s = find_stage(sname);
            if (!s) return std::unexpected(make_error(ErrorCode::NotFound, "Unknown stage: " + sname));
            s->bursts.clear();
        } else if (kind == "replace_asset") {
            std::string src_txt;
            if (const auto* av = op.find("asset"); av && av->is_object()) {
                src_txt = scene::dump_json(*av, 0);
            } else if (!try_get_str(op.find("source"), src_txt)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "replace_asset requires 'asset' object or 'source' string"));
            }
            auto parsed = particles::parse_stvfx_json(src_txt);
            if (!parsed) return std::unexpected(parsed.error());
            working = std::move(*parsed);
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown vfx.edit op '" + kind + "'"));
        }
    }

    // Strict full validation (cycles, dangling targets, caps, ranges) BEFORE touching disk!
    if (auto st = particles::validate_vfx_asset(working); !st) {
        return std::unexpected(st.error());
    }

    const bool do_save = !resolved_path.empty() && (has_save ? save_disk : true);
    if (do_save) {
        if (auto st = particles::save_stvfx_atomic(resolved_path, working); !st) {
            return std::unexpected(st.error());
        }
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("saved", do_save);
    out.set("name", working.name);
    out.set("stage_count", static_cast<uint64_t>(working.stages.size()));
    if (!resolved_path.empty()) out.set("path", resolved_path.string());
    if (auto parsed_doc = scene::parse_json(particles::serialize_stvfx_json(working, false))) {
        out.set("asset", std::move(*parsed_doc));
    }
    return out;
}

// ============================================================================
// Tools 35..39: AI-Assisted Gameplay Debugging (`debug.*`, P2 Rank 19)
// ============================================================================

namespace {

[[nodiscard]] Status validate_mcp_debug_path(std::string_view path_str, std::string_view param_name) {
    if (path_str.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("'{}' must be a non-empty path string", param_name)));
    }
    for (unsigned char c : path_str) {
        if (c < 0x20u || c == 0x7Fu) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("'{}' contains disallowed control characters", param_name)));
        }
    }
#if !defined(_WIN32)
    if (path_str.find('\\') != std::string_view::npos || path_str.find(':') != std::string_view::npos) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("'{}' forbids '\\' and ':' characters", param_name)));
    }
#else
    if (path_str.starts_with("\\\\") || path_str.starts_with("//")) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("'{}' forbids UNC paths", param_name)));
    }
    const size_t first_colon = path_str.find(':');
    if (first_colon != std::string_view::npos) {
        const bool valid_drive = (first_colon == 1u) &&
            std::isalpha(static_cast<unsigned char>(path_str[0])) &&
            path_str.size() >= 3u && (path_str[2] == '\\' || path_str[2] == '/');
        if (!valid_drive || path_str.find(':', first_colon + 1u) != std::string_view::npos) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("'{}' has invalid drive/colon syntax", param_name)));
        }
    }
#endif
    size_t pos = 0u;
    while (pos < path_str.size()) {
        const size_t sep = path_str.find_first_of("/\\", pos);
        const std::string_view seg = (sep == std::string_view::npos)
            ? path_str.substr(pos)
            : path_str.substr(pos, sep - pos);
        if (seg == "..") {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("'{}' forbids path traversal ('..')", param_name)));
        }
        if (sep == std::string_view::npos) break;
        pos = sep + 1u;
    }
    return {};
}

[[nodiscard]] Status parse_opt_debug_json_arg(const JsonValue& args,
                                              std::string_view key,
                                              std::string_view tool_name,
                                              std::string& out_val,
                                              bool& out_present) {
    out_present = false;
    if (const auto* v = args.find(key)) {
        if (!try_get_str(v, out_val) || out_val.empty()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("{} '{}' must be a non-empty string", tool_name, key)));
        }
        out_present = true;
    }
    return {};
}

[[nodiscard]] Status parse_opt_debug_path_arg(const JsonValue& args,
                                              std::string_view key,
                                              std::string_view tool_name,
                                              std::string& out_val,
                                              bool& out_present) {
    out_present = false;
    if (const auto* v = args.find(key)) {
        if (!try_get_str(v, out_val)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("{} '{}' must be a string", tool_name, key)));
        }
        if (auto st = validate_mcp_debug_path(out_val, key); !st) return st;
        out_present = true;
    }
    return {};
}

} // namespace

Result<JsonValue> AuthoringSession::tool_debug_trace_entity(const JsonValue& args) {
    std::string entity_name;
    if (!try_get_str(args.find("entity"), entity_name) || entity_name.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.trace_entity requires non-empty string 'entity'"));
    }

    std::string trace_path_str;
    std::string trace_json_str;
    bool has_trace_path = false;
    bool has_trace_json = false;
    if (auto st = parse_opt_debug_path_arg(args, "trace_path", "debug.trace_entity", trace_path_str, has_trace_path); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_debug_json_arg(args, "trace_json", "debug.trace_entity", trace_json_str, has_trace_json); !st) {
        return std::unexpected(st.error());
    }
    if (has_trace_path && has_trace_json) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.trace_entity accepts only one of 'trace_path' or 'trace_json'"));
    }

    runtime::EntityTraceQuery q{};
    q.entity_name = entity_name;
    if (const auto* v = args.find("category")) {
        std::string cat_str;
        if (!try_get_str(v, cat_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.trace_entity 'category' must be string"));
        }
        auto cat = runtime::parse_gameplay_event_category(cat_str);
        if (!cat.has_value()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Unknown gameplay event category: '" + cat_str + "'"));
        }
        q.category = *cat;
    }
    if (const auto* v = args.find("from_tick")) {
        uint64_t t = 0ULL;
        if (!try_get_u64(v, t)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.trace_entity 'from_tick' must be uint64"));
        }
        q.from_tick = t;
    }
    if (const auto* v = args.find("to_tick")) {
        uint64_t t = 0ULL;
        if (!try_get_u64(v, t)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.trace_entity 'to_tick' must be uint64"));
        }
        q.to_tick = t;
    }
    if (q.from_tick.has_value() && q.to_tick.has_value() && *q.from_tick > *q.to_tick) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.trace_entity 'from_tick' must be <= 'to_tick'"));
    }
    if (const auto* v = args.find("max_results")) {
        uint32_t mr = 0u;
        if (!try_get_u32(v, mr) || mr == 0u || mr > 4096u) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "debug.trace_entity 'max_results' must be in [1, 4096]"));
        }
        q.max_results = mr;
    }

    runtime::GameplayTrace trace{};
    if (!trace_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(trace_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        trace = std::move(*parsed);
    } else if (!trace_path_str.empty()) {
        const std::filesystem::path raw(trace_path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        auto loaded = runtime::load_gameplay_trace_file(full);
        if (!loaded) return std::unexpected(loaded.error());
        trace = std::move(*loaded);
    } else if (play_.active && play_.session.is_gameplay_debugger_enabled()) {
        trace = play_.session.export_gameplay_trace();
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "debug.trace_entity requires 'trace_path', 'trace_json', or active Play mode with enable_gameplay_debugger=true"));
    }

    auto res = runtime::query_entity_trace(trace, q);
    if (!res) return std::unexpected(res.error());
    return runtime::entity_trace_result_to_json(*res);
}

Result<JsonValue> AuthoringSession::tool_debug_timeline_query(const JsonValue& args) {
    std::string trace_path_str;
    std::string trace_json_str;
    bool has_trace_path = false;
    bool has_trace_json = false;
    if (auto st = parse_opt_debug_path_arg(args, "trace_path", "debug.timeline_query", trace_path_str, has_trace_path); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = parse_opt_debug_json_arg(args, "trace_json", "debug.timeline_query", trace_json_str, has_trace_json); !st) {
        return std::unexpected(st.error());
    }
    if (has_trace_path && has_trace_json) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.timeline_query accepts only one of 'trace_path' or 'trace_json'"));
    }

    runtime::TimelineQuery q{};
    if (const auto* v = args.find("entity")) {
        if (!try_get_str(v, q.entity_name)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'entity' must be string"));
        }
    }
    if (const auto* v = args.find("category")) {
        std::string cat_str;
        if (!try_get_str(v, cat_str)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'category' must be string"));
        }
        auto cat = runtime::parse_gameplay_event_category(cat_str);
        if (!cat.has_value()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Unknown gameplay event category: '" + cat_str + "'"));
        }
        q.category = *cat;
    }
    if (const auto* v = args.find("state_tag_contains")) {
        if (!try_get_str(v, q.state_tag_contains)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'state_tag_contains' must be string"));
        }
    }
    if (const auto* v = args.find("from_tick")) {
        uint64_t t = 0ULL;
        if (!try_get_u64(v, t)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'from_tick' must be uint64"));
        }
        q.from_tick = t;
    }
    if (const auto* v = args.find("to_tick")) {
        uint64_t t = 0ULL;
        if (!try_get_u64(v, t)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'to_tick' must be uint64"));
        }
        q.to_tick = t;
    }
    if (q.from_tick.has_value() && q.to_tick.has_value() && *q.from_tick > *q.to_tick) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'from_tick' must be <= 'to_tick'"));
    }
    if (const auto* v = args.find("max_results")) {
        uint32_t mr = 0u;
        if (!try_get_u32(v, mr) || mr == 0u || mr > 4096u) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "debug.timeline_query 'max_results' must be in [1, 4096]"));
        }
        q.max_results = mr;
    }
    if (const auto* v = args.find("include_checkpoints")) {
        if (!try_get_bool(v, q.include_checkpoints)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.timeline_query 'include_checkpoints' must be boolean"));
        }
    }

    runtime::GameplayTrace trace{};
    if (!trace_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(trace_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        trace = std::move(*parsed);
    } else if (!trace_path_str.empty()) {
        const std::filesystem::path raw(trace_path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        auto loaded = runtime::load_gameplay_trace_file(full);
        if (!loaded) return std::unexpected(loaded.error());
        trace = std::move(*loaded);
    } else if (play_.active && play_.session.is_gameplay_debugger_enabled()) {
        trace = play_.session.export_gameplay_trace();
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "debug.timeline_query requires 'trace_path', 'trace_json', or active Play mode with enable_gameplay_debugger=true"));
    }

    auto res = runtime::query_timeline(trace, q);
    if (!res) return std::unexpected(res.error());
    return runtime::timeline_query_result_to_json(*res);
}

Result<JsonValue> AuthoringSession::tool_debug_state_diff(const JsonValue& args) {
    std::string exp_path_str, exp_json_str, act_path_str, act_json_str;
    bool has_exp_path = false, has_exp_json = false, has_act_path = false, has_act_json = false;
    if (auto st = parse_opt_debug_path_arg(args, "expected_trace_path", "debug.state_diff", exp_path_str, has_exp_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_json_arg(args, "expected_trace_json", "debug.state_diff", exp_json_str, has_exp_json); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_path_arg(args, "actual_trace_path", "debug.state_diff", act_path_str, has_act_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_json_arg(args, "actual_trace_json", "debug.state_diff", act_json_str, has_act_json); !st) return std::unexpected(st.error());
    if ((has_exp_path && has_exp_json) || (has_act_path && has_act_json)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.state_diff accepts path or json per side, not both"));
    }

    runtime::TraceDiffOptions opts{};
    if (const auto* v = args.find("pos_epsilon_m")) {
        if (!try_get_f64(v, opts.pos_epsilon_m) || opts.pos_epsilon_m < 0.0 || opts.pos_epsilon_m > 1000.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.state_diff 'pos_epsilon_m' must be in [0, 1000]"));
        }
    }
    if (const auto* v = args.find("vel_epsilon_mps")) {
        if (!try_get_f32(v, opts.vel_epsilon_mps) || opts.vel_epsilon_mps < 0.0f || opts.vel_epsilon_mps > 1000.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.state_diff 'vel_epsilon_mps' must be in [0, 1000]"));
        }
    }
    if (const auto* v = args.find("context_window_ticks")) {
        uint32_t w = 0u;
        if (!try_get_u32(v, w) || w > 1000u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.state_diff 'context_window_ticks' must be in [0, 1000]"));
        }
        opts.context_window_ticks = static_cast<uint64_t>(w);
    }
    if (const auto* v = args.find("max_deltas")) {
        if (!try_get_u32(v, opts.max_deltas) || opts.max_deltas == 0u || opts.max_deltas > 2048u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.state_diff 'max_deltas' must be in [1, 2048]"));
        }
    }

    runtime::GameplayTrace expected{};
    if (!exp_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(exp_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        expected = std::move(*parsed);
    } else if (!exp_path_str.empty()) {
        const std::filesystem::path raw(exp_path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        auto loaded = runtime::load_gameplay_trace_file(full);
        if (!loaded) return std::unexpected(loaded.error());
        expected = std::move(*loaded);
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.state_diff requires 'expected_trace_path' or 'expected_trace_json'"));
    }

    runtime::GameplayTrace actual{};
    if (!act_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(act_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        actual = std::move(*parsed);
    } else if (!act_path_str.empty()) {
        const std::filesystem::path raw(act_path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        auto loaded = runtime::load_gameplay_trace_file(full);
        if (!loaded) return std::unexpected(loaded.error());
        actual = std::move(*loaded);
    } else if (play_.active && play_.session.is_gameplay_debugger_enabled()) {
        actual = play_.session.export_gameplay_trace();
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "debug.state_diff requires 'actual_trace_path', 'actual_trace_json', or active Play mode with enable_gameplay_debugger=true"));
    }

    const runtime::TraceDivergenceDiff diff = runtime::diff_gameplay_traces(expected, actual, opts);
    return runtime::trace_divergence_diff_to_json(diff);
}

Result<JsonValue> AuthoringSession::tool_debug_why_failed(const JsonValue& args) {
    std::string act_path_str, act_json_str, exp_path_str, exp_json_str;
    bool has_act_path = false, has_act_json = false, has_exp_path = false, has_exp_json = false;
    if (auto st = parse_opt_debug_path_arg(args, "actual_trace_path", "debug.why_failed", act_path_str, has_act_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_json_arg(args, "actual_trace_json", "debug.why_failed", act_json_str, has_act_json); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_path_arg(args, "expected_trace_path", "debug.why_failed", exp_path_str, has_exp_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_json_arg(args, "expected_trace_json", "debug.why_failed", exp_json_str, has_exp_json); !st) return std::unexpected(st.error());
    if ((has_act_path && has_act_json) || (has_exp_path && has_exp_json)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.why_failed accepts path or json per side, not both"));
    }

    runtime::WhyFailedQuery q{};
    if (const auto* v = args.find("target_entity")) {
        if (!try_get_str(v, q.target_entity)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.why_failed 'target_entity' must be string"));
        }
    }
    if (const auto* v = args.find("failure_tag")) {
        if (!try_get_str(v, q.failure_tag)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.why_failed 'failure_tag' must be string"));
        }
    }
    if (const auto* v = args.find("failure_tick")) {
        uint64_t t = 0ULL;
        if (!try_get_u64(v, t)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.why_failed 'failure_tick' must be uint64"));
        }
        q.failure_tick = t;
    }
    if (const auto* v = args.find("max_hypotheses")) {
        if (!try_get_u32(v, q.max_hypotheses) || q.max_hypotheses == 0u || q.max_hypotheses > 32u) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "debug.why_failed 'max_hypotheses' must be in [1, 32]"));
        }
    }

    runtime::GameplayTrace actual{};
    if (!act_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(act_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        actual = std::move(*parsed);
    } else if (!act_path_str.empty()) {
        const std::filesystem::path raw(act_path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        auto loaded = runtime::load_gameplay_trace_file(full);
        if (!loaded) return std::unexpected(loaded.error());
        actual = std::move(*loaded);
    } else if (play_.active && play_.session.is_gameplay_debugger_enabled()) {
        actual = play_.session.export_gameplay_trace();
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "debug.why_failed requires 'actual_trace_path', 'actual_trace_json', or active Play mode with enable_gameplay_debugger=true"));
    }

    std::optional<runtime::GameplayTrace> expected_opt;
    if (!exp_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(exp_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        expected_opt = std::move(*parsed);
    } else if (!exp_path_str.empty()) {
        const std::filesystem::path raw(exp_path_str);
        const std::filesystem::path full = (raw.is_absolute() || project_dir_.empty())
            ? raw : (project_dir_ / raw);
        auto loaded = runtime::load_gameplay_trace_file(full);
        if (!loaded) return std::unexpected(loaded.error());
        expected_opt = std::move(*loaded);
    }

    const runtime::CausalAnalysisResult analysis = runtime::analyze_why_failed(
        actual, expected_opt ? &(*expected_opt) : nullptr, q);
    return runtime::causal_analysis_to_json(analysis);
}

Result<JsonValue> AuthoringSession::tool_debug_repro_bundle(const JsonValue& args) {
    std::string out_dir_str;
    if (!try_get_str(args.find("out_dir"), out_dir_str) || out_dir_str.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "debug.repro_bundle requires non-empty string 'out_dir'"));
    }
    if (auto st = validate_mcp_debug_path(out_dir_str, "out_dir"); !st) {
        return std::unexpected(st.error());
    }

    std::string bundle_name = "repro_bundle";
    if (const auto* v = args.find("bundle_name")) {
        if (!try_get_str(v, bundle_name) || bundle_name.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.repro_bundle 'bundle_name' must be non-empty string"));
        }
    }

    std::string act_path_str, act_json_str, exp_path_str, exp_json_str, scene_path_str, replay_path_str;
    bool has_act_path = false, has_act_json = false, has_exp_path = false, has_exp_json = false;
    bool has_scene_path = false, has_replay_path = false;
    bool include_active_scene = true;
    if (auto st = parse_opt_debug_path_arg(args, "actual_trace_path", "debug.repro_bundle", act_path_str, has_act_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_json_arg(args, "actual_trace_json", "debug.repro_bundle", act_json_str, has_act_json); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_path_arg(args, "expected_trace_path", "debug.repro_bundle", exp_path_str, has_exp_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_json_arg(args, "expected_trace_json", "debug.repro_bundle", exp_json_str, has_exp_json); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_path_arg(args, "scene_path", "debug.repro_bundle", scene_path_str, has_scene_path); !st) return std::unexpected(st.error());
    if (auto st = parse_opt_debug_path_arg(args, "replay_path", "debug.repro_bundle", replay_path_str, has_replay_path); !st) return std::unexpected(st.error());
    if (const auto* v = args.find("include_active_scene")) {
        if (!try_get_bool(v, include_active_scene)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'include_active_scene'"));
    }
    if ((has_act_path && has_act_json) || (has_exp_path && has_exp_json)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "debug.repro_bundle accepts path or json per side, not both"));
    }

    runtime::WhyFailedQuery q{};
    if (const auto* v = args.find("target_entity")) {
        if (!try_get_str(v, q.target_entity)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'target_entity'"));
    }
    if (const auto* v = args.find("failure_tag")) {
        if (!try_get_str(v, q.failure_tag)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'failure_tag'"));
    }
    if (const auto* v = args.find("failure_tick")) {
        uint64_t t = 0ULL;
        if (!try_get_u64(v, t)) return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid 'failure_tick'"));
        q.failure_tick = t;
    }

    auto resolve_p = [&](const std::string& s) -> std::filesystem::path {
        const std::filesystem::path raw(s);
        return (raw.is_absolute() || project_dir_.empty()) ? raw : (project_dir_ / raw);
    };

    runtime::GameplayTrace actual{};
    if (!act_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(act_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        actual = std::move(*parsed);
    } else if (!act_path_str.empty()) {
        auto loaded = runtime::load_gameplay_trace_file(resolve_p(act_path_str));
        if (!loaded) return std::unexpected(loaded.error());
        actual = std::move(*loaded);
    } else if (play_.active && play_.session.is_gameplay_debugger_enabled()) {
        actual = play_.session.export_gameplay_trace();
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "debug.repro_bundle requires 'actual_trace_path', 'actual_trace_json', or active Play mode with enable_gameplay_debugger=true"));
    }

    std::optional<runtime::GameplayTrace> expected_opt;
    if (!exp_json_str.empty()) {
        auto parsed = runtime::parse_gameplay_trace_json(exp_json_str);
        if (!parsed) return std::unexpected(parsed.error());
        expected_opt = std::move(*parsed);
    } else if (!exp_path_str.empty()) {
        auto loaded = runtime::load_gameplay_trace_file(resolve_p(exp_path_str));
        if (!loaded) return std::unexpected(loaded.error());
        expected_opt = std::move(*loaded);
    }

    runtime::ReproBundleRequest req{};
    req.out_dir = resolve_p(out_dir_str);
    req.bundle_name = bundle_name;
    req.actual_trace = &actual;
    req.expected_trace = expected_opt ? &(*expected_opt) : nullptr;
    req.analysis_query = q;
    if (has_scene_path) {
        req.scene_file_path = resolve_p(scene_path_str);
    } else if (include_active_scene && !doc_.entities.empty()) {
        req.scene_stscene_text = scene::format_stscene(doc_);
    }
    if (has_replay_path) {
        req.replay_file_path = resolve_p(replay_path_str);
    } else if (play_.active && play_.replay_recorder.is_recording()) {
        req.replay_data = play_.replay_recorder.data();
    }

    auto bres = runtime::export_repro_bundle(req);
    if (!bres) return std::unexpected(bres.error());

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("bundle_name", bundle_name);
    out.set("out_dir", req.out_dir.string());
    out.set("manifest_path", bres->manifest_path.string());
    out.set("total_bytes_written", bres->total_bytes_written);
    out.set("actual_final_state_hash", std::format("0x{:016x}", bres->actual_final_state_hash));
    if (bres->first_divergent_tick.has_value()) {
        out.set("first_divergent_tick", *bres->first_divergent_tick);
    } else {
        out.set("first_divergent_tick", JsonValue::make_null());
    }
    out.set("top_root_cause", bres->top_root_cause_summary);
    JsonValue files_arr = JsonValue::make_array();
    for (const std::string& rf : bres->relative_files) {
        files_arr.push_back(rf);
    }
    out.set("relative_files", std::move(files_arr));
    return out;
}

// ============================================================================
// Tools 40-43: Collaborative World Authoring (Rank 20 P2)
//   world.lease_acquire | world.lease_release | world.lease_status | world.layer_commit
// ============================================================================

namespace {

bool has_unsafe_path_traversal_or_ctrl(std::string_view p) noexcept {
    if (p.empty()) return true;
    for (char ch : p) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20u || c == 0x7Fu) return true;
    }
    // Reject UNC network paths (\\server\share or //server/share)
    if (p.size() >= 2u && ((p[0] == '\\' && p[1] == '\\') || (p[0] == '/' && p[1] == '/'))) {
        return true;
    }
    // Reject Windows drive-relative paths (e.g. C:rel) and NTFS Alternate Data Streams (any ':' outside C:/ or C:\)
    for (size_t i = 0u; i < p.size(); ++i) {
        if (p[i] == ':') {
            const bool valid_drive_abs = (i == 1u) &&
                                         std::isalpha(static_cast<unsigned char>(p[0])) &&
                                         (p.size() >= 3u) &&
                                         (p[2] == '/' || p[2] == '\\');
            if (!valid_drive_abs) return true;
        }
    }
    // Split on BOTH '/' and '\\' so backslash traversal (e.g. ..\escape) is rejected on Linux & Windows alike
    size_t start = 0u;
    while (start <= p.size()) {
        size_t end = start;
        while (end < p.size() && p[end] != '/' && p[end] != '\\') {
            ++end;
        }
        const std::string_view seg = p.substr(start, end - start);
        if (seg == "..") return true;
        if (end >= p.size()) break;
        start = end + 1u;
    }
    return false;
}

std::filesystem::path strip_trailing_seps_mcp(const std::filesystem::path& p) {
    std::string s = p.string();
    const size_t min_len = p.root_path().string().size();
    while (s.size() > min_len && s.size() > 1u && (s.back() == '/' || s.back() == '\\')) {
        s.pop_back();
    }
    return std::filesystem::path(s);
}

bool path_has_symlink_component(const std::filesystem::path& base,
                                const std::filesystem::path& target) noexcept {
    std::error_code ec;
    const std::filesystem::path clean_target = strip_trailing_seps_mcp(target);
    const auto tst = std::filesystem::symlink_status(clean_target, ec);
    if (!ec && std::filesystem::is_symlink(tst)) {
        return true;
    }
    if (!base.empty() && !target.is_absolute()) {
        std::filesystem::path cur = strip_trailing_seps_mcp(base);
        for (const auto& part : clean_target) {
            if (part.empty() || part == ".") continue;
            cur /= part;
            const auto st = std::filesystem::symlink_status(cur, ec);
            if (!ec && std::filesystem::is_symlink(st)) {
                return true;
            }
        }
    } else if (!base.empty() && target.is_absolute()) {
        // If an absolute path targets inside base, walk each component below base as well
        const std::filesystem::path nb = strip_trailing_seps_mcp(base).lexically_normal();
        const std::filesystem::path nt = clean_target.lexically_normal();
        auto it_b = nb.begin();
        auto it_t = nt.begin();
        while (it_b != nb.end() && it_t != nt.end() && *it_b == *it_t) {
            ++it_b;
            ++it_t;
        }
        if (it_b == nb.end()) {
            std::filesystem::path cur = nb;
            for (; it_t != nt.end(); ++it_t) {
                cur /= *it_t;
                const auto st = std::filesystem::symlink_status(cur, ec);
                if (!ec && std::filesystem::is_symlink(st)) {
                    return true;
                }
            }
        }
    }
    return false;
}

Result<std::filesystem::path> resolve_collab_world_dir_arg(const JsonValue& args,
                                                           const std::filesystem::path& project_dir,
                                                           std::string_view tool_name) {
    if (const auto* v = args.find("world_dir")) {
        std::string wdir;
        if (!try_get_str(v, wdir) || has_unsafe_path_traversal_or_ctrl(wdir)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::string(tool_name) + " 'world_dir' must be a safe non-empty path without traversal, UNC/ADS, or control characters"));
        }
        const std::filesystem::path raw(wdir);
        const std::filesystem::path resolved = (raw.is_absolute() || project_dir.empty()) ? raw : (project_dir / raw);
        if ((!raw.is_absolute() && !project_dir.empty() && path_has_symlink_component(project_dir, raw)) ||
            path_has_symlink_component({}, resolved)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::string(tool_name) + " refuses symlinked 'world_dir'"));
        }
        return resolved;
    }
    if (!project_dir.empty()) {
        return project_dir;
    }
    return std::unexpected(make_error(
        ErrorCode::InvalidArgument,
        std::string(tool_name) + " requires 'world_dir' when session project_dir is unset"));
}

} // namespace

Result<JsonValue> AuthoringSession::tool_world_lease_acquire(const JsonValue& args) {
    auto world_dir_res = resolve_collab_world_dir_arg(args, project_dir_, "world.lease_acquire");
    if (!world_dir_res) return std::unexpected(world_dir_res.error());

    std::string scope_str;
    std::string cell_id;
    std::string author_id;
    if (!try_get_str(args.find("scope"), scope_str) || scope_str.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.lease_acquire requires string 'scope' ('cell_layer' or 'entity')"));
    }
    world::LeaseScope scope = world::LeaseScope::CellLayer;
    if (!world::parse_lease_scope(scope_str, scope)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.lease_acquire invalid 'scope': '" + scope_str + "'"));
    }
    if (!try_get_str(args.find("cell_id"), cell_id) || !world::is_valid_collab_segment(cell_id)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.lease_acquire requires valid safe-segment 'cell_id'"));
    }
    if (!try_get_str(args.find("author_id"), author_id) || !world::is_valid_collab_segment(author_id)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.lease_acquire requires valid safe-segment 'author_id'"));
    }

    world::AcquireLeaseRequest req{};
    req.scope = scope;
    req.cell_id = std::move(cell_id);
    req.author_id = std::move(author_id);

    if (const auto* v = args.find("layer_name")) {
        if (!try_get_str(v, req.layer_name)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.lease_acquire 'layer_name' must be string"));
        }
        if (!req.layer_name.empty() && !world::is_valid_collab_segment(req.layer_name)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.lease_acquire invalid safe-segment 'layer_name'"));
        }
    }
    if (const auto* v = args.find("entity_name")) {
        if (!try_get_str(v, req.entity_name)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.lease_acquire 'entity_name' must be string"));
        }
        if (!req.entity_name.empty() && !world::is_valid_collab_segment(req.entity_name)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.lease_acquire invalid safe-segment 'entity_name'"));
        }
    }
    if (const auto* v = args.find("session_id")) {
        if (!try_get_str(v, req.session_id)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.lease_acquire 'session_id' must be string"));
        }
        if (!req.session_id.empty() && !world::is_valid_collab_segment(req.session_id)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.lease_acquire invalid safe-segment 'session_id'"));
        }
    }
    if (const auto* v = args.find("ttl_ms")) {
        uint64_t ttl = 0ULL;
        if (!try_get_u64(v, ttl) || ttl < world::kMinLeaseTtlMs || ttl > world::kMaxLeaseTtlMs) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "world.lease_acquire 'ttl_ms' must be an integer in [100, 86400000]"));
        }
        req.ttl_ms = ttl;
    }
    if (const auto* v = args.find("hold_kernel_lock")) {
        if (!try_get_bool(v, req.hold_kernel_lock)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_acquire 'hold_kernel_lock' must be boolean"));
        }
    }

    world::LeaseConflictInfo conflict{};
    auto res = world::acquire_lease(*world_dir_res, req, &conflict);
    if (!res) {
        if (res.error().code == ErrorCode::Conflict) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Lease conflict: holder='{}' lease_id='{}' expires_epoch_ms={} ({})",
                            conflict.holder_author_id, conflict.lease_id,
                            conflict.expires_epoch_ms, conflict.reason)));
        }
        return std::unexpected(res.error());
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("acquired", true);
    out.set("lease", world::collab_lease_to_json(*res));
    return out;
}

Result<JsonValue> AuthoringSession::tool_world_lease_release(const JsonValue& args) {
    auto world_dir_res = resolve_collab_world_dir_arg(args, project_dir_, "world.lease_release");
    if (!world_dir_res) return std::unexpected(world_dir_res.error());

    world::ReleaseLeaseRequest req{};
    if (!try_get_str(args.find("lease_id"), req.lease_id) || !world::is_valid_collab_segment(req.lease_id)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.lease_release requires valid safe-segment 'lease_id'"));
    }
    if (!try_get_str(args.find("author_id"), req.author_id) || !world::is_valid_collab_segment(req.author_id)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.lease_release requires valid safe-segment 'author_id'"));
    }
    if (const auto* v = args.find("cell_id")) {
        if (!try_get_str(v, req.cell_id) ||
            (!req.cell_id.empty() && !world::is_valid_collab_segment(req.cell_id))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_release 'cell_id' must be a valid safe segment"));
        }
    }

    if (auto st = world::release_lease(*world_dir_res, req); !st) {
        return std::unexpected(st.error());
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("released", true);
    out.set("lease_id", req.lease_id);
    out.set("author_id", req.author_id);
    return out;
}

Result<JsonValue> AuthoringSession::tool_world_lease_status(const JsonValue& args) {
    auto world_dir_res = resolve_collab_world_dir_arg(args, project_dir_, "world.lease_status");
    if (!world_dir_res) return std::unexpected(world_dir_res.error());

    world::ListLeasesFilter flt{};
    flt.active_only = true;
    bool include_layers = true;

    if (const auto* v = args.find("cell_id")) {
        if (!try_get_str(v, flt.cell_id) ||
            (!flt.cell_id.empty() && !world::is_valid_collab_segment(flt.cell_id))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_status 'cell_id' must be a valid safe segment"));
        }
    }
    if (const auto* v = args.find("layer_name")) {
        if (!try_get_str(v, flt.layer_name) ||
            (!flt.layer_name.empty() && !world::is_valid_collab_segment(flt.layer_name))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_status 'layer_name' must be a valid safe segment"));
        }
    }
    if (const auto* v = args.find("author_id")) {
        if (!try_get_str(v, flt.author_id) ||
            (!flt.author_id.empty() && !world::is_valid_collab_segment(flt.author_id))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_status 'author_id' must be a valid safe segment"));
        }
    }
    if (const auto* v = args.find("active_only")) {
        if (!try_get_bool(v, flt.active_only)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_status 'active_only' must be boolean"));
        }
    }
    if (const auto* v = args.find("include_layers")) {
        if (!try_get_bool(v, include_layers)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.lease_status 'include_layers' must be boolean"));
        }
    }

    auto leases_res = world::list_leases(*world_dir_res, flt);
    if (!leases_res) return std::unexpected(leases_res.error());

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    uint32_t active_count = 0u;
    JsonValue leases_arr = JsonValue::make_array();
    for (const world::CollabLease& l : *leases_res) {
        if (l.is_active) ++active_count;
        leases_arr.push_back(world::collab_lease_to_json(l));
    }
    out.set("lease_count", static_cast<uint64_t>(leases_res->size()));
    out.set("active_lease_count", static_cast<uint64_t>(active_count));
    out.set("leases", std::move(leases_arr));

    if (include_layers) {
        auto info_res = world::inspect_collab_world(*world_dir_res);
        if (!info_res) return std::unexpected(info_res.error());
        JsonValue layers_arr = JsonValue::make_array();
        for (const world::CollabLayerSummary& s : info_res->layers) {
            if (!flt.cell_id.empty() && s.cell_id != flt.cell_id) continue;
            if (!flt.layer_name.empty() && s.layer_name != flt.layer_name) continue;
            JsonValue lj = JsonValue::make_object();
            lj.set("cell_id", s.cell_id);
            lj.set("layer_name", s.layer_name);
            lj.set("layer_path", s.layer_path);
            lj.set("layer_priority", static_cast<int64_t>(s.layer_priority));
            lj.set("active", s.active);
            lj.set("revision", s.revision);
            lj.set("author_id", s.author_id);
            lj.set("updated_epoch_ms", std::to_string(s.updated_epoch_ms));
            lj.set("entity_count", static_cast<uint64_t>(s.entity_count));
            layers_arr.push_back(std::move(lj));
        }
        out.set("layer_count", static_cast<uint64_t>(layers_arr.array_val.size()));
        out.set("layers", std::move(layers_arr));
    }
    return out;
}

Result<JsonValue> AuthoringSession::tool_world_layer_commit(const JsonValue& args) {
    auto world_dir_res = resolve_collab_world_dir_arg(args, project_dir_, "world.layer_commit");
    if (!world_dir_res) return std::unexpected(world_dir_res.error());

    world::CommitLayerRequest req{};
    if (!try_get_str(args.find("cell_id"), req.cell_id) || !world::is_valid_collab_segment(req.cell_id)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.layer_commit requires valid safe-segment 'cell_id'"));
    }
    if (!try_get_str(args.find("layer_name"), req.layer_name) || !world::is_valid_collab_segment(req.layer_name)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.layer_commit requires valid safe-segment 'layer_name'"));
    }
    if (!try_get_str(args.find("author_id"), req.author_id) || !world::is_valid_collab_segment(req.author_id)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "world.layer_commit requires valid safe-segment 'author_id'"));
    }
    if (const auto* v = args.find("session_id")) {
        if (!try_get_str(v, req.session_id) ||
            (!req.session_id.empty() && !world::is_valid_collab_segment(req.session_id))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.layer_commit invalid 'session_id'"));
        }
    }
    if (const auto* v = args.find("lease_id")) {
        if (!try_get_str(v, req.lease_id) ||
            (!req.lease_id.empty() && !world::is_valid_collab_segment(req.lease_id))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.layer_commit invalid 'lease_id'"));
        }
    }
    if (const auto* v = args.find("layer_priority")) {
        int32_t prio = 0;
        if (!try_get_i32(v, prio) || prio < world::kMinLayerPriority || prio > world::kMaxLayerPriority) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "world.layer_commit 'layer_priority' must be integer in [-1000000, 1000000]"));
        }
        req.layer_priority = prio;
        req.has_explicit_priority = true;
    }
    if (const auto* v = args.find("active")) {
        if (!try_get_bool(v, req.active)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.layer_commit 'active' must be boolean"));
        }
    }
    if (const auto* v = args.find("override_settings")) {
        if (!try_get_bool(v, req.override_settings)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.layer_commit 'override_settings' must be boolean"));
        }
    }
    if (const auto* v = args.find("policy")) {
        std::string pstr;
        if (!try_get_str(v, pstr) || !world::parse_collab_commit_policy(pstr, req.policy)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.layer_commit 'policy' must be 'fail', 'merge', or 'force'"));
        }
    }
    if (const auto* v = args.find("base_revision")) {
        std::string rev;
        if (!try_get_str(v, rev)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.layer_commit 'base_revision' must be string"));
        }
        if (rev.empty() || rev == "<absent>") {
            req.condition = scene::SceneWriteCondition::must_be_absent();
        } else {
            req.condition = scene::SceneWriteCondition::expected(rev);
        }
    } else if (req.policy == world::CollabCommitPolicy::ForceReplace) {
        req.condition = scene::SceneWriteCondition::force_replace();
    } else {
        req.condition = scene::SceneWriteCondition::must_be_absent();
    }

    const bool has_scene_path = args.find("scene_path") != nullptr;
    const bool has_scene_dsl = args.find("scene_dsl") != nullptr;
    const bool has_scene_obj = args.find("scene") != nullptr;
    const int src_count = (has_scene_path ? 1 : 0) + (has_scene_dsl ? 1 : 0) + (has_scene_obj ? 1 : 0);
    if (src_count > 1) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "world.layer_commit accepts at most one of 'scene_path', 'scene_dsl', or 'scene'"));
    }
    if (has_scene_path) {
        std::string sp;
        if (!try_get_str(args.find("scene_path"), sp) || has_unsafe_path_traversal_or_ctrl(sp)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.layer_commit 'scene_path' must be a safe non-empty path"));
        }
        const std::filesystem::path raw(sp);
        const std::filesystem::path full = raw.is_absolute() ? raw : (*world_dir_res / raw);
        if (path_has_symlink_component(*world_dir_res, raw) ||
            path_has_symlink_component(*world_dir_res, full)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "world.layer_commit refuses symlinked 'scene_path'"));
        }
        auto loaded = scene::load_stscene(full);
        if (!loaded) return std::unexpected(loaded.error());
        req.scene = std::move(*loaded);
    } else if (has_scene_dsl) {
        std::string dsl;
        if (!try_get_str(args.find("scene_dsl"), dsl)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.layer_commit 'scene_dsl' must be string"));
        }
        auto parsed = scene::parse_stscene(dsl);
        if (!parsed) return std::unexpected(parsed.error());
        req.scene = std::move(*parsed);
    } else if (has_scene_obj) {
        const JsonValue* sj = args.find("scene");
        if (!sj || !sj->is_object()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "world.layer_commit 'scene' must be object"));
        }
        auto parsed = scene::scene_from_json(*sj);
        if (!parsed) return std::unexpected(parsed.error());
        req.scene = std::move(*parsed);
    }

    if (const auto* rem = args.find("removed_entities")) {
        if (!rem->is_array()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.layer_commit 'removed_entities' must be array of strings"));
        }
        for (const JsonValue& elem : rem->array_val) {
            if (!elem.is_string() || elem.string_val.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "world.layer_commit 'removed_entities' entries must be non-empty strings"));
            }
            req.removed_entities.push_back(elem.string_val);
        }
    }

    if (const auto* res_arr = args.find("resolutions")) {
        if (!res_arr->is_array()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "world.layer_commit 'resolutions' must be array"));
        }
        for (const JsonValue& rj : res_arr->array_val) {
            if (!rj.is_object()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                                  "world.layer_commit resolution entry must be object"));
            }
            world::CollabConflictResolution cr{};
            std::string choice_str;
            if (!try_get_str(rj.find("entity_name"), cr.entity_name) || cr.entity_name.empty() ||
                !try_get_str(rj.find("field_path"), cr.field_path) || cr.field_path.empty() ||
                !try_get_str(rj.find("choice"), choice_str) ||
                !world::parse_conflict_resolution_choice(choice_str, cr.choice)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "world.layer_commit resolution requires 'entity_name', 'field_path', and valid 'choice'"));
            }
            if (const auto* mv = rj.find("manual_value")) {
                cr.manual_value = *mv;
            }
            req.resolutions.push_back(std::move(cr));
        }
    }

    world::CommitConflictInfo conflict{};
    auto cres = world::commit_layer(*world_dir_res, req, &conflict);
    if (!cres) {
        if (cres.error().code == ErrorCode::Conflict) {
            std::string detail = cres.error().message;
            if (conflict.is_lease_conflict && conflict.lease_conflict) {
                detail += std::format(" [holder={} lease_id={} expires_epoch_ms={}]",
                                      conflict.lease_conflict->holder_author_id,
                                      conflict.lease_conflict->lease_id,
                                      conflict.lease_conflict->expires_epoch_ms);
            } else if (conflict.is_merge_conflict && !conflict.field_conflicts.empty()) {
                const auto& fc = conflict.field_conflicts.front();
                detail += std::format(" [first_conflict={}.{} local({}):{} remote({}):{}]",
                                      fc.entity_name, fc.field_path,
                                      fc.local_author, fc.local_value,
                                      fc.remote_author, fc.remote_value);
            }
            return std::unexpected(make_error(ErrorCode::Conflict, detail));
        }
        return std::unexpected(cres.error());
    }

    JsonValue out = JsonValue::make_object();
    out.set("ok", true);
    out.set("committed", true);
    out.set("cell_id", cres->layer.cell_id);
    out.set("layer_name", cres->layer.layer_name);
    out.set("layer_priority", static_cast<int64_t>(cres->layer.layer_priority));
    out.set("layer_path", cres->layer_rel_path);
    out.set("author_id", cres->layer.author_id);
    out.set("revision", cres->layer.revision);
    out.set("previous_revision", cres->previous_revision);
    out.set("updated_epoch_ms", std::to_string(cres->layer.updated_epoch_ms));
    out.set("merged", cres->merged);
    out.set("resolved_conflicts", static_cast<uint64_t>(cres->resolved_conflict_count));
    out.set("entity_count", static_cast<uint64_t>(cres->layer.scene.entities.size()));
    out.set("provenance_count", static_cast<uint64_t>(cres->layer.provenance.size()));
    return out;
}

} // namespace stratum::mcp
