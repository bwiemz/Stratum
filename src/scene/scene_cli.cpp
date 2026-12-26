#include "stratum/cli/scene_cli.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene_builder.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratum::cli {

namespace {

std::string sanitize_identifier(std::string_view raw) {
    std::string out;
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty() || std::isdigit(static_cast<unsigned char>(out.front()))) {
        out.insert(out.begin(), 's');
    }
    return out;
}

std::string sanitize_filename(std::string_view raw) {
    std::string out;
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        out = "mesh";
    }
    return out;
}

Result<float> parse_float_str(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    float v = 0.0f;
    auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size() || !std::isfinite(v)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid float value: '" + std::string(sv) + "'"));
    }
    return v;
}

Result<std::vector<float>> parse_float_list(std::string_view sv, size_t min_n, size_t max_n) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    if (sv.size() >= 2 && sv.front() == '[' && sv.back() == ']') {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    std::vector<float> vals;
    size_t start = 0;
    while (start <= sv.size()) {
        const size_t comma = sv.find(',', start);
        const std::string_view part = (comma == std::string_view::npos)
            ? sv.substr(start)
            : sv.substr(start, comma - start);
        auto f = parse_float_str(part);
        if (!f) return std::unexpected(f.error());
        vals.push_back(*f);
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    if (vals.size() < min_n || vals.size() > max_n) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Unexpected vector component count in '" + std::string(sv) + "'"));
    }
    return vals;
}

Result<Float3> parse_vec3_arg(std::string_view sv) {
    auto list = parse_float_list(sv, 3, 3);
    if (!list) return std::unexpected(list.error());
    return Float3{(*list)[0], (*list)[1], (*list)[2]};
}

Result<Float4> parse_color_arg(std::string_view sv) {
    auto list = parse_float_list(sv, 3, 4);
    if (!list) return std::unexpected(list.error());
    return Float4{(*list)[0], (*list)[1], (*list)[2], list->size() == 4 ? (*list)[3] : 1.0f};
}

Result<bool> parse_bool_arg(std::string_view sv) {
    if (sv == "true" || sv == "1" || sv == "yes") return true;
    if (sv == "false" || sv == "0" || sv == "no") return false;
    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Invalid boolean value: '" + std::string(sv) + "'"));
}

Result<ecs::BodyType> parse_body_arg(std::string_view sv) {
    if (sv == "static") return ecs::BodyType::Static;
    if (sv == "dynamic") return ecs::BodyType::Dynamic;
    if (sv == "kinematic") return ecs::BodyType::Kinematic;
    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Invalid body type (expected static|dynamic|kinematic): " + std::string(sv)));
}

Result<ecs::ShapeType> parse_shape_arg(std::string_view sv) {
    if (sv == "box") return ecs::ShapeType::Box;
    if (sv == "sphere") return ecs::ShapeType::Sphere;
    if (sv == "capsule") return ecs::ShapeType::Capsule;
    if (sv == "plane") return ecs::ShapeType::Plane;
    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Invalid shape type (expected box|sphere|capsule|plane): " + std::string(sv)));
}

Status write_text_file(const std::filesystem::path& path, std::string_view content) {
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
                                          "Failed to open file for writing: " + path.string()));
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed writing file: " + path.string()));
    }
    return {};
}

std::string resolve_project_name(const std::filesystem::path& dir, std::string_view project_name) {
    std::string raw_name = project_name.empty() ? dir.filename().string() : std::string(project_name);
    if (raw_name.empty() && !dir.empty()) {
        std::filesystem::path clean = dir;
        while (!clean.empty() && clean.filename().empty() && clean.has_parent_path() && clean != clean.root_path()) {
            clean = clean.parent_path();
        }
        raw_name = clean.filename().string();
    }
    if (raw_name.empty() || raw_name == "." || raw_name == "..") {
        raw_name = "stratum_app";
    }
    return raw_name;
}

std::filesystem::path resolve_build_out_dir(const std::filesystem::path& scene_path,
                                            const std::filesystem::path& out_dir_arg) {
    if (!out_dir_arg.empty()) {
        return out_dir_arg;
    }
    return scene_path.has_parent_path()
        ? (scene_path.parent_path() / "build")
        : std::filesystem::path("build");
}

} // namespace

Status cmd_init(const std::filesystem::path& dir, std::string_view project_name) {
    if (dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Target directory cannot be empty"));
    }

    const std::string raw_name = resolve_project_name(dir, project_name);
    const std::string target_name = sanitize_identifier(raw_name);

    std::error_code ec;
    std::filesystem::create_directories(dir / "src", ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to create project dir: " + ec.message()));
    }
    std::filesystem::create_directories(dir / "scenes", ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to create scenes dir: " + ec.message()));
    }

    const std::string cmake_txt = std::format(
R"(cmake_minimum_required(VERSION 3.25)
project({0} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Stratum CONFIG REQUIRED)

add_executable({0} src/main.cpp)
target_link_libraries({0} PRIVATE Stratum::Engine)
target_compile_definitions({0} PRIVATE STRATUM_PROJECT_SOURCE_DIR="${{CMAKE_CURRENT_SOURCE_DIR}}")
)", target_name);

    auto scene_res = scene::SceneBuilder(raw_name)
        .settings({0.0f, -9.81f, 0.0f}, {0.08f, 0.10f, 0.14f})
        .camera("MainCamera", {0.0f, 6.0f, 14.0f}, {0.0f, 1.0f, 0.0f}, 60.0f, 0.1f, 500.0f, true)
        .light("Sun", {-0.5f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
        .entity("Ground")
            .pos(0.0f, 0.0f, 0.0f)
            .scale(20.0f, 1.0f, 20.0f)
            .mesh("proc://plane")
            .pbr({0.35f, 0.38f, 0.42f}, 0.8f, 0.0f)
            .plane_physics({0.0f, 1.0f, 0.0f}, 0.0f, 0.2f, 0.8f)
        .entity("PlayerCrate")
            .pos(0.0f, 2.0f, 0.0f)
            .mesh("proc://cube")
            .pbr({0.85f, 0.32f, 0.18f}, 0.35f, 0.15f)
            .box_physics(ecs::BodyType::Dynamic, 2.0f, {0.5f, 0.5f, 0.5f}, 0.25f, 0.6f)
        .entity("Orb")
            .pos(2.0f, 4.5f, 0.0f)
            .mesh("proc://sphere")
            .pbr({0.20f, 0.70f, 0.95f}, 0.2f, 0.85f)
            .sphere_physics(ecs::BodyType::Dynamic, 1.0f, 0.5f, 0.4f, 0.5f)
        .build();
    if (!scene_res) {
        return std::unexpected(scene_res.error());
    }

    const std::string main_cpp =
R"(#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/log.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/scene/scene.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::filesystem::path resolve_scene_path(const char* argv0) {
    std::error_code ec;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && exe.has_parent_path()) {
        const auto p = exe.parent_path() / "scenes/main.stscene";
        if (std::filesystem::exists(p, ec)) return p;
    }
    if (argv0 && argv0[0] != '\0') {
        const std::filesystem::path p0(argv0);
        if (p0.has_parent_path()) {
            const auto p = p0.parent_path() / "scenes/main.stscene";
            if (std::filesystem::exists(p, ec)) return p;
        }
    }
    if (std::filesystem::exists("scenes/main.stscene", ec)) return "scenes/main.stscene";
    if (std::filesystem::exists("../scenes/main.stscene", ec)) return "../scenes/main.stscene";
#ifdef STRATUM_PROJECT_SOURCE_DIR
    {
        const auto p = std::filesystem::path(STRATUM_PROJECT_SOURCE_DIR) / "scenes/main.stscene";
        if (std::filesystem::exists(p, ec)) return p;
    }
#endif
    return "scenes/main.stscene";
}

} // namespace

int main(int argc, char** argv) {
    bool headless = true;
    uint32_t max_frames = 60;
    bool frames_explicit = false;
    std::filesystem::path ppm_out;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--windowed") headless = false;
        else if (arg == "--headless") headless = true;
        else if (arg == "--frames" && i + 1 < argc) {
            max_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
            frames_explicit = true;
        }
        else if (arg == "--dump-ppm" && i + 1 < argc) ppm_out = argv[++i];
    }

    const std::filesystem::path scene_path = resolve_scene_path(argc > 0 ? argv[0] : nullptr);
    auto scene_doc = stratum::scene::load_stscene(scene_path);
    if (!scene_doc) {
        std::fprintf(stderr, "Failed to load scene: %s\n", scene_doc.error().message.c_str());
        return 1;
    }

    stratum::ecs::World world;
    stratum::assets::AssetRegistry assets;
    auto entity_map = stratum::scene::instantiate_scene(*scene_doc, world, assets, scene_path.parent_path());
    if (!entity_map) {
        std::fprintf(stderr, "Failed to instantiate scene: %s\n", entity_map.error().message.c_str());
        return 1;
    }

    stratum::physics::PhysicsWorld physics;
    physics.set_gravity(stratum::Vec3(scene_doc->settings.gravity));
    physics.sync_from_ecs(world);

    stratum::platform::PlatformWindow window;
    stratum::platform::WindowDesc wdesc{};
    wdesc.title = scene_doc->name;
    wdesc.width = 1280;
    wdesc.height = 720;
    wdesc.headless = headless;
    if (auto st = window.init(wdesc); !st) {
        std::fprintf(stderr, "Window init failed: %s\n", st.error().message.c_str());
        return 1;
    }

    stratum::render::Renderer renderer;
    stratum::render::RendererConfig rcfg{};
    rcfg.headless = headless;
    rcfg.width = window.width();
    rcfg.height = window.height();
    rcfg.window = &window;
    if (auto st = renderer.init(rcfg); !st) {
        std::fprintf(stderr, "Renderer init failed: %s\n", st.error().message.c_str());
        window.shutdown();
        return 1;
    }

    stratum::platform::InputSystem input;
    const stratum::ecs::Entity player = entity_map->entities["PlayerCrate"];
    constexpr float kFixedDt = stratum::physics::PhysicsWorld::kFixedTimestep;
    bool pending_jump = false;
    auto wall_prev = std::chrono::steady_clock::now();

    for (uint32_t frame = 0; (!headless && !frames_explicit) || frame < max_frames; ++frame) {
        float frame_dt = kFixedDt;
        if (!headless) {
            const auto now = std::chrono::steady_clock::now();
            frame_dt = std::clamp(
                std::chrono::duration<float>(now - wall_prev).count(),
                0.0f,
                0.1f);
            wall_prev = now;
        }

        input.begin_frame();
        window.poll_events(input);
        if (window.should_close() || input.is_pressed(stratum::platform::ActionId::Quit)) {
            break;
        }

        if (headless) {
            if (frame == 5) {
                input.inject_action(stratum::platform::ActionId::Jump, true);
            } else if (frame == 6) {
                input.inject_action(stratum::platform::ActionId::Jump, false);
            }
        }

        if (input.just_pressed(stratum::platform::ActionId::Jump)) {
            pending_jump = true;
        }

        physics.step(
            frame_dt,
            [&](float /*fixed_dt*/) {
                const bool do_jump = std::exchange(pending_jump, false);
                if (auto* rb = world.get<stratum::ecs::RigidBodyDescComponent>(player)) {
                    if (physics.is_valid_body(rb->body_handle)) {
                        const float mx = input.axis(stratum::platform::AxisId::MoveX);
                        const float my = input.axis(stratum::platform::AxisId::MoveY);
                        const stratum::Vec3 move(mx, 0.0f, -my);
                        const float move_len_sq = stratum::length_sq(move);
                        if (move_len_sq > 1e-4f) {
                            const stratum::Vec3 dir = move * (1.0f / std::sqrt(move_len_sq));
                            physics.apply_force(rb->body_handle, dir * 24.0f);
                        }
                        if (do_jump) {
                            physics.apply_impulse(rb->body_handle, stratum::Vec3(0.0f, 12.0f, 0.0f));
                        }
                    }
                }
                physics.sync_from_ecs(world);
            },
            [&](float /*fixed_dt*/) {
                physics.sync_to_ecs(world);
            });
        stratum::ecs::propagate_transforms(world);

        if (auto res = renderer.render_world(world, assets); !res) {
            std::fprintf(stderr, "Render error: %s\n", res.error().message.c_str());
            break;
        }
    }

    if (!ppm_out.empty()) {
        (void)renderer.dump_ppm(ppm_out);
    }
    renderer.shutdown();
    physics.clear();
    world.clear();
    assets.clear();
    window.shutdown();
    return 0;
}
)";

    if (auto st = write_text_file(dir / "CMakeLists.txt", cmake_txt); !st) return st;
    if (auto st = write_text_file(dir / "src" / "main.cpp", main_cpp); !st) return st;
    if (auto st = scene::save_stscene(dir / "scenes" / "main.stscene", *scene_res); !st) return st;
    return {};
}

Result<std::string> cmd_inspect(const std::filesystem::path& scene_path, bool json_output) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    const scene::SceneDocument& doc = *doc_res;
    const Status val_status = scene::validate_scene(doc);

    size_t mesh_count = 0;
    size_t physics_count = 0;
    for (const scene::SceneEntity& e : doc.entities) {
        if (!e.mesh.empty()) ++mesh_count;
        if (e.physics) ++physics_count;
    }

    if (json_output) {
        scene::JsonValue root = scene::scene_to_json(doc);
        scene::JsonValue summary = scene::JsonValue::make_object();
        summary.set("camera_count", static_cast<uint64_t>(doc.cameras.size()));
        summary.set("light_count", static_cast<uint64_t>(doc.lights.size()));
        summary.set("entity_count", static_cast<uint64_t>(doc.entities.size()));
        summary.set("mesh_count", static_cast<uint64_t>(mesh_count));
        summary.set("physics_count", static_cast<uint64_t>(physics_count));
        summary.set("valid", val_status.has_value());
        if (!val_status) {
            summary.set("validation_error", val_status.error().message);
        }
        root.set("summary", std::move(summary));
        return scene::dump_json(root, 2);
    }

    std::ostringstream out;
    out << "Scene: " << doc.name << "\n";
    out << "Validation: " << (val_status ? "OK" : ("ERROR: " + val_status.error().message)) << "\n";
    out << "Summary: " << doc.cameras.size() << " cameras, "
        << doc.lights.size() << " lights, "
        << doc.entities.size() << " entities ("
        << mesh_count << " meshes, "
        << physics_count << " physics bodies)\n";

    for (const scene::SceneCamera& c : doc.cameras) {
        out << "  Camera '" << c.name << "' pos=[" << c.pos.x << ", " << c.pos.y << ", " << c.pos.z
            << "] fov=" << c.fov << (c.primary ? " [primary]" : "") << "\n";
    }
    for (const scene::SceneLight& l : doc.lights) {
        out << "  Light '" << l.name << "' type=" << l.type << " intensity=" << l.intensity << "\n";
    }
    for (const scene::SceneEntity& e : doc.entities) {
        out << "  Entity '" << e.name << "'";
        if (!e.parent.empty()) out << " (parent='" << e.parent << "')";
        out << " pos=[" << e.pos.x << ", " << e.pos.y << ", " << e.pos.z << "]";
        if (!e.mesh.empty()) out << " mesh=\"" << e.mesh << "\"";
        if (e.physics) out << " physics=" << (e.physics->body == ecs::BodyType::Static ? "static" :
                                             (e.physics->body == ecs::BodyType::Dynamic ? "dynamic" : "kinematic"));
        out << "\n";
    }
    return out.str();
}

Status cmd_add(const std::filesystem::path& scene_path, const AddEntityOptions& options) {
    if (options.name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Entity --name is required"));
    }
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);
    for (const scene::SceneEntity& existing : doc.entities) {
        if (existing.name == options.name) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Entity already exists: " + options.name));
        }
    }

    scene::SceneEntity ent;
    ent.name = options.name;
    ent.parent = options.parent;
    ent.pos = options.pos;
    ent.rot = options.rot;
    ent.scale = options.scale;
    ent.mesh = options.mesh;
    ent.visible = options.visible;
    if (options.has_material) ent.material = options.material;
    if (options.has_physics) ent.physics = options.physics;
    doc.entities.push_back(std::move(ent));

    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }
    return scene::save_stscene(scene_path, doc);
}

Status cmd_set(const std::filesystem::path& scene_path,
               std::string_view entity_name,
               std::string_view key,
               std::string_view value) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);

    scene::SceneEntity* target = nullptr;
    for (scene::SceneEntity& e : doc.entities) {
        if (e.name == entity_name) {
            target = &e;
            break;
        }
    }
    if (!target) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity not found: " + std::string(entity_name)));
    }

    auto ensure_mat = [&]() -> scene::SceneMaterial& {
        if (!target->material) target->material = scene::SceneMaterial{};
        return *target->material;
    };
    auto ensure_phys = [&]() -> scene::ScenePhysics& {
        if (!target->physics) target->physics = scene::ScenePhysics{};
        return *target->physics;
    };

    if (key == "pos") {
        auto v = parse_vec3_arg(value);
        if (!v) return std::unexpected(v.error());
        target->pos = *v;
    } else if (key == "rot") {
        auto v = parse_vec3_arg(value);
        if (!v) return std::unexpected(v.error());
        target->rot = *v;
    } else if (key == "scale") {
        auto v = parse_vec3_arg(value);
        if (!v) return std::unexpected(v.error());
        target->scale = *v;
    } else if (key == "mesh") {
        target->mesh = std::string(value);
    } else if (key == "visible") {
        auto b = parse_bool_arg(value);
        if (!b) return std::unexpected(b.error());
        target->visible = *b;
    } else if (key == "parent") {
        if (value == "none" || value == "null") target->parent.clear();
        else target->parent = std::string(value);
    } else if (key == "albedo") {
        auto c = parse_color_arg(value);
        if (!c) return std::unexpected(c.error());
        ensure_mat().albedo = *c;
    } else if (key == "metallic") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_mat().metallic = *f;
    } else if (key == "roughness") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_mat().roughness = *f;
    } else if (key == "emissive") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_mat().emissive = *f;
    } else if (key == "body") {
        auto bt = parse_body_arg(value);
        if (!bt) return std::unexpected(bt.error());
        ensure_phys().body = *bt;
    } else if (key == "shape") {
        auto st = parse_shape_arg(value);
        if (!st) return std::unexpected(st.error());
        ensure_phys().shape = *st;
    } else if (key == "mass") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_phys().mass = *f;
    } else if (key == "restitution") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_phys().restitution = *f;
    } else if (key == "friction") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_phys().friction = *f;
    } else if (key == "half_extents") {
        auto v = parse_vec3_arg(value);
        if (!v) return std::unexpected(v.error());
        ensure_phys().half_extents = *v;
    } else if (key == "radius") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_phys().radius = *f;
    } else if (key == "half_height") {
        auto f = parse_float_str(value);
        if (!f) return std::unexpected(f.error());
        ensure_phys().half_height = *f;
    } else {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Unsupported set key: " + std::string(key)));
    }

    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }
    return scene::save_stscene(scene_path, doc);
}

Status cmd_remove(const std::filesystem::path& scene_path, std::string_view entity_name) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);

    const size_t before = doc.entities.size();
    std::erase_if(doc.entities, [&](const scene::SceneEntity& e) {
        return e.name == entity_name;
    });
    if (doc.entities.size() == before) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity not found: " + std::string(entity_name)));
    }

    // Detach any children referencing the removed entity
    for (scene::SceneEntity& e : doc.entities) {
        if (e.parent == entity_name) {
            e.parent.clear();
        }
    }

    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }
    return scene::save_stscene(scene_path, doc);
}

Status cmd_validate(const std::filesystem::path& scene_path) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return scene::validate_scene(*doc_res);
}

Status cmd_build(const std::filesystem::path& scene_path, const std::filesystem::path& out_dir_arg) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);
    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }

    const std::filesystem::path out_dir = resolve_build_out_dir(scene_path, out_dir_arg);
    const std::filesystem::path assets_dir = out_dir / "assets";
    std::error_code ec;
    std::filesystem::create_directories(assets_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to create output assets directory: " + ec.message()));
    }

    assets::AssetRegistry registry;
    const std::filesystem::path base_dir = scene_path.parent_path();

    struct PackedAssetInfo {
        uint64_t id = 0;
        std::string source_uri;
        std::string packed_rel_path;
        uint32_t vertex_count = 0;
        uint32_t index_count = 0;
    };
    std::unordered_map<std::string, PackedAssetInfo> packed_map;
    std::vector<PackedAssetInfo> packed_list;

    for (scene::SceneEntity& e : doc.entities) {
        if (e.mesh.empty()) {
            continue;
        }
        auto it = packed_map.find(e.mesh);
        if (it == packed_map.end()) {
            auto id_res = registry.load_mesh(e.mesh, base_dir);
            if (!id_res) {
                return std::unexpected(id_res.error());
            }
            const assets::MeshData* mesh = registry.get_mesh(*id_res);
            if (!mesh) {
                return std::unexpected(make_error(ErrorCode::Internal, "Loaded mesh missing from registry"));
            }

            std::string stem = e.mesh;
            if (stem.starts_with("proc://")) {
                stem.erase(0, 7);
            } else if (stem.starts_with("file://")) {
                stem = std::filesystem::path(stem.substr(7)).stem().string();
            } else {
                stem = std::filesystem::path(stem).stem().string();
            }
            const std::string filename = std::format("{}_{:016x}.stmesh", sanitize_filename(stem), *id_res);
            const std::string rel_path = "assets/" + filename;
            if (auto st = assets::save_stmesh(assets_dir / filename, *mesh); !st) {
                return st;
            }

            PackedAssetInfo info{
                .id = *id_res,
                .source_uri = e.mesh,
                .packed_rel_path = rel_path,
                .vertex_count = static_cast<uint32_t>(mesh->vertices.size()),
                .index_count = static_cast<uint32_t>(mesh->indices.size())
            };
            it = packed_map.emplace(e.mesh, info).first;
            packed_list.push_back(info);
        }
        e.mesh = it->second.packed_rel_path;
    }

    if (auto st = scene::save_stscene(out_dir / "main.stscene", doc); !st) {
        return st;
    }

    scene::JsonValue manifest = scene::JsonValue::make_object();
    manifest.set("scene", doc.name);
    manifest.set("main_scene", "main.stscene");
    manifest.set("entity_count", static_cast<uint64_t>(doc.entities.size()));
    manifest.set("camera_count", static_cast<uint64_t>(doc.cameras.size()));
    manifest.set("light_count", static_cast<uint64_t>(doc.lights.size()));

    scene::JsonValue assets_arr = scene::JsonValue::make_array();
    for (const PackedAssetInfo& a : packed_list) {
        scene::JsonValue item = scene::JsonValue::make_object();
        item.set("id", std::format("{:016x}", a.id));
        item.set("source_uri", a.source_uri);
        item.set("packed_path", a.packed_rel_path);
        item.set("vertex_count", a.vertex_count);
        item.set("index_count", a.index_count);
        assets_arr.push_back(std::move(item));
    }
    manifest.set("assets", std::move(assets_arr));

    return write_text_file(out_dir / "manifest.json", scene::dump_json(manifest, 2));
}

int run_authoring_cli(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: stratum <command> [args]\n"
            "Commands:\n"
            "  init <dir> [--name <name>]\n"
            "  inspect <scene.stscene> [--json]\n"
            "  add <scene.stscene> --name <name> [options]\n"
            "  set <scene.stscene> <entity> <key> <value>\n"
            "  remove <scene.stscene> <entity>\n"
            "  validate <scene.stscene>\n"
            "  build <scene.stscene> [--out <dir>]\n");
        return 1;
    }

    const std::string_view cmd(argv[1]);
    if (cmd == "--help" || cmd == "-h") {
        std::printf(
            "Stratum Scene Authoring CLI\n"
            "  init <dir> [--name <name>]\n"
            "  inspect <scene.stscene> [--json]\n"
            "  add <scene.stscene> --name <name> [--pos x,y,z] [--rot x,y,z] [--scale x,y,z] [--mesh <uri>] ...\n"
            "  set <scene.stscene> <entity> <key> <value>\n"
            "  remove <scene.stscene> <entity>\n"
            "  validate <scene.stscene>\n"
            "  build <scene.stscene> [--out <dir>]\n");
        return 0;
    }

    if (cmd == "init") {
        if (argc < 3) {
            std::fprintf(stderr, "init requires <dir>\n");
            return 1;
        }
        std::filesystem::path dir(argv[2]);
        std::string name;
        for (int i = 3; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--name" && i + 1 < argc) {
                name = argv[++i];
            }
        }
        if (auto st = cmd_init(dir, name); !st) {
            std::fprintf(stderr, "init failed: %s\n", st.error().message.c_str());
            return 1;
        }
        const std::string resolved_name = resolve_project_name(dir, name);
        std::printf("Initialized Stratum project '%s' at %s\n",
                    resolved_name.c_str(), dir.string().c_str());
        return 0;
    }

    if (cmd == "inspect") {
        bool json_out = false;
        std::string scene_arg;
        std::string unknown_flag;
        std::string extra_pos;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--json") {
                json_out = true;
            } else if (!arg.empty() && arg.front() == '-') {
                if (unknown_flag.empty()) {
                    unknown_flag = std::string(arg);
                }
            } else if (scene_arg.empty()) {
                scene_arg = std::string(arg);
            } else if (extra_pos.empty()) {
                extra_pos = std::string(arg);
            }
        }
        auto emit_json_error = [&](ErrorCode code, std::string_view message) {
            scene::JsonValue err_obj = scene::JsonValue::make_object();
            err_obj.set("code", to_string(code));
            err_obj.set("message", message);
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", false);
            root.set("error", std::move(err_obj));
            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        };
        if (!unknown_flag.empty()) {
            const std::string msg = "Unknown flag for inspect: " + unknown_flag;
            if (json_out) {
                emit_json_error(ErrorCode::InvalidArgument, msg);
            } else {
                std::fprintf(stderr, "%s\n", msg.c_str());
            }
            return 1;
        }
        if (!extra_pos.empty()) {
            const std::string msg = "Unexpected positional argument for inspect: " + extra_pos;
            if (json_out) {
                emit_json_error(ErrorCode::InvalidArgument, msg);
            } else {
                std::fprintf(stderr, "%s\n", msg.c_str());
            }
            return 1;
        }
        if (scene_arg.empty()) {
            const std::string_view msg = "inspect requires <scene.stscene>";
            if (json_out) {
                emit_json_error(ErrorCode::InvalidArgument, msg);
            } else {
                std::fprintf(stderr, "%.*s\n", static_cast<int>(msg.size()), msg.data());
            }
            return 1;
        }
        auto res = cmd_inspect(scene_arg, json_out);
        if (!res) {
            if (json_out) {
                emit_json_error(res.error().code, res.error().message);
            } else {
                std::fprintf(stderr, "inspect failed: %s\n", res.error().message.c_str());
            }
            return 1;
        }
        std::printf("%s\n", res->c_str());
        return 0;
    }

    if (cmd == "add") {
        if (argc < 3) {
            std::fprintf(stderr, "add requires <scene.stscene>\n");
            return 1;
        }
        AddEntityOptions opts;
        for (int i = 3; i < argc; ++i) {
            const std::string_view flag(argv[i]);
            auto need_val = [&](std::string_view f) -> const char* {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for %.*s\n", static_cast<int>(f.size()), f.data());
                    return nullptr;
                }
                return argv[++i];
            };
            if (flag == "--name") {
                if (const char* v = need_val(flag)) opts.name = v; else return 1;
            } else if (flag == "--parent") {
                if (const char* v = need_val(flag)) opts.parent = v; else return 1;
            } else if (flag == "--mesh") {
                if (const char* v = need_val(flag)) opts.mesh = v; else return 1;
            } else if (flag == "--pos") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_vec3_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.pos = *r;
            } else if (flag == "--rot") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_vec3_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.rot = *r;
            } else if (flag == "--scale") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_vec3_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.scale = *r;
            } else if (flag == "--visible") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_bool_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.visible = *r;
            } else if (flag == "--albedo") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_color_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_material = true;
                opts.material.albedo = *r;
            } else if (flag == "--metallic") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_float_str(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_material = true;
                opts.material.metallic = *r;
            } else if (flag == "--roughness") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_float_str(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_material = true;
                opts.material.roughness = *r;
            } else if (flag == "--emissive") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_float_str(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_material = true;
                opts.material.emissive = *r;
            } else if (flag == "--body") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_body_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_physics = true;
                opts.physics.body = *r;
            } else if (flag == "--shape") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_shape_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_physics = true;
                opts.physics.shape = *r;
            } else if (flag == "--mass") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_float_str(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_physics = true;
                opts.physics.mass = *r;
            } else if (flag == "--half-extents") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_vec3_arg(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_physics = true;
                opts.physics.half_extents = *r;
            } else if (flag == "--radius") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_float_str(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_physics = true;
                opts.physics.radius = *r;
            } else if (flag == "--half-height") {
                const char* v = need_val(flag); if (!v) return 1;
                auto r = parse_float_str(v);
                if (!r) { std::fprintf(stderr, "%s\n", r.error().message.c_str()); return 1; }
                opts.has_physics = true;
                opts.physics.half_height = *r;
            } else {
                std::fprintf(stderr, "Unknown flag for add: %.*s\n", static_cast<int>(flag.size()), flag.data());
                return 1;
            }
        }
        if (auto st = cmd_add(argv[2], opts); !st) {
            std::fprintf(stderr, "add failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Added entity '%s' to %s\n", opts.name.c_str(), argv[2]);
        return 0;
    }

    if (cmd == "set") {
        if (argc < 6) {
            std::fprintf(stderr, "set requires <scene.stscene> <entity> <key> <value>\n");
            return 1;
        }
        if (auto st = cmd_set(argv[2], argv[3], argv[4], argv[5]); !st) {
            std::fprintf(stderr, "set failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Updated '%s.%s' in %s\n", argv[3], argv[4], argv[2]);
        return 0;
    }

    if (cmd == "remove") {
        if (argc < 4) {
            std::fprintf(stderr, "remove requires <scene.stscene> <entity>\n");
            return 1;
        }
        if (auto st = cmd_remove(argv[2], argv[3]); !st) {
            std::fprintf(stderr, "remove failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Removed entity '%s' from %s\n", argv[3], argv[2]);
        return 0;
    }

    if (cmd == "validate") {
        if (argc < 3) {
            std::fprintf(stderr, "validate requires <scene.stscene>\n");
            return 1;
        }
        if (auto st = cmd_validate(argv[2]); !st) {
            std::fprintf(stderr, "validate failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Scene is valid.\n");
        return 0;
    }

    if (cmd == "build") {
        if (argc < 3) {
            std::fprintf(stderr, "build requires <scene.stscene>\n");
            return 1;
        }
        std::filesystem::path out_dir;
        for (int i = 3; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--out" && i + 1 < argc) {
                out_dir = argv[++i];
            }
        }
        if (auto st = cmd_build(argv[2], out_dir); !st) {
            std::fprintf(stderr, "build failed: %s\n", st.error().message.c_str());
            return 1;
        }
        const std::filesystem::path resolved_out = resolve_build_out_dir(argv[2], out_dir);
        std::printf("Built scene bundle at %s\n", resolved_out.string().c_str());
        return 0;
    }

    std::fprintf(stderr, "Unknown command: %.*s\n", static_cast<int>(cmd.size()), cmd.data());
    return 1;
}

} // namespace stratum::cli
