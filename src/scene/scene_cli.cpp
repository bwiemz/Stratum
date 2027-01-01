#include "stratum/cli/scene_cli.hpp"
#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/plugin/plugin_abi.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/scene/deploy_verifier.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/particles/vfx_graph.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
    auto [ptr, ec] = stratum::core::from_chars_fp(sv.data(), sv.data() + sv.size(), v);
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
    ofs.flush();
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

std::filesystem::path resolve_project_root_for_scene(const std::filesystem::path& scene_path) {
    std::error_code ec;
    std::filesystem::path base = scene_path.has_parent_path()
        ? scene_path.parent_path()
        : std::filesystem::current_path(ec);
    const std::filesystem::path canon = std::filesystem::weakly_canonical(base, ec);
    if (!ec) {
        base = canon;
    }
    const std::filesystem::path tmp_root = std::filesystem::weakly_canonical(
        std::filesystem::temp_directory_path(ec), ec);
    if (base.filename() == "scenes" && base.has_parent_path()) {
        const std::filesystem::path parent = base.parent_path();
        if (parent != parent.root_path() && parent != tmp_root) {
            return parent;
        }
    }
    return base;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

Result<std::filesystem::path> resolve_scene_dep_path(std::string_view uri,
                                                     const std::filesystem::path& base_dir,
                                                     const assets::AssetDatabase* db = nullptr) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty asset dependency URI"));
    }
    if (uri.starts_with("asset://")) {
        if (!db) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Cannot resolve asset:// URI without AssetDatabase: " + std::string(uri)));
        }
        auto resolved = db->resolve_uri(uri, base_dir);
        if (!resolved) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Asset UUID not found: " + std::string(uri)));
        }
        std::error_code ec;
        if (!std::filesystem::exists(*resolved, ec) || ec || !std::filesystem::is_regular_file(*resolved, ec)) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Resolved asset file missing: " + resolved->string()));
        }
        return resolved->lexically_normal();
    }
    std::string_view raw = uri;
    if (const size_t scheme = raw.find("://"); scheme != std::string_view::npos) {
        const std::string_view prefix = raw.substr(0, scheme);
        if (prefix != "file") {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Unsupported asset dependency URI scheme: " + std::string(prefix)));
        }
        raw.remove_prefix(scheme + 3);
    }
    if (raw.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty asset path in URI"));
    }

    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || ec || !std::filesystem::is_regular_file(p, ec) || ec) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Missing scene dependency file: " + p.string()));
    }
    return p.lexically_normal();
}

std::string canonical_dep_key(const std::filesystem::path& p) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
    if (!ec) {
        return canon.generic_string();
    }
    const std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
    if (!ec) {
        return abs_p.lexically_normal().generic_string();
    }
    return p.lexically_normal().generic_string();
}

Result<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Failed to open file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed reading file: " + path.string()));
    }
    return oss.str();
}

Result<uint64_t> copy_packed_file(const std::filesystem::path& src,
                                  const std::filesystem::path& dst) {
    if (dst.has_parent_path()) {
        std::error_code dir_ec;
        std::filesystem::create_directories(dst.parent_path(), dir_ec);
        if (dir_ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create directory for packed asset: " + dir_ec.message()));
        }
    }

    std::error_code eq_ec;
    if (std::filesystem::exists(dst, eq_ec) && !eq_ec &&
        std::filesystem::equivalent(src, dst, eq_ec) && !eq_ec) {
        std::error_code sz_ec;
        const uint64_t sz = std::filesystem::file_size(src, sz_ec);
        return sz_ec ? 0ULL : sz;
    }

    std::ifstream ifs(src, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Failed to open source asset: " + src.string()));
    }
    std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed to open destination asset: " + dst.string()));
    }
    if (ifs.peek() != std::ifstream::traits_type::eof()) {
        ofs << ifs.rdbuf();
    }
    ofs.flush();
    if (!ofs.good() || ifs.bad()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed copying asset '" + src.string() + "' to '" + dst.string() + "'"));
    }
    std::error_code sz_ec;
    const uint64_t sz = std::filesystem::file_size(dst, sz_ec);
    return sz_ec ? 0ULL : sz;
}

Result<assets::TextureData> load_texture_for_build(std::string_view uri,
                                                   const std::filesystem::path& base_dir,
                                                   bool srgb,
                                                   std::string& out_canonical_key,
                                                   std::string& out_stem) {
    Result<assets::TextureData> loaded = std::unexpected(
        make_error(ErrorCode::Unsupported, "Unsupported texture URI"));

    if (uri.starts_with("tex://")) {
        out_canonical_key = std::string(uri);
        out_stem = std::string(uri.substr(6));
        loaded = assets::generate_procedural_texture(uri);
    } else {
        auto path_res = resolve_scene_dep_path(uri, base_dir);
        if (!path_res) {
            return std::unexpected(path_res.error());
        }
        out_canonical_key = canonical_dep_key(*path_res);
        out_stem = path_res->stem().string();
        const std::string ext = to_lower_ascii(path_res->extension().string());
        if (ext == ".sttex") {
            loaded = assets::load_sttex(*path_res);
        } else if (ext == ".png") {
            loaded = assets::load_png(*path_res, srgb);
        } else if (ext == ".tga") {
            loaded = assets::load_tga(*path_res, srgb);
        } else if (ext == ".ppm") {
            loaded = assets::load_ppm(*path_res, srgb);
        } else {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Unsupported texture file extension: " + path_res->string()));
        }
    }

    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    loaded->srgb = srgb;
    if (loaded->mip_levels == 0) {
        loaded->mip_levels = assets::compute_mip_levels(loaded->width, loaded->height);
    }
    return loaded;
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
if(MSVC)
    target_compile_options({0} PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
    target_compile_definitions({0} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
add_custom_command(TARGET {0} POST_BUILD
    COMMAND ${{CMAKE_COMMAND}} -E make_directory "$<TARGET_FILE_DIR:{0}>/scenes"
    COMMAND ${{CMAKE_COMMAND}} -E copy_if_different
        "${{CMAKE_CURRENT_SOURCE_DIR}}/scenes/main.stscene"
        "$<TARGET_FILE_DIR:{0}>/scenes/main.stscene"
)
if(DEFINED Stratum_SHADER_DIR AND EXISTS "${{Stratum_SHADER_DIR}}")
    add_custom_command(TARGET {0} POST_BUILD
        COMMAND ${{CMAKE_COMMAND}} -E make_directory "$<TARGET_FILE_DIR:{0}>/shaders"
        COMMAND ${{CMAKE_COMMAND}} -E copy_directory
            "${{Stratum_SHADER_DIR}}"
            "$<TARGET_FILE_DIR:{0}>/shaders"
    )
endif()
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
R"(#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/runtime/engine_runtime.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::filesystem::path resolve_scene_path(const char* argv0) {
    std::error_code ec;
    if (const auto exe = stratum::core::os_executable_path(); !exe.empty() && exe.has_parent_path()) {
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

    stratum::runtime::RuntimeConfig cfg{};
    cfg.headless = headless;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.max_frames = (!headless && !frames_explicit) ? 0u : max_frames;
    cfg.scene_path = resolve_scene_path(argc > 0 ? argv[0] : nullptr);

    stratum::ecs::Entity player = stratum::ecs::Entity::null();
    uint32_t frame_index = 0;

    stratum::runtime::RuntimeHooks hooks{};
    hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& rt) {
        auto it = rt.entity_map().entities.find("PlayerCrate");
        if (it != rt.entity_map().entities.end()) {
            player = it->second;
        }
    };
    hooks.on_frame_input = [&](stratum::runtime::EngineRuntime& rt, float /*raw_dt*/) {
        if (headless) {
            if (frame_index == 5) {
                rt.input().inject_action(stratum::platform::ActionId::Jump, true);
            } else if (frame_index == 6) {
                rt.input().inject_action(stratum::platform::ActionId::Jump, false);
            }
        }
        ++frame_index;
    };
    hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& rt, float /*fixed_dt*/) {
        if (auto* rb = rt.world().get<stratum::ecs::RigidBodyDescComponent>(player)) {
            if (rt.physics().is_valid_body(rb->body_handle)) {
                const float mx = rt.input_buffer().axis(stratum::platform::AxisId::MoveX);
                const float my = rt.input_buffer().axis(stratum::platform::AxisId::MoveY);
                const stratum::Vec3 move(mx, 0.0f, -my);
                const float move_len_sq = stratum::length_sq(move);
                if (move_len_sq > 1e-4f) {
                    const stratum::Vec3 dir = move * (1.0f / std::sqrt(move_len_sq));
                    rt.physics().apply_force(rb->body_handle, dir * 24.0f);
                }
                if (rt.input_buffer().consume_pressed(stratum::platform::ActionId::Jump)) {
                    rt.physics().apply_impulse(rb->body_handle, stratum::Vec3(0.0f, 12.0f, 0.0f));
                }
            }
        }
    };

    stratum::runtime::EngineRuntime runtime;
    if (auto st = runtime.init(cfg, std::move(hooks)); !st) {
        std::fprintf(stderr, "Runtime init failed: %s\n", st.error().message.c_str());
        return 1;
    }

    if (!frames_explicit || max_frames > 0) {
        if (auto st = runtime.run(); !st) {
            std::fprintf(stderr, "Runtime error: %s\n", st.error().message.c_str());
            runtime.shutdown();
            return 1;
        }
    }

    if (!ppm_out.empty()) {
        (void)runtime.dump_ppm(ppm_out);
    }
    runtime.shutdown();
    return 0;
}
)";

    if (auto st = scene::save_stscene_atomic(
            dir / "scenes" / "main.stscene",
            *scene_res,
            scene::SceneWriteCondition::must_be_absent()); !st) {
        return st;
    }
    if (auto st = write_text_file(dir / "CMakeLists.txt", cmake_txt); !st) return st;
    if (auto st = write_text_file(dir / "src" / "main.cpp", main_cpp); !st) return st;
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
        const scene::SceneRevision rev = scene::compute_scene_revision(doc);
        root.set("revision", rev.token);
        scene::JsonValue summary = scene::JsonValue::make_object();
        summary.set("schema_version", doc.schema_version);
        summary.set("revision", rev.token);
        summary.set("camera_count", static_cast<uint64_t>(doc.cameras.size()));
        summary.set("light_count", static_cast<uint64_t>(doc.lights.size()));
        summary.set("entity_count", static_cast<uint64_t>(doc.entities.size()));
        summary.set("prefab_instance_count", static_cast<uint64_t>(doc.prefab_instances.size()));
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
    out << "Revision: " << scene::compute_scene_revision(doc).token << "\n";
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
    std::string expected_norm;
    if (!options.expected_revision.empty()) {
        auto parsed_exp = scene::parse_scene_revision(options.expected_revision);
        if (!parsed_exp) return std::unexpected(parsed_exp.error());
        expected_norm = std::move(parsed_exp->token);
    }
    {
        std::error_code ec;
        if (!std::filesystem::exists(scene_path, ec) || ec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Failed to open scene file: " + scene_path.string()));
        }
    }

    auto lock_res = scene::SceneFileLock::acquire(scene_path);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);
    const scene::SceneRevision cur_rev = scene::compute_scene_revision(doc);
    if (!expected_norm.empty()) {
        if (cur_rev.token != expected_norm) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                "Scene revision conflict: expected " + expected_norm + ", actual " + cur_rev.token));
        }
    }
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
    scene::SceneRevision new_rev{};
    if (auto st = scene::save_stscene_atomic_locked(
            *lock_res, scene_path, doc, scene::SceneWriteCondition::expected(cur_rev.token), &new_rev); !st) {
        return st;
    }
    if (options.out_new_revision) {
        *options.out_new_revision = std::move(new_rev.token);
    }
    return {};
}

Status cmd_set(const std::filesystem::path& scene_path,
               std::string_view entity_name,
               std::string_view key,
               std::string_view value,
               std::string_view expected_revision,
               std::string* out_new_revision) {
    std::string expected_norm;
    if (!expected_revision.empty()) {
        auto parsed_exp = scene::parse_scene_revision(expected_revision);
        if (!parsed_exp) return std::unexpected(parsed_exp.error());
        expected_norm = std::move(parsed_exp->token);
    }
    {
        std::error_code ec;
        if (!std::filesystem::exists(scene_path, ec) || ec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Failed to open scene file: " + scene_path.string()));
        }
    }

    auto lock_res = scene::SceneFileLock::acquire(scene_path);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);
    const scene::SceneRevision cur_rev = scene::compute_scene_revision(doc);
    if (!expected_norm.empty()) {
        if (cur_rev.token != expected_norm) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                "Scene revision conflict: expected " + expected_norm + ", actual " + cur_rev.token));
        }
    }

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
    } else if (key == "emissive_color") {
        auto v = parse_vec3_arg(value);
        if (!v) return std::unexpected(v.error());
        ensure_mat().emissive_color = *v;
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
    scene::SceneRevision new_rev{};
    if (auto st = scene::save_stscene_atomic_locked(
            *lock_res, scene_path, doc, scene::SceneWriteCondition::expected(cur_rev.token), &new_rev); !st) {
        return st;
    }
    if (out_new_revision) {
        *out_new_revision = std::move(new_rev.token);
    }
    return {};
}

Status cmd_remove(const std::filesystem::path& scene_path,
                  std::string_view entity_name,
                  std::string_view expected_revision,
                  std::string* out_new_revision) {
    std::string expected_norm;
    if (!expected_revision.empty()) {
        auto parsed_exp = scene::parse_scene_revision(expected_revision);
        if (!parsed_exp) return std::unexpected(parsed_exp.error());
        expected_norm = std::move(parsed_exp->token);
    }
    {
        std::error_code ec;
        if (!std::filesystem::exists(scene_path, ec) || ec) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Failed to open scene file: " + scene_path.string()));
        }
    }

    auto lock_res = scene::SceneFileLock::acquire(scene_path);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);
    const scene::SceneRevision cur_rev = scene::compute_scene_revision(doc);
    if (!expected_norm.empty()) {
        if (cur_rev.token != expected_norm) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                "Scene revision conflict: expected " + expected_norm + ", actual " + cur_rev.token));
        }
    }

    const size_t before = doc.entities.size();
    std::erase_if(doc.entities, [&](const scene::SceneEntity& e) {
        return e.name == entity_name;
    });
    if (doc.entities.size() == before) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity not found: " + std::string(entity_name)));
    }

    // Detach any children (entities and prefab instances) referencing the removed entity
    for (scene::SceneEntity& e : doc.entities) {
        if (e.parent == entity_name) {
            e.parent.clear();
        }
    }
    for (scene::ScenePrefabInstance& pi : doc.prefab_instances) {
        if (pi.parent == entity_name) {
            pi.parent.clear();
        }
    }

    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }
    scene::SceneRevision new_rev{};
    if (auto st = scene::save_stscene_atomic_locked(
            *lock_res, scene_path, doc, scene::SceneWriteCondition::expected(cur_rev.token), &new_rev); !st) {
        return st;
    }
    if (out_new_revision) {
        *out_new_revision = std::move(new_rev.token);
    }
    return {};
}

Status cmd_validate(const std::filesystem::path& scene_path) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return scene::validate_scene(*doc_res);
}

Status cmd_build(const std::filesystem::path& scene_path, const std::filesystem::path& out_dir_arg) {
    BuildOptions opts{};
    opts.out_dir = out_dir_arg;
    return cmd_build(scene_path, opts);
}

Status cmd_build(const std::filesystem::path& scene_path, const BuildOptions& options) {
    const std::string target_norm = options.target_platform.empty()
        ? std::string("auto")
        : to_lower_ascii(options.target_platform);
    if (target_norm != "auto" && target_norm != "linux" &&
        target_norm != "windows" && target_norm != "macos" && target_norm != "all") {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Invalid build --target (expected auto|linux|windows|macos|all): " + options.target_platform));
    }

    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    scene::SceneDocument doc = std::move(*doc_res);
    scene::ensure_scene_entity_ids(doc);
    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }

    const std::filesystem::path out_dir = resolve_build_out_dir(scene_path, options.out_dir);
    const std::filesystem::path assets_dir = out_dir / "assets";
    std::error_code ec;
    std::filesystem::create_directories(assets_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to create output assets directory: " + ec.message()));
    }

    const std::filesystem::path base_dir = scene_path.has_parent_path()
        ? scene_path.parent_path()
        : std::filesystem::current_path(ec);
    const std::filesystem::path project_root = resolve_project_root_for_scene(scene_path);
    const std::filesystem::path cache_dir = options.cache_dir.empty()
        ? (project_root / ".stratum_cache")
        : options.cache_dir;

    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    db.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    const bool do_deploy = options.deploy || (target_norm != "auto");
    const bool effective_force_recook = options.force_recook || !options.incremental;
    if (!project_root.empty() && std::filesystem::exists(project_root, ec)) {
        if (auto st = db.scan(project_root, !do_deploy, {out_dir, cache_dir}); !st) {
            return st;
        }
    }

    // Content-addressed SHA-256 asset dependency graph check (cycles & strict missing refs)
    std::optional<assets::AssetDependencyGraph> dep_graph;
    if (options.check_deps) {
        assets::DependencyGraphBuildOptions gopts{};
        if (!project_root.empty() && std::filesystem::exists(project_root, ec)) {
            gopts.project_root = project_root;
        }
        gopts.root_assets = {scene_path};
        gopts.exclude_dirs = {out_dir, cache_dir};
        gopts.scan_project_for_orphans = true;
        gopts.compression_override = options.compression_override;
        if (auto gres = assets::AssetDependencyGraph::build(gopts)) {
            if (gres->diagnostics().has_cycles()) {
                std::ostringstream cmsg;
                cmsg << "Asset dependency cycle detected during build: ";
                const auto& cpath = gres->diagnostics().cycles.front().path;
                for (size_t ci = 0u; ci < cpath.size(); ++ci) {
                    if (ci > 0u) cmsg << " -> ";
                    cmsg << cpath[ci];
                }
                return std::unexpected(make_error(ErrorCode::ValidationError, cmsg.str()));
            }
            if (options.strict_deps && gres->diagnostics().has_missing_dependencies()) {
                const auto& fm = gres->diagnostics().missing_dependencies.front();
                return std::unexpected(make_error(
                    ErrorCode::NotFound,
                    std::format("Missing asset dependency during build: '{}' field '{}' references '{}'",
                                fm.referencing_uri, fm.field, fm.missing_uri)));
            }
            dep_graph = std::move(*gres);
        }
    }

    // Validate full prefab inheritance/nesting/overrides before creating output files
    if (!doc.prefab_instances.empty()) {
        if (auto rpf = scene::resolve_scene_prefabs(doc, base_dir, &db); !rpf) {
            return std::unexpected(rpf.error());
        }
    }

    assets::AssetRegistry registry;
    registry.set_asset_database(&db);
    assets::AssetCooker cooker;
    core::JobSystem cook_jobs;

    uint32_t build_cooked_count = 0;
    uint32_t build_skipped_count = 0;

    auto format_to_str = [](assets::TextureFormat fmt) -> std::string {
        switch (fmt) {
            case assets::TextureFormat::BC1:   return "bc1";
            case assets::TextureFormat::BC3:   return "bc3";
            case assets::TextureFormat::BC5:   return "bc5";
            case assets::TextureFormat::RGBA8:
            default:                           return "rgba8";
        }
    };

    struct PackedAssetInfo {
        uint64_t id = 0;
        std::string uuid;
        std::string type; // "mesh" | "texture" | "skeleton" | "buffer" | "audio" | "script"
        std::string source_uri;
        std::string packed_rel_path;
        uint64_t content_hash = 0;
        uint64_t settings_hash = 0;
        std::string format;
        std::vector<std::string> dependencies;
        uint32_t vertex_count = 0;
        uint32_t index_count = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mip_levels = 1;
        bool srgb = true;
        uint64_t byte_size = 0;
    };
    std::unordered_map<std::string, PackedAssetInfo> packed_meshes;
    std::unordered_map<std::string, PackedAssetInfo> packed_textures;
    std::unordered_map<std::string, PackedAssetInfo> packed_skeletons;
    std::unordered_map<std::string, std::string> packed_buffer_filenames;
    std::unordered_map<std::string, PackedAssetInfo> packed_audio;
    std::unordered_map<std::string, PackedAssetInfo> packed_scripts;
    std::unordered_map<std::string, PackedAssetInfo> packed_terrain;
    std::unordered_map<std::string, PackedAssetInfo> packed_materials;
    std::unordered_map<std::string, PackedAssetInfo> packed_vfx;
    std::unordered_map<std::string, PackedAssetInfo> packed_anim_graphs;
    std::unordered_map<std::string, PackedAssetInfo> packed_behavior_trees;
    std::unordered_map<std::string, PackedAssetInfo> packed_sequences;
    std::unordered_map<std::string, PackedAssetInfo> packed_prefabs;
    std::vector<PackedAssetInfo> packed_list;

    auto format_packed_uri = [](const std::string& rel_assets_path, bool strip_assets_prefix) -> std::string {
        if (strip_assets_prefix && rel_assets_path.starts_with("assets/")) {
            return rel_assets_path.substr(7);
        }
        return rel_assets_path;
    };

    auto collect_dep_uuids = [&](const assets::AssetRecord* rec) -> std::vector<std::string> {
        std::vector<std::string> out;
        if (!rec) return out;
        for (const assets::AssetUuid& dep_id : db.dependencies_of(rec->uuid, true)) {
            out.push_back(dep_id.to_string());
        }
        return out;
    };

    auto pack_texture_slot = [&](std::string& tex_uri,
                                 bool srgb,
                                 const std::filesystem::path& cur_base_dir,
                                 bool strip_assets_prefix) -> Status {
        if (tex_uri.empty()) {
            return {};
        }

        // 1. Database-backed file or asset://<uuid> texture -> incremental AssetCooker with BC compression
        const assets::AssetRecord* db_rec = tex_uri.starts_with("tex://")
            ? nullptr
            : db.find_by_uri_or_path(tex_uri, cur_base_dir);
        if (db_rec && db_rec->type == assets::AssetType::Texture) {
            const assets::TextureCompression eff_comp = options.compression_override
                ? *options.compression_override
                : db_rec->meta.texture.compression;
            const bool eff_srgb = (eff_comp == assets::TextureCompression::BC5) ? false : srgb;

            const std::string dedup_key = db_rec->uuid.to_string() +
                                          (eff_srgb ? ":srgb:" : ":lin:") +
                                          std::string(assets::texture_compression_to_string(eff_comp));
            auto it = packed_textures.find(dedup_key);
            if (it == packed_textures.end()) {
                auto cooked_res = cooker.cook_texture_variant(
                    db, *db_rec, eff_srgb, eff_comp, cache_dir, effective_force_recook);
                if (!cooked_res) {
                    return std::unexpected(cooked_res.error());
                }
                if (cooked_res->was_cached) {
                    ++build_skipped_count;
                } else {
                    ++build_cooked_count;
                }

                const uint64_t tex_id = fnv1a_64(dedup_key);
                const std::string stem = sanitize_filename(db_rec->abs_path.stem().string());
                const std::string filename = std::format("{}_{:016x}.sttex", stem, tex_id);
                const std::string rel_path = "assets/" + filename;
                auto sz_res = copy_packed_file(cooked_res->cooked_path, assets_dir / filename);
                if (!sz_res) {
                    return std::unexpected(sz_res.error());
                }

                PackedAssetInfo info{};
                info.id = tex_id;
                info.uuid = db_rec->uuid.to_string();
                info.type = "texture";
                info.source_uri = tex_uri;
                info.packed_rel_path = rel_path;
                info.content_hash = cooked_res->content_hash;
                info.settings_hash = cooked_res->settings_hash;
                info.format = format_to_str(cooked_res->texture_format);
                info.dependencies = collect_dep_uuids(db_rec);
                info.width = cooked_res->width;
                info.height = cooked_res->height;
                info.mip_levels = cooked_res->mip_levels;
                info.srgb = cooked_res->srgb;
                info.byte_size = *sz_res;
                it = packed_textures.emplace(dedup_key, info).first;
                packed_list.push_back(std::move(info));
            }
            tex_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
            return {};
        }

        // 2. Procedural tex:// or external texture outside project root
        std::string canon_key;
        std::string stem;
        auto tex_res = load_texture_for_build(tex_uri, cur_base_dir, srgb, canon_key, stem);
        if (!tex_res) {
            return std::unexpected(tex_res.error());
        }

        assets::TextureData packed_tex = std::move(*tex_res);
        if (options.compression_override && *options.compression_override != assets::TextureCompression::None) {
            assets::TextureImportSettings tset{};
            tset.srgb = srgb;
            tset.generate_mipmaps = true;
            tset.compression = *options.compression_override;
            auto comp = assets::compress_texture_mipchain(packed_tex, tset);
            if (!comp) {
                return std::unexpected(comp.error());
            }
            packed_tex = std::move(*comp);
        }

        std::string dedup_key = canon_key;
        dedup_key.push_back('\0');
        dedup_key += (packed_tex.srgb ? "srgb:" : "linear:");
        dedup_key += format_to_str(packed_tex.format);

        auto it = packed_textures.find(dedup_key);
        if (it == packed_textures.end()) {
            const uint64_t tex_id = fnv1a_64(dedup_key);
            const std::string filename = std::format("{}_{:016x}.sttex", sanitize_filename(stem), tex_id);
            const std::string rel_path = "assets/" + filename;
            if (auto st = assets::save_sttex(assets_dir / filename, packed_tex); !st) {
                return st;
            }
            std::error_code sz_ec;
            const uint64_t fsz = std::filesystem::file_size(assets_dir / filename, sz_ec);
            PackedAssetInfo info{};
            info.id = tex_id;
            info.type = "texture";
            info.source_uri = tex_uri;
            info.packed_rel_path = rel_path;
            info.format = format_to_str(packed_tex.format);
            info.width = packed_tex.width;
            info.height = packed_tex.height;
            info.mip_levels = packed_tex.mip_levels;
            info.srgb = packed_tex.srgb;
            info.byte_size = sz_ec ? 0ULL : fsz;
            it = packed_textures.emplace(std::move(dedup_key), info).first;
            packed_list.push_back(std::move(info));
            ++build_cooked_count;
        }
        tex_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_copied_dep = [&](std::string& dep_uri,
                               std::string_view dep_type,
                               std::unordered_map<std::string, PackedAssetInfo>& cache,
                               const std::filesystem::path& cur_base_dir,
                               bool strip_assets_prefix) -> Status {
        auto src_res = resolve_scene_dep_path(dep_uri, cur_base_dir, &db);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        const std::string canon = canonical_dep_key(*src_res);
        const assets::AssetRecord* db_rec = db.find_by_path(*src_res);
        auto it = cache.find(canon);
        if (it == cache.end()) {
            const uint64_t dep_id = fnv1a_64(std::string(dep_type) + ":" + canon);
            const std::string safe_stem = sanitize_filename(src_res->stem().string());
            const std::string ext = src_res->extension().string();
            const std::string filename = std::format("{}_{:016x}{}", safe_stem, dep_id, ext);
            const std::string rel_path = "assets/" + filename;

            std::filesystem::path copy_src = *src_res;
            uint64_t content_hash = 0;
            uint64_t settings_hash = 0;
            if (db_rec) {
                assets::CookOptions copts{};
                copts.cache_dir = cache_dir;
                copts.force_recook = effective_force_recook;
                copts.job_system = &cook_jobs;
                auto cr = cooker.cook_assets(db, {db_rec->uuid}, copts);
                if (!cr) {
                    return std::unexpected(cr.error());
                }
                build_cooked_count += cr->stats.cooked_count;
                build_skipped_count += cr->stats.skipped_up_to_date;
                if (!cr->entries.empty()) {
                    copy_src = cr->entries[0].cooked_path;
                    content_hash = cr->entries[0].content_hash;
                    settings_hash = cr->entries[0].settings_hash;
                }
            }

            auto sz_res = copy_packed_file(copy_src, assets_dir / filename);
            if (!sz_res) {
                return std::unexpected(sz_res.error());
            }
            PackedAssetInfo info{};
            info.id = dep_id;
            info.uuid = db_rec ? db_rec->uuid.to_string() : std::string{};
            info.type = std::string(dep_type);
            info.source_uri = dep_uri;
            info.packed_rel_path = rel_path;
            info.content_hash = content_hash;
            info.settings_hash = settings_hash;
            info.dependencies = collect_dep_uuids(db_rec);
            info.byte_size = *sz_res;
            it = cache.emplace(canon, info).first;
            packed_list.push_back(std::move(info));
        }
        dep_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_mesh_uri = [&](std::string& mesh_uri,
                             const std::filesystem::path& cur_base_dir,
                             bool strip_assets_prefix) -> Status {
        if (mesh_uri.empty()) return {};
        const assets::AssetRecord* db_rec = mesh_uri.starts_with("proc://")
            ? nullptr
            : db.find_by_uri_or_path(mesh_uri, cur_base_dir);
        const std::string mesh_key = db_rec ? db_rec->uuid.to_string() : mesh_uri;
        auto it = packed_meshes.find(mesh_key);
        if (it == packed_meshes.end()) {
            if (db_rec && db_rec->type == assets::AssetType::Mesh) {
                assets::CookOptions copts{};
                copts.cache_dir = cache_dir;
                copts.force_recook = effective_force_recook;
                copts.job_system = &cook_jobs;
                auto cr = cooker.cook_assets(db, {db_rec->uuid}, copts);
                if (!cr || cr->entries.empty()) {
                    return std::unexpected(cr
                        ? make_error(ErrorCode::Internal, "Cook produced empty mesh report")
                        : cr.error());
                }
                build_cooked_count += cr->stats.cooked_count;
                build_skipped_count += cr->stats.skipped_up_to_date;
                const assets::CookedAssetEntry& ce = cr->entries[0];

                const uint64_t mid = fnv1a_64(db_rec->uuid.to_uri());
                const std::string stem = sanitize_filename(db_rec->abs_path.stem().string());
                const std::string filename = std::format("{}_{:016x}.stmesh", stem, mid);
                const std::string rel_path = "assets/" + filename;
                auto sz = copy_packed_file(ce.cooked_path, assets_dir / filename);
                if (!sz) {
                    return std::unexpected(sz.error());
                }

                PackedAssetInfo info{};
                info.id = mid;
                info.uuid = db_rec->uuid.to_string();
                info.type = "mesh";
                info.source_uri = mesh_uri;
                info.packed_rel_path = rel_path;
                info.content_hash = ce.content_hash;
                info.settings_hash = ce.settings_hash;
                info.format = "stmesh";
                info.dependencies = collect_dep_uuids(db_rec);
                info.vertex_count = ce.vertex_count;
                info.index_count = ce.index_count;
                info.byte_size = *sz;
                it = packed_meshes.emplace(mesh_key, info).first;
                packed_list.push_back(std::move(info));
            } else {
                auto id_res = registry.load_mesh(mesh_uri, cur_base_dir);
                if (!id_res) {
                    return std::unexpected(id_res.error());
                }
                const assets::MeshData* mesh = registry.get_mesh(*id_res);
                if (!mesh) {
                    return std::unexpected(make_error(ErrorCode::Internal, "Loaded mesh missing from registry"));
                }

                std::string stem = mesh_uri;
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
                std::error_code sz_ec;
                const uint64_t fsz = std::filesystem::file_size(assets_dir / filename, sz_ec);

                PackedAssetInfo info{};
                info.id = *id_res;
                info.type = "mesh";
                info.source_uri = mesh_uri;
                info.packed_rel_path = rel_path;
                info.format = "stmesh";
                info.vertex_count = static_cast<uint32_t>(mesh->vertices.size());
                info.index_count = static_cast<uint32_t>(mesh->indices.size());
                info.byte_size = sz_ec ? 0ULL : fsz;
                it = packed_meshes.emplace(mesh_key, info).first;
                packed_list.push_back(std::move(info));
                ++build_cooked_count;
            }
        }
        mesh_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_skeleton_uri = [&](std::string& skel_uri,
                                 const std::filesystem::path& cur_base_dir,
                                 bool strip_assets_prefix) -> Status {
        if (skel_uri.empty()) return {};
        auto src_res = resolve_scene_dep_path(skel_uri, cur_base_dir, &db);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        const std::string canon = canonical_dep_key(*src_res);
        const assets::AssetRecord* db_rec = db.find_by_path(*src_res);
        auto it = packed_skeletons.find(canon);
        if (it == packed_skeletons.end()) {
            const uint64_t skel_id = fnv1a_64("skeleton:" + canon);
            const std::string safe_stem = sanitize_filename(src_res->stem().string());
            const std::string ext = src_res->extension().string();
            const std::string filename = std::format("{}_{:016x}{}", safe_stem, skel_id, ext);
            const std::string rel_path = "assets/" + filename;
            uint64_t skel_bytes = 0;

            if (to_lower_ascii(ext) == ".gltf") {
                auto raw_gltf = read_text_file(*src_res);
                if (!raw_gltf) {
                    return std::unexpected(raw_gltf.error());
                }
                auto parsed_gltf = scene::parse_json(*raw_gltf);
                if (!parsed_gltf || !parsed_gltf->is_object()) {
                    return std::unexpected(parsed_gltf
                        ? make_error(ErrorCode::ParseError, "Invalid glTF JSON root: " + src_res->string())
                        : parsed_gltf.error());
                }

                bool rewrote_external = false;
                auto pack_gltf_uri_array = [&](std::string_view arr_name,
                                               std::string_view dep_kind,
                                               std::string_view fallback_ext) -> Status {
                    scene::JsonValue* arr_j = parsed_gltf->find(arr_name);
                    if (!arr_j || !arr_j->is_array()) {
                        return {};
                    }
                    for (size_t idx = 0; idx < arr_j->array_val.size(); ++idx) {
                        scene::JsonValue* uri_j = arr_j->array_val[idx].find("uri");
                        if (!uri_j || !uri_j->is_string() || uri_j->string_val.empty() ||
                            uri_j->string_val.starts_with("data:")) {
                            continue;
                        }
                        const std::string orig_uri = uri_j->string_val;
                        auto dep_src = resolve_scene_dep_path(orig_uri, src_res->parent_path(), &db);
                        if (!dep_src) {
                            return std::unexpected(dep_src.error());
                        }
                        const std::string dep_canon = canonical_dep_key(*dep_src);
                        auto bit = packed_buffer_filenames.find(dep_canon);
                        if (bit == packed_buffer_filenames.end()) {
                            const uint64_t dep_id = fnv1a_64(std::string(dep_kind) + ":" + dep_canon);
                            const std::string ext_s = dep_src->has_extension()
                                ? dep_src->extension().string()
                                : std::string(fallback_ext);
                            const std::string dep_filename = std::format(
                                "{}_{:016x}_{}{}", safe_stem, skel_id, idx, ext_s);
                            auto dep_sz = copy_packed_file(*dep_src, assets_dir / dep_filename);
                            if (!dep_sz) {
                                return std::unexpected(dep_sz.error());
                            }
                            const assets::AssetRecord* dep_rec = db.find_by_path(*dep_src);
                            bit = packed_buffer_filenames.emplace(dep_canon, dep_filename).first;
                            PackedAssetInfo dep_info{};
                            dep_info.id = dep_id;
                            dep_info.uuid = dep_rec ? dep_rec->uuid.to_string() : std::string{};
                            dep_info.type = std::string(dep_kind);
                            dep_info.source_uri = orig_uri;
                            dep_info.packed_rel_path = "assets/" + dep_filename;
                            dep_info.content_hash = dep_rec ? dep_rec->meta.content_hash : 0ULL;
                            dep_info.byte_size = *dep_sz;
                            packed_list.push_back(std::move(dep_info));
                        }
                        uri_j->string_val = bit->second;
                        rewrote_external = true;
                    }
                    return {};
                };

                if (auto st = pack_gltf_uri_array("buffers", "buffer", ".bin"); !st) return st;
                if (auto st = pack_gltf_uri_array("images", "texture", ".png"); !st) return st;

                if (rewrote_external) {
                    const std::string dumped = scene::dump_json(*parsed_gltf, 2);
                    if (auto st = write_text_file(assets_dir / filename, dumped); !st) {
                        return st;
                    }
                    skel_bytes = static_cast<uint64_t>(dumped.size());
                } else {
                    auto sz_res = copy_packed_file(*src_res, assets_dir / filename);
                    if (!sz_res) {
                        return std::unexpected(sz_res.error());
                    }
                    skel_bytes = *sz_res;
                }
            } else {
                auto sz_res = copy_packed_file(*src_res, assets_dir / filename);
                if (!sz_res) {
                    return std::unexpected(sz_res.error());
                }
                skel_bytes = *sz_res;
            }

            PackedAssetInfo info{};
            info.id = skel_id;
            info.uuid = db_rec ? db_rec->uuid.to_string() : std::string{};
            info.type = "skeleton";
            info.source_uri = skel_uri;
            info.packed_rel_path = rel_path;
            info.content_hash = db_rec ? db_rec->meta.content_hash : 0ULL;
            info.dependencies = collect_dep_uuids(db_rec);
            info.byte_size = skel_bytes;
            it = packed_skeletons.emplace(canon, info).first;
            packed_list.push_back(std::move(info));
        }
        skel_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_material_graph_uri = [&](std::string& mat_uri,
                                       const std::filesystem::path& cur_base_dir,
                                       bool strip_assets_prefix) -> Status {
        if (mat_uri.empty()) return {};
        auto src_res = resolve_scene_dep_path(mat_uri, cur_base_dir, &db);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        const std::string canon = canonical_dep_key(*src_res);
        auto it = packed_materials.find(canon);
        if (it == packed_materials.end()) {
            auto graph_res = scene::load_stmat(*src_res);
            if (!graph_res) {
                return std::unexpected(graph_res.error());
            }
            scene::MaterialGraph packed_graph = std::move(*graph_res);
            const std::filesystem::path mat_base_dir = src_res->parent_path();

            // Pack all TextureSample textures referenced by the material graph (relative to assets/)
            for (scene::MaterialNode& node : packed_graph.nodes) {
                if (node.kind == scene::MaterialNodeKind::TextureSample && !node.texture_uri.empty()) {
                    if (auto st = pack_texture_slot(node.texture_uri, node.texture_srgb, mat_base_dir, true); !st) {
                        return st;
                    }
                }
            }

            auto compiled_res = scene::compile_material_graph(packed_graph);
            if (!compiled_res) {
                return std::unexpected(compiled_res.error());
            }

            const assets::AssetRecord* db_rec = db.find_by_path(*src_res);
            const uint64_t mat_id = fnv1a_64("material:" + canon);
            const std::string safe_stem = sanitize_filename(src_res->stem().string());
            const std::string filename = std::format("{}_{:016x}.stmat", safe_stem, mat_id);
            const std::string rel_path = "assets/" + filename;

            const std::filesystem::path packed_mat_path = assets_dir / filename;
            if (auto st = scene::save_stmat(packed_mat_path, packed_graph); !st) {
                return st;
            }
            std::error_code sz_ec;
            const uint64_t mat_bytes = std::filesystem::file_size(packed_mat_path, sz_ec);

            PackedAssetInfo info{};
            info.id = mat_id;
            info.uuid = db_rec ? db_rec->uuid.to_string() : std::string{};
            info.type = "material";
            info.source_uri = mat_uri;
            info.packed_rel_path = rel_path;
            info.content_hash = db_rec ? db_rec->meta.content_hash : compiled_res->graph_hash;
            info.settings_hash = compiled_res->graph_hash;
            info.format = "stmat";
            info.dependencies = collect_dep_uuids(db_rec);
            info.byte_size = sz_ec ? 0ULL : mat_bytes;
            it = packed_materials.emplace(canon, info).first;
            packed_list.push_back(std::move(info));

            // Precompile SPIR-V sidecar (<filename>.spv) when glslc is available so packaged
            // bundles execute custom shaders even without glslc at runtime.
            if (!scene::find_glslc_executable().empty()) {
                auto spv_res = scene::compile_material_glsl_to_spv(
                    compiled_res->glsl_fragment_source, filename);
                if (!spv_res) {
                    return std::unexpected(spv_res.error());
                }
                const std::string spv_filename = filename + ".spv";
                const std::filesystem::path spv_path = assets_dir / spv_filename;
                if (auto sst = scene::save_spirv_words(spv_path, *spv_res); !sst) {
                    return sst;
                }
                PackedAssetInfo spv_info{};
                spv_info.id = compiled_res->graph_hash;
                spv_info.type = "shader_spv";
                spv_info.source_uri = mat_uri;
                spv_info.packed_rel_path = "assets/" + spv_filename;
                spv_info.content_hash = compiled_res->graph_hash;
                spv_info.format = "spv";
                spv_info.byte_size = static_cast<uint64_t>(spv_res->size() * sizeof(uint32_t));
                packed_list.push_back(std::move(spv_info));
            }
        }
        mat_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_vfx_uri = [&](std::string& vfx_uri,
                            const std::filesystem::path& cur_base_dir,
                            bool strip_assets_prefix) -> Status {
        if (vfx_uri.empty() || vfx_uri.starts_with("proc://")) return {};
        auto src_res = resolve_scene_dep_path(vfx_uri, cur_base_dir, &db);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        const std::string canon = canonical_dep_key(*src_res);
        auto it = packed_vfx.find(canon);
        if (it == packed_vfx.end()) {
            auto asset_res = particles::load_stvfx_file(*src_res);
            if (!asset_res) {
                return std::unexpected(asset_res.error());
            }
            particles::VfxAsset packed_asset = std::move(*asset_res);
            const std::filesystem::path vfx_dir = src_res->parent_path();
            for (particles::VfxEmitterStage& st : packed_asset.stages) {
                if (!st.texture_uri.empty() && !st.texture_uri.starts_with("proc://") && !st.texture_uri.starts_with("tex://")) {
                    if (auto ts = pack_texture_slot(st.texture_uri, true, vfx_dir, true); !ts) {
                        return ts;
                    }
                }
                if (!st.mesh.mesh_uri.empty() && !st.mesh.mesh_uri.starts_with("proc://")) {
                    if (auto ms = pack_mesh_uri(st.mesh.mesh_uri, vfx_dir, true); !ms) {
                        return ms;
                    }
                }
            }
            const assets::AssetRecord* db_rec = db.find_by_path(*src_res);
            const uint64_t vfx_id = fnv1a_64("vfx:" + canon);
            const std::string safe_stem = sanitize_filename(src_res->stem().string());
            const std::string filename = std::format("{}_{:016x}.stvfx", safe_stem, vfx_id);
            const std::string rel_path = "assets/" + filename;
            const std::filesystem::path packed_path = assets_dir / filename;
            if (auto sv = particles::save_stvfx_atomic(packed_path, packed_asset); !sv) {
                return sv;
            }
            std::error_code sz_ec;
            const uint64_t bytes = std::filesystem::file_size(packed_path, sz_ec);
            PackedAssetInfo info{};
            info.id = vfx_id;
            info.uuid = db_rec ? db_rec->uuid.to_string() : std::string{};
            info.type = "vfx";
            info.source_uri = vfx_uri;
            info.packed_rel_path = rel_path;
            info.content_hash = db_rec ? db_rec->meta.content_hash : 0ULL;
            info.format = "stvfx";
            info.dependencies = collect_dep_uuids(db_rec);
            info.byte_size = sz_ec ? 0ULL : bytes;
            it = packed_vfx.emplace(canon, info).first;
            packed_list.push_back(std::move(info));
        }
        vfx_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_entity_assets = [&](scene::SceneEntity& e,
                                  const std::filesystem::path& cur_base_dir,
                                  bool strip_assets_prefix) -> Status {
        if (!e.mesh.empty()) {
            if (auto st = pack_mesh_uri(e.mesh, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (!e.material_graph_uri.empty()) {
            if (auto st = pack_material_graph_uri(e.material_graph_uri, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.material) {
            if (auto st = pack_texture_slot(e.material->albedo_tex, true, cur_base_dir, strip_assets_prefix); !st) return st;
            if (auto st = pack_texture_slot(e.material->normal_tex, false, cur_base_dir, strip_assets_prefix); !st) return st;
            if (auto st = pack_texture_slot(e.material->orm_tex, false, cur_base_dir, strip_assets_prefix); !st) return st;
            if (auto st = pack_texture_slot(e.material->emissive_tex, true, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.skeleton && !e.skeleton->uri.empty()) {
            if (auto st = pack_skeleton_uri(e.skeleton->uri, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.skeleton && !e.skeleton->anim_graph_uri.empty()) {
            if (auto st = pack_copied_dep(e.skeleton->anim_graph_uri, "anim_graph", packed_anim_graphs, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.audio && !e.audio->uri.empty() && !e.audio->uri.starts_with("audio://")) {
            if (auto st = pack_copied_dep(e.audio->uri, "audio", packed_audio, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.script && !e.script->uri.empty()) {
            if (auto st = pack_copied_dep(e.script->uri, "script", packed_scripts, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.ai_agent && !e.ai_agent->behavior_tree_uri.empty()) {
            if (auto st = pack_copied_dep(e.ai_agent->behavior_tree_uri, "behavior_tree", packed_behavior_trees, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.particle_emitter && !e.particle_emitter->vfx_uri.empty()) {
            if (auto st = pack_vfx_uri(e.particle_emitter->vfx_uri, cur_base_dir, strip_assets_prefix); !st) return st;
        }
        if (e.terrain) {
            if (!e.terrain->heightmap_uri.empty()) {
                if (auto st = pack_copied_dep(e.terrain->heightmap_uri, "terrain", packed_terrain, cur_base_dir, strip_assets_prefix); !st) return st;
            }
            for (std::string& luri : e.terrain->layer_albedo_uri) {
                if (!luri.empty()) {
                    if (auto st = pack_texture_slot(luri, true, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            }
        }
        if (e.foliage) {
            if (!e.foliage->foliage_uri.empty()) {
                if (auto st = pack_copied_dep(e.foliage->foliage_uri, "terrain", packed_terrain, cur_base_dir, strip_assets_prefix); !st) return st;
            }
            for (scene::SceneFoliageLayer& fl : e.foliage->layers) {
                if (!fl.mesh.empty()) {
                    if (auto st = pack_mesh_uri(fl.mesh, cur_base_dir, strip_assets_prefix); !st) return st;
                }
                if (!fl.albedo_tex.empty()) {
                    if (auto st = pack_texture_slot(fl.albedo_tex, true, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            }
        }
        return {};
    };

    auto pack_override_assets = [&](scene::PrefabOverride& ov,
                                    const std::filesystem::path& cur_base_dir,
                                    bool strip_assets_prefix) -> Status {
        if (ov.remove_component) return {};
        if (ov.value.is_string() && !ov.value.string_val.empty()) {
            if (ov.field_path == "mesh") {
                return pack_mesh_uri(ov.value.string_val, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "material_graph") {
                return pack_material_graph_uri(ov.value.string_val, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "material.albedo_tex" || ov.field_path == "material.emissive_tex") {
                return pack_texture_slot(ov.value.string_val, true, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "material.normal_tex" || ov.field_path == "material.orm_tex") {
                return pack_texture_slot(ov.value.string_val, false, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "skeleton.uri") {
                return pack_skeleton_uri(ov.value.string_val, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "skeleton.anim_graph") {
                return pack_copied_dep(ov.value.string_val, "anim_graph", packed_anim_graphs, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "audio.uri" && !ov.value.string_val.starts_with("audio://")) {
                return pack_copied_dep(ov.value.string_val, "audio", packed_audio, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "script.uri") {
                return pack_copied_dep(ov.value.string_val, "script", packed_scripts, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "ai_agent.behavior_tree") {
                return pack_copied_dep(ov.value.string_val, "behavior_tree", packed_behavior_trees, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "particle_emitter.vfx_uri" || ov.field_path == "particle_emitter.vfx") {
                return pack_vfx_uri(ov.value.string_val, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path == "terrain.heightmap_uri" || ov.field_path == "terrain.heightmap" ||
                ov.field_path == "foliage.foliage_uri" || ov.field_path == "foliage.uri") {
                return pack_copied_dep(ov.value.string_val, "terrain", packed_terrain, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path.starts_with("foliage.layer.") && ov.field_path.ends_with(".mesh")) {
                return pack_mesh_uri(ov.value.string_val, cur_base_dir, strip_assets_prefix);
            }
            if (ov.field_path.starts_with("foliage.layer.") && ov.field_path.ends_with(".albedo_tex")) {
                return pack_texture_slot(ov.value.string_val, true, cur_base_dir, strip_assets_prefix);
            }
        } else if (ov.value.is_object()) {
            if (ov.field_path == "material") {
                if (auto* u = ov.value.find("albedo_tex"); u && u->is_string() && !u->string_val.empty()) {
                    if (auto st = pack_texture_slot(u->string_val, true, cur_base_dir, strip_assets_prefix); !st) return st;
                }
                if (auto* u = ov.value.find("normal_tex"); u && u->is_string() && !u->string_val.empty()) {
                    if (auto st = pack_texture_slot(u->string_val, false, cur_base_dir, strip_assets_prefix); !st) return st;
                }
                if (auto* u = ov.value.find("orm_tex"); u && u->is_string() && !u->string_val.empty()) {
                    if (auto st = pack_texture_slot(u->string_val, false, cur_base_dir, strip_assets_prefix); !st) return st;
                }
                if (auto* u = ov.value.find("emissive_tex"); u && u->is_string() && !u->string_val.empty()) {
                    if (auto st = pack_texture_slot(u->string_val, true, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            } else if (ov.field_path == "skeleton") {
                if (auto* u = ov.value.find("uri"); u && u->is_string() && !u->string_val.empty()) {
                    if (auto st = pack_skeleton_uri(u->string_val, cur_base_dir, strip_assets_prefix); !st) return st;
                }
                if (auto* ag = ov.value.find("anim_graph"); ag && ag->is_string() && !ag->string_val.empty()) {
                    if (auto st = pack_copied_dep(ag->string_val, "anim_graph", packed_anim_graphs, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            } else if (ov.field_path == "audio") {
                if (auto* u = ov.value.find("uri"); u && u->is_string() && !u->string_val.empty() &&
                    !u->string_val.starts_with("audio://")) {
                    if (auto st = pack_copied_dep(u->string_val, "audio", packed_audio, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            } else if (ov.field_path == "script") {
                if (auto* u = ov.value.find("uri"); u && u->is_string() && !u->string_val.empty()) {
                    if (auto st = pack_copied_dep(u->string_val, "script", packed_scripts, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            } else if (ov.field_path == "ai_agent") {
                if (auto* bt = ov.value.find("behavior_tree"); bt && bt->is_string() && !bt->string_val.empty()) {
                    if (auto st = pack_copied_dep(bt->string_val, "behavior_tree", packed_behavior_trees, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            } else if (ov.field_path == "particle_emitter") {
                if (auto* vu = ov.value.find("vfx_uri"); vu && vu->is_string() && !vu->string_val.empty()) {
                    if (auto st = pack_vfx_uri(vu->string_val, cur_base_dir, strip_assets_prefix); !st) return st;
                }
            }
        }
        return {};
    };

    auto pack_prefab_uri = [&](auto& self,
                               std::string& prefab_uri,
                               const std::filesystem::path& cur_base_dir,
                               bool strip_assets_prefix,
                               uint32_t depth,
                               std::vector<std::string>& active_stack) -> Status {
        if (depth > scene::kMaxPrefabDepth) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Prefab nesting depth exceeds maximum during build"));
        }
        auto src_res = resolve_scene_dep_path(prefab_uri, cur_base_dir, &db);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        const std::string canon = canonical_dep_key(*src_res);
        if (std::find(active_stack.begin(), active_stack.end(), canon) != active_stack.end()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Prefab cycle detected during build: " + canon));
        }
        auto it = packed_prefabs.find(canon);
        if (it == packed_prefabs.end()) {
            active_stack.push_back(canon);
            struct PopGuard {
                std::vector<std::string>& s;
                ~PopGuard() { s.pop_back(); }
            } guard{active_stack};

            auto loaded = scene::load_stprefab(*src_res);
            if (!loaded) {
                return std::unexpected(loaded.error());
            }
            scene::PrefabDocument pdoc = std::move(*loaded);
            scene::ensure_prefab_entity_ids(pdoc);
            const std::filesystem::path prefab_dir = src_res->parent_path();

            if (!pdoc.base_uri.empty()) {
                if (auto st = self(self, pdoc.base_uri, prefab_dir, true, depth + 1, active_stack); !st) {
                    return st;
                }
            }
            for (scene::PrefabOverride& ov : pdoc.base_overrides) {
                if (auto st = pack_override_assets(ov, prefab_dir, true); !st) return st;
            }
            for (scene::SceneEntity& pe : pdoc.entities) {
                if (auto st = pack_entity_assets(pe, prefab_dir, true); !st) return st;
            }
            for (scene::ScenePrefabInstance& npi : pdoc.prefab_instances) {
                if (auto st = self(self, npi.prefab_uri, prefab_dir, true, depth + 1, active_stack); !st) {
                    return st;
                }
                for (scene::PrefabOverride& ov : npi.overrides) {
                    if (auto st = pack_override_assets(ov, prefab_dir, true); !st) return st;
                }
            }

            const uint64_t pid = fnv1a_64("prefab:" + canon);
            const std::string safe_stem = sanitize_filename(src_res->stem().string());
            const std::string filename = std::format("{}_{:016x}.stprefab", safe_stem, pid);
            const std::string rel_path = "assets/" + filename;
            if (auto st = scene::save_stprefab(assets_dir / filename, pdoc); !st) {
                return st;
            }
            std::error_code sz_ec;
            const uint64_t fsz = std::filesystem::file_size(assets_dir / filename, sz_ec);
            const assets::AssetRecord* db_rec = db.find_by_path(*src_res);

            PackedAssetInfo info{};
            info.id = pid;
            info.uuid = db_rec ? db_rec->uuid.to_string() : std::string{};
            info.type = "prefab";
            info.source_uri = prefab_uri;
            info.packed_rel_path = rel_path;
            info.content_hash = db_rec ? db_rec->meta.content_hash : 0ULL;
            info.dependencies = collect_dep_uuids(db_rec);
            info.byte_size = sz_ec ? 0ULL : fsz;
            it = packed_prefabs.emplace(canon, info).first;
            packed_list.push_back(std::move(info));
            ++build_cooked_count;
        }
        prefab_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    auto pack_sequence_uri = [&](std::string& seq_uri,
                                 const std::filesystem::path& cur_base_dir,
                                 bool strip_assets_prefix) -> Status {
        if (seq_uri.empty()) return {};
        auto src_res = resolve_scene_dep_path(seq_uri, cur_base_dir, &db);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        const std::string canon = canonical_dep_key(*src_res);
        auto it = packed_sequences.find(canon);
        if (it == packed_sequences.end()) {
            auto seq_res = scene::load_stseq(*src_res);
            if (!seq_res) {
                return std::unexpected(seq_res.error());
            }
            scene::SequenceDocument packed_seq = std::move(*seq_res);
            const std::filesystem::path seq_base_dir = src_res->parent_path();

            // Pack any external audio files referenced by audio_cues (skipping proc:// URIs)
            for (scene::AudioCueKey& ac : packed_seq.audio_cues) {
                if (!ac.clip_uri.empty() && !ac.clip_uri.starts_with("proc://")) {
                    if (auto st = pack_copied_dep(ac.clip_uri, "audio", packed_audio, seq_base_dir, true); !st) {
                        return st;
                    }
                }
            }

            const assets::AssetRecord* db_rec = db.find_by_path(*src_res);
            const uint64_t seq_id = fnv1a_64("sequence:" + canon);
            const std::string safe_stem = sanitize_filename(src_res->stem().string());
            const std::string filename = std::format("{}_{:016x}.stseq", safe_stem, seq_id);
            const std::string rel_path = "assets/" + filename;

            const std::filesystem::path packed_seq_path = assets_dir / filename;
            if (auto st = scene::save_stseq(packed_seq_path, packed_seq); !st) {
                return st;
            }
            std::error_code sz_ec;
            const uint64_t seq_bytes = std::filesystem::file_size(packed_seq_path, sz_ec);

            PackedAssetInfo info{};
            info.id = seq_id;
            info.uuid = db_rec ? db_rec->uuid.to_string() : std::string{};
            info.type = "sequence";
            info.source_uri = seq_uri;
            info.packed_rel_path = rel_path;
            info.content_hash = db_rec ? db_rec->meta.content_hash : scene::compute_sequence_hash(packed_seq);
            info.format = "stseq";
            info.dependencies = collect_dep_uuids(db_rec);
            info.byte_size = sz_ec ? 0ULL : seq_bytes;
            it = packed_sequences.emplace(canon, info).first;
            packed_list.push_back(std::move(info));
            ++build_cooked_count;
        }
        seq_uri = format_packed_uri(it->second.packed_rel_path, strip_assets_prefix);
        return {};
    };

    if (!doc.settings.intro_sequence.empty()) {
        if (auto st = pack_sequence_uri(doc.settings.intro_sequence, base_dir, false); !st) {
            return st;
        }
    }

    for (scene::SceneEntity& e : doc.entities) {
        if (auto st = pack_entity_assets(e, base_dir, false); !st) {
            return st;
        }
    }

    for (scene::ScenePrefabInstance& pi : doc.prefab_instances) {
        std::vector<std::string> active_stack;
        if (auto st = pack_prefab_uri(pack_prefab_uri, pi.prefab_uri, base_dir, false, 1u, active_stack); !st) {
            return st;
        }
        for (scene::PrefabOverride& ov : pi.overrides) {
            if (auto st = pack_override_assets(ov, base_dir, false); !st) {
                return st;
            }
        }
    }

    const std::filesystem::path main_scene_out = out_dir / "main.stscene";
    if (auto st = scene::save_stscene(main_scene_out, doc); !st) {
        return st;
    }

    auto populate_file_checksums = [](const std::filesystem::path& file_path,
                                      scene::JsonValue& obj,
                                      std::string_view size_key = "byte_size",
                                      std::string_view sha_key = "sha256",
                                      std::string_view fnv_key = "fnv1a64") -> Status {
        std::error_code f_ec;
        const uint64_t f_sz = std::filesystem::file_size(file_path, f_ec);
        if (f_ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to query bundled file size '" + file_path.string() + "': " + f_ec.message()));
        }
        auto sha_res = scene::compute_file_sha256_hex(file_path);
        if (!sha_res) {
            return std::unexpected(sha_res.error());
        }
        auto fnv_res = scene::compute_file_fnv1a64(file_path);
        if (!fnv_res) {
            return std::unexpected(fnv_res.error());
        }
        obj.set(size_key, f_sz);
        obj.set(sha_key, *sha_res);
        obj.set(fnv_key, std::format("{:016x}", *fnv_res));
        return {};
    };

    scene::JsonValue manifest = scene::JsonValue::make_object();
    manifest.set("scene", doc.name);
    manifest.set("schema_version", doc.schema_version);
    manifest.set("main_scene", "main.stscene");
    if (auto st = populate_file_checksums(
            main_scene_out, manifest, "main_scene_size", "main_scene_sha256", "main_scene_fnv1a64"); !st) {
        return st;
    }
    manifest.set("entity_count", static_cast<uint64_t>(doc.entities.size()));
    manifest.set("prefab_instance_count", static_cast<uint64_t>(doc.prefab_instances.size()));
    manifest.set("camera_count", static_cast<uint64_t>(doc.cameras.size()));
    manifest.set("light_count", static_cast<uint64_t>(doc.lights.size()));
    manifest.set("compression", options.compression_override
        ? std::string(assets::texture_compression_to_string(*options.compression_override))
        : std::string("per_asset"));

    scene::JsonValue cstats = scene::JsonValue::make_object();
    cstats.set("cooked_count", static_cast<uint64_t>(build_cooked_count));
    cstats.set("skipped_up_to_date", static_cast<uint64_t>(build_skipped_count));
    cstats.set("total_packed", static_cast<uint64_t>(packed_list.size()));
    cstats.set("incremental", !effective_force_recook);
    const uint64_t total_cook_ops = static_cast<uint64_t>(build_cooked_count) + static_cast<uint64_t>(build_skipped_count);
    const double hit_rate = (total_cook_ops > 0ULL)
        ? (static_cast<double>(build_skipped_count) / static_cast<double>(total_cook_ops))
        : 0.0;
    cstats.set("cache_hit_rate", hit_rate);
    manifest.set("cook_stats", std::move(cstats));

    if (dep_graph) {
        scene::JsonValue dg = scene::JsonValue::make_object();
        dg.set("node_count", static_cast<uint64_t>(dep_graph->node_count()));
        dg.set("reachable_node_count", static_cast<uint64_t>(dep_graph->reachable_topological_order().size()));
        dg.set("edge_count", static_cast<uint64_t>(dep_graph->edge_count()));
        dg.set("cycle_count", static_cast<uint64_t>(dep_graph->diagnostics().cycles.size()));
        dg.set("missing_dependency_count", static_cast<uint64_t>(dep_graph->diagnostics().missing_dependencies.size()));
        dg.set("orphan_count", static_cast<uint64_t>(dep_graph->diagnostics().orphan_assets.size()));
        if (!dep_graph->root_uris().empty()) {
            if (const auto* rnode = dep_graph->find_node(dep_graph->root_uris().front())) {
                dg.set("root_uri", rnode->uri);
                dg.set("root_content_sha256", rnode->content_sha256);
                dg.set("root_transitive_sha256", rnode->transitive_sha256);
            }
        }
        manifest.set("dependency_graph", std::move(dg));
    }

    scene::JsonValue assets_arr = scene::JsonValue::make_array();
    for (const PackedAssetInfo& a : packed_list) {
        scene::JsonValue item = scene::JsonValue::make_object();
        item.set("id", std::format("{:016x}", a.id));
        if (!a.uuid.empty()) {
            item.set("uuid", a.uuid);
        }
        item.set("type", a.type);
        item.set("source_uri", a.source_uri);
        item.set("packed_path", a.packed_rel_path);
        if (a.content_hash != 0) {
            item.set("content_hash", std::format("{:016x}", a.content_hash));
        }
        if (a.settings_hash != 0) {
            item.set("settings_hash", std::format("{:016x}", a.settings_hash));
        }
        if (dep_graph) {
            const assets::AssetDependencyNode* gnode = !a.uuid.empty()
                ? dep_graph->find_node(a.uuid)
                : nullptr;
            if (!gnode && !a.source_uri.empty()) {
                gnode = dep_graph->find_node(a.source_uri);
                if (!gnode && !base_dir.empty()) {
                    std::string_view raw_su = a.source_uri;
                    if (raw_su.starts_with("file://")) raw_su.remove_prefix(7u);
                    const std::filesystem::path resolved_su = base_dir / std::filesystem::path(raw_su);
                    gnode = dep_graph->find_node(resolved_su.generic_string());
                }
            }
            if (gnode) {
                item.set("content_sha256", gnode->content_sha256);
                item.set("import_settings_sha256", gnode->import_settings_sha256);
                item.set("transitive_sha256", gnode->transitive_sha256);
            }
        }
        if (!a.format.empty()) {
            item.set("format", a.format);
        }
        if (!a.dependencies.empty()) {
            scene::JsonValue dep_arr = scene::JsonValue::make_array();
            for (const std::string& dep_u : a.dependencies) {
                dep_arr.push_back(dep_u);
            }
            item.set("dependencies", std::move(dep_arr));
        }
        if (a.type == "mesh") {
            item.set("vertex_count", a.vertex_count);
            item.set("index_count", a.index_count);
        } else if (a.type == "texture") {
            item.set("width", a.width);
            item.set("height", a.height);
            item.set("mip_levels", a.mip_levels);
            item.set("srgb", a.srgb);
        }
        if (auto st = populate_file_checksums(out_dir / a.packed_rel_path, item); !st) {
            return st;
        }
        assets_arr.push_back(std::move(item));
    }
    manifest.set("assets", std::move(assets_arr));

    if (do_deploy) {
        // 1. Discover & bundle runtime executable (bin/stratum or bin/stratum.exe)
        std::filesystem::path resolved_runtime_bin;
        if (options.bundle_runtime) {
            if (!options.runtime_binary.empty()) {
                std::error_code r_ec;
                if (!std::filesystem::is_regular_file(options.runtime_binary, r_ec) || r_ec) {
                    return std::unexpected(make_error(
                        ErrorCode::NotFound,
                        "Specified --runtime-bin does not exist: " + options.runtime_binary.string()));
                }
                resolved_runtime_bin = options.runtime_binary;
            } else {
                const std::string exe_name = std::string("stratum") + std::string(core::os_executable_extension());
                const std::filesystem::path self_exe = core::os_executable_path();
                std::vector<std::filesystem::path> bin_candidates;
                if (!self_exe.empty() && to_lower_ascii(self_exe.stem().string()) == "stratum") {
                    bin_candidates.push_back(self_exe);
                }
                if (const char* env_bin = std::getenv("STRATUM_BIN"); env_bin != nullptr && env_bin[0] != '\0') {
                    bin_candidates.emplace_back(env_bin);
                }
                if (!self_exe.empty() && self_exe.has_parent_path()) {
                    const std::filesystem::path ed = self_exe.parent_path();
                    bin_candidates.push_back(ed / exe_name);
                    if (ed.has_parent_path()) {
                        const std::filesystem::path p1 = ed.parent_path();
                        bin_candidates.push_back(p1 / "cli" / exe_name);
                        bin_candidates.push_back(p1 / "bin" / exe_name);
                        if (p1.has_parent_path()) {
                            const std::filesystem::path p2 = p1.parent_path();
                            bin_candidates.push_back(p2 / "src" / "cli" / exe_name);
                            bin_candidates.push_back(p2 / "src" / "cli" / ed.filename() / exe_name);
                            bin_candidates.push_back(p2 / "bin" / exe_name);
                            if (p2.has_parent_path()) {
                                const std::filesystem::path p3 = p2.parent_path();
                                bin_candidates.push_back(p3 / "src" / "cli" / exe_name);
                                bin_candidates.push_back(p3 / "src" / "cli" / ed.filename() / exe_name);
                            }
                        }
                    }
                }
                const std::filesystem::path path_found = core::os_find_executable("stratum");
                if (!path_found.empty()) {
                    bin_candidates.push_back(path_found);
                }
                for (const std::filesystem::path& cand : bin_candidates) {
                    std::error_code c_ec;
                    if (!cand.empty() && std::filesystem::is_regular_file(cand, c_ec) && !c_ec) {
                        resolved_runtime_bin = cand;
                        break;
                    }
                }
            }
        }

        scene::JsonValue binaries_arr = scene::JsonValue::make_array();
        if (!resolved_runtime_bin.empty()) {
            const std::filesystem::path bin_out_dir = out_dir / "bin";
            std::error_code b_ec;
            std::filesystem::create_directories(bin_out_dir, b_ec);
            if (b_ec) {
                return std::unexpected(make_error(
                    ErrorCode::IoError, "Failed to create bundle bin directory: " + b_ec.message()));
            }
            const std::string bin_fname = resolved_runtime_bin.filename().string();
            const std::filesystem::path dst_bin = bin_out_dir / bin_fname;
            if (auto sz = copy_packed_file(resolved_runtime_bin, dst_bin); !sz) {
                return std::unexpected(sz.error());
            }
            if (auto st = core::os_set_executable_permission(dst_bin); !st) {
                return st;
            }
            scene::JsonValue bitem = scene::JsonValue::make_object();
            bitem.set("path", "bin/" + bin_fname);
            bitem.set("role", "runtime");
            bitem.set("platform", std::string(core::os_platform_name()));
            if (auto st = populate_file_checksums(dst_bin, bitem); !st) {
                return st;
            }
            binaries_arr.push_back(std::move(bitem));
        }
        manifest.set("binaries", std::move(binaries_arr));

        // 2. Discover & bundle compiled SPIR-V shaders (shaders/*.spv)
        scene::JsonValue shaders_arr = scene::JsonValue::make_array();
        if (options.bundle_shaders) {
            std::filesystem::path src_shader_dir;
            if (!options.shader_dir.empty()) {
                std::error_code s_ec;
                if (!std::filesystem::is_directory(options.shader_dir, s_ec) || s_ec) {
                    return std::unexpected(make_error(
                        ErrorCode::NotFound,
                        "Specified --shader-dir does not exist: " + options.shader_dir.string()));
                }
                src_shader_dir = options.shader_dir;
            } else {
                rhi::ShaderDiscoveryOptions sopt{};
                if (!resolved_runtime_bin.empty()) {
                    sopt.executable_path = resolved_runtime_bin;
                }
                const rhi::ShaderDirResolution sres = rhi::resolve_shader_directory(sopt, {}, true);
                src_shader_dir = sres.directory;
            }

            if (!src_shader_dir.empty()) {
                std::vector<std::filesystem::path> spv_files;
                std::error_code s_ec;
                for (const auto& entry : std::filesystem::directory_iterator(src_shader_dir, s_ec)) {
                    if (s_ec) break;
                    std::error_code fe;
                    if (entry.is_regular_file(fe) && !fe && entry.path().extension() == ".spv") {
                        spv_files.push_back(entry.path());
                    }
                }
                std::sort(spv_files.begin(), spv_files.end(), [](const auto& lhs, const auto& rhs) {
                    return lhs.filename().string() < rhs.filename().string();
                });

                if (!spv_files.empty()) {
                    const std::filesystem::path out_shader_dir = out_dir / "shaders";
                    std::filesystem::create_directories(out_shader_dir, s_ec);
                    if (s_ec) {
                        return std::unexpected(make_error(
                            ErrorCode::IoError, "Failed to create bundle shaders directory: " + s_ec.message()));
                    }
                    for (const std::filesystem::path& spv : spv_files) {
                        const std::string fname = spv.filename().string();
                        const std::filesystem::path dst_spv = out_shader_dir / fname;
                        if (auto sz = copy_packed_file(spv, dst_spv); !sz) {
                            return std::unexpected(sz.error());
                        }
                        scene::JsonValue sitem = scene::JsonValue::make_object();
                        sitem.set("path", "shaders/" + fname);
                        sitem.set("format", "spv");
                        if (auto st = populate_file_checksums(dst_spv, sitem); !st) {
                            return st;
                        }
                        shaders_arr.push_back(std::move(sitem));
                    }
                }
            }
        }
        manifest.set("shaders", std::move(shaders_arr));

        // 3. Discover & bundle native plugins (plugins/*<shared_ext>) with ABI metadata
        scene::JsonValue plugins_arr = scene::JsonValue::make_array();
        if (options.bundle_plugins) {
            std::vector<std::filesystem::path> plugin_sources;
            std::unordered_set<std::string> seen_plugin_names;
            const std::string host_ext = to_lower_ascii(core::os_shared_library_extension());

            auto add_plugin_candidate = [&](const std::filesystem::path& p) {
                std::error_code p_ec;
                if (p.empty() || !std::filesystem::is_regular_file(p, p_ec) || p_ec) {
                    return;
                }
                const std::string fname = p.filename().string();
                if (seen_plugin_names.insert(fname).second) {
                    plugin_sources.push_back(p);
                }
            };

            for (const std::filesystem::path& explicit_p : options.plugin_paths) {
                std::error_code p_ec;
                if (!std::filesystem::is_regular_file(explicit_p, p_ec) || p_ec) {
                    return std::unexpected(make_error(
                        ErrorCode::NotFound,
                        "Specified plugin does not exist: " + explicit_p.string()));
                }
                add_plugin_candidate(explicit_p);
            }

            auto scan_plugins_dir = [&](const std::filesystem::path& dir) {
                std::error_code d_ec;
                if (dir.empty() || !std::filesystem::is_directory(dir, d_ec) || d_ec) {
                    return;
                }
                std::vector<std::filesystem::path> hits;
                for (const auto& entry : std::filesystem::directory_iterator(dir, d_ec)) {
                    if (d_ec) break;
                    std::error_code f_ec;
                    if (entry.is_regular_file(f_ec) && !f_ec &&
                        to_lower_ascii(entry.path().extension().string()) == host_ext) {
                        hits.push_back(entry.path());
                    }
                }
                std::sort(hits.begin(), hits.end(), [](const auto& lhs, const auto& rhs) {
                    return lhs.filename().string() < rhs.filename().string();
                });
                for (const auto& h : hits) {
                    add_plugin_candidate(h);
                }
            };

            scan_plugins_dir(base_dir / "plugins");
            scan_plugins_dir(project_root / "plugins");
            if (plugin_sources.empty() && !project_root.empty()) {
                const std::string proj_leaf = project_root.filename().string();
                if (!proj_leaf.empty()) {
                    const std::filesystem::path probe_seeds[2] = {resolved_runtime_bin, core::os_executable_path()};
                    for (const std::filesystem::path& seed : probe_seeds) {
                        if (seed.empty() || !seed.has_parent_path()) continue;
                        std::filesystem::path probe = seed.parent_path();
                        for (int up = 0; up < 5 && !probe.empty(); ++up) {
                            scan_plugins_dir(probe / "samples" / proj_leaf / "plugins");
                            if (plugin_sources.empty()) {
                                scan_plugins_dir(probe / "samples" / proj_leaf);
                            }
                            if (!plugin_sources.empty() || probe == probe.parent_path()) {
                                break;
                            }
                            probe = probe.parent_path();
                        }
                        if (!plugin_sources.empty()) {
                            break;
                        }
                    }
                }
            }

            if (!plugin_sources.empty()) {
                const std::filesystem::path out_plugins_dir = out_dir / "plugins";
                std::error_code p_ec;
                std::filesystem::create_directories(out_plugins_dir, p_ec);
                if (p_ec) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError, "Failed to create bundle plugins directory: " + p_ec.message()));
                }
                for (const std::filesystem::path& src_p : plugin_sources) {
                    const std::string fname = src_p.filename().string();
                    const std::filesystem::path dst_p = out_plugins_dir / fname;
                    if (auto sz = copy_packed_file(src_p, dst_p); !sz) {
                        return std::unexpected(sz.error());
                    }

                    std::string plug_name = src_p.stem().string();
                    std::string plug_ver = "1.0.0";
                    uint32_t api_ver = STRATUM_PLUGIN_API_VERSION;

                    if (to_lower_ascii(dst_p.extension().string()) == host_ext) {
                        if (auto lib = core::os_load_library(dst_p); lib.has_value()) {
                            struct UnloadGuard {
                                void* h = nullptr;
                                ~UnloadGuard() { core::os_unload_library(h); }
                            } ug{*lib};
                            if (auto sym = core::os_get_symbol(*lib, "stratum_plugin_get_descriptor"); sym.has_value()) {
                                StratumPluginGetDescriptorFn get_desc = nullptr;
                                std::memcpy(&get_desc, &(*sym), sizeof(get_desc));
                                if (get_desc != nullptr) {
                                    if (const StratumPluginDesc* desc = get_desc(); desc != nullptr) {
                                        api_ver = desc->api_version;
                                        if (desc->name && desc->name[0] != '\0') {
                                            plug_name = desc->name;
                                        }
                                        if (desc->version && desc->version[0] != '\0') {
                                            plug_ver = desc->version;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    scene::JsonValue pitem = scene::JsonValue::make_object();
                    pitem.set("path", "plugins/" + fname);
                    pitem.set("name", plug_name);
                    pitem.set("version", plug_ver);
                    pitem.set("api_version", static_cast<uint64_t>(api_ver));
                    pitem.set("platform", std::string(core::os_platform_name()));
                    if (auto st = populate_file_checksums(dst_p, pitem); !st) {
                        return st;
                    }
                    plugins_arr.push_back(std::move(pitem));
                }
            }
        }
        manifest.set("plugins", std::move(plugins_arr));

        // 4. Emit cross-platform relocatable launchers (run.sh, run.bat, run.command)
        const bool emit_linux = (target_norm == "auto" || target_norm == "linux" || target_norm == "all");
        const bool emit_windows = (target_norm == "auto" || target_norm == "windows" || target_norm == "all");
        const bool emit_macos = (target_norm == "macos" || target_norm == "all");

        constexpr std::string_view kPosixLauncher =
            "#!/usr/bin/env sh\n"
            "set -eu\n"
            "SCRIPT_DIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\n"
            "if [ -d \"$SCRIPT_DIR/shaders\" ]; then\n"
            "    export STRATUM_SHADER_DIR=\"$SCRIPT_DIR/shaders\"\n"
            "fi\n"
            "if [ -x \"$SCRIPT_DIR/bin/stratum\" ]; then\n"
            "    RUNNER=\"$SCRIPT_DIR/bin/stratum\"\n"
            "elif [ -x \"$SCRIPT_DIR/stratum\" ]; then\n"
            "    RUNNER=\"$SCRIPT_DIR/stratum\"\n"
            "elif [ -n \"${STRATUM_BIN:-}\" ]; then\n"
            "    RUNNER=\"$STRATUM_BIN\"\n"
            "elif command -v stratum >/dev/null 2>&1; then\n"
            "    RUNNER=\"$(command -v stratum)\"\n"
            "else\n"
            "    echo \"Error: stratum executable not found. Set STRATUM_BIN or add stratum to PATH.\" >&2\n"
            "    exit 1\n"
            "fi\n"
            "exec \"$RUNNER\" run \"$SCRIPT_DIR/main.stscene\" \"$@\"\n";

        constexpr std::string_view kRunBat =
            "@echo off\r\n"
            "setlocal\r\n"
            "set \"SCRIPT_DIR=%~dp0\"\r\n"
            "if exist \"%SCRIPT_DIR%shaders\" (\r\n"
            "    set \"STRATUM_SHADER_DIR=%SCRIPT_DIR%shaders\"\r\n"
            ")\r\n"
            "if exist \"%SCRIPT_DIR%bin\\stratum.exe\" (\r\n"
            "    set \"RUNNER=%SCRIPT_DIR%bin\\stratum.exe\"\r\n"
            ") else if exist \"%SCRIPT_DIR%stratum.exe\" (\r\n"
            "    set \"RUNNER=%SCRIPT_DIR%stratum.exe\"\r\n"
            ") else if defined STRATUM_BIN (\r\n"
            "    set \"RUNNER=%STRATUM_BIN%\"\r\n"
            ") else (\r\n"
            "    set \"RUNNER=stratum.exe\"\r\n"
            ")\r\n"
            "\"%RUNNER%\" run \"%SCRIPT_DIR%main.stscene\" %*\r\n"
            "exit /b %ERRORLEVEL%\r\n";

        scene::JsonValue launchers = scene::JsonValue::make_array();
        scene::JsonValue launcher_entries = scene::JsonValue::make_array();

        if (emit_linux) {
            const std::filesystem::path sh_path = out_dir / "run.sh";
            if (auto st = write_text_file(sh_path, kPosixLauncher); !st) {
                return st;
            }
            if (auto st = core::os_set_executable_permission(sh_path); !st) {
                return st;
            }
            launchers.push_back("run.sh");
            scene::JsonValue le = scene::JsonValue::make_object();
            le.set("path", "run.sh");
            le.set("platform", "linux");
            if (auto st = populate_file_checksums(sh_path, le); !st) {
                return st;
            }
            launcher_entries.push_back(std::move(le));
        }
        if (emit_windows) {
            const std::filesystem::path bat_path = out_dir / "run.bat";
            if (auto st = write_text_file(bat_path, kRunBat); !st) {
                return st;
            }
            launchers.push_back("run.bat");
            scene::JsonValue le = scene::JsonValue::make_object();
            le.set("path", "run.bat");
            le.set("platform", "windows");
            if (auto st = populate_file_checksums(bat_path, le); !st) {
                return st;
            }
            launcher_entries.push_back(std::move(le));
        }
        if (emit_macos) {
            const std::filesystem::path cmd_path = out_dir / "run.command";
            if (auto st = write_text_file(cmd_path, kPosixLauncher); !st) {
                return st;
            }
            if (auto st = core::os_set_executable_permission(cmd_path); !st) {
                return st;
            }
            launchers.push_back("run.command");
            scene::JsonValue le = scene::JsonValue::make_object();
            le.set("path", "run.command");
            le.set("platform", "macos");
            if (auto st = populate_file_checksums(cmd_path, le); !st) {
                return st;
            }
            launcher_entries.push_back(std::move(le));
        }

        scene::JsonValue deploy_obj = scene::JsonValue::make_object();
        deploy_obj.set("enabled", true);
        deploy_obj.set("host_platform", std::string(core::os_platform_name()));
        deploy_obj.set("target", target_norm);
        deploy_obj.set("relocatable", true);
        deploy_obj.set("checksum_algorithm", "sha256+fnv1a64");
        deploy_obj.set("launchers", std::move(launchers));
        deploy_obj.set("launcher_entries", std::move(launcher_entries));
        manifest.set("deployment", std::move(deploy_obj));
    }

    return write_text_file(out_dir / "manifest.json", scene::dump_json(manifest, 2));
}

scene::DeployVerifyReport cmd_deploy_verify(const scene::DeployVerifyOptions& options) {
    return scene::verify_deployment_bundle(options);
}

Result<assets::CookReport> cmd_cook(const std::filesystem::path& scene_path,
                                    const assets::CookOptions& options) {
    const std::filesystem::path root = resolve_project_root_for_scene(scene_path);

    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    db.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    if (auto st = db.scan(root, true); !st) {
        return std::unexpected(st.error());
    }

    const assets::AssetRecord* scene_rec = db.find_by_path(scene_path);
    if (!scene_rec) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Scene not found in AssetDatabase: " + scene_path.string()));
    }

    assets::CookOptions eff = options;
    core::JobSystem local_jobs;
    if (!eff.job_system) {
        eff.job_system = &local_jobs;
    }
    assets::AssetCooker cooker;
    return cooker.cook_scene(db, scene_rec->uuid, eff);
}

Result<assets::IncrementalCookReport> cmd_cook_incremental(
    const assets::IncrementalCookConfig& config) {
    assets::IncrementalCookConfig eff = config;
    core::JobSystem local_jobs;
    if (!eff.job_system) {
        eff.job_system = &local_jobs;
    }
    return assets::cook_incremental(eff);
}

int run_cook_cli(int argc, char** argv) {
    bool json_out = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--json") {
            json_out = true;
            break;
        }
    }

    struct LogStderrGuard {
        bool prev = false;
        bool active = false;
        explicit LogStderrGuard(bool on)
            : prev(stratum::is_log_stderr_only()), active(on) {
            if (active) stratum::set_log_stderr_only(true);
        }
        ~LogStderrGuard() noexcept {
            if (active) stratum::set_log_stderr_only(prev);
        }
    } log_guard{json_out};

    auto graph_to_json_obj = [](const assets::AssetDependencyGraph& graph,
                                bool include_orphans_list) -> scene::JsonValue {
        scene::JsonValue g = scene::JsonValue::make_object();
        g.set("node_count", static_cast<uint64_t>(graph.node_count()));
        g.set("reachable_node_count", static_cast<uint64_t>(graph.reachable_topological_order().size()));
        g.set("root_count", static_cast<uint64_t>(graph.root_uris().size()));
        g.set("edge_count", static_cast<uint64_t>(graph.edge_count()));
        g.set("has_cycles", graph.diagnostics().has_cycles());
        g.set("cycle_count", static_cast<uint64_t>(graph.diagnostics().cycles.size()));

        scene::JsonValue cyc_arr = scene::JsonValue::make_array();
        for (const auto& c : graph.diagnostics().cycles) {
            scene::JsonValue p_arr = scene::JsonValue::make_array();
            for (const std::string& step : c.path) {
                p_arr.push_back(step);
            }
            cyc_arr.push_back(std::move(p_arr));
        }
        g.set("cycles", std::move(cyc_arr));

        g.set("missing_dependency_count",
              static_cast<uint64_t>(graph.diagnostics().missing_dependencies.size()));
        scene::JsonValue miss_arr = scene::JsonValue::make_array();
        for (const auto& m : graph.diagnostics().missing_dependencies) {
            scene::JsonValue mj = scene::JsonValue::make_object();
            mj.set("referencing_uri", m.referencing_uri);
            mj.set("field", m.field);
            mj.set("missing_uri", m.missing_uri);
            miss_arr.push_back(std::move(mj));
        }
        g.set("missing_dependencies", std::move(miss_arr));

        g.set("orphan_count", static_cast<uint64_t>(graph.diagnostics().orphan_assets.size()));
        if (include_orphans_list) {
            scene::JsonValue orph_arr = scene::JsonValue::make_array();
            for (const std::string& o : graph.diagnostics().orphan_assets) {
                orph_arr.push_back(o);
            }
            g.set("orphans", std::move(orph_arr));
        }

        scene::JsonValue topo_arr = scene::JsonValue::make_array();
        for (const std::string& t : graph.reachable_topological_order()) {
            topo_arr.push_back(t);
        }
        g.set("topological_order", std::move(topo_arr));
        return g;
    };

    auto emit_error = [&](ErrorCode code,
                          const std::string& message,
                          int rc,
                          const assets::AssetDependencyGraph* opt_graph = nullptr,
                          bool include_orphans_list = false) -> int {
        if (json_out) {
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", false);
            root.set("error_code", std::string(to_string(code)));
            root.set("error", message);
            if (opt_graph != nullptr) {
                root.set("graph", graph_to_json_obj(*opt_graph, include_orphans_list));
            }
            root.set("live_bytes", MemoryTracker::total_live_bytes());
            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::fprintf(stderr, "cook failed (%.*s): %s\n",
                         static_cast<int>(to_string(code).size()),
                         to_string(code).data(),
                         message.c_str());
        }
        return rc;
    };

    assets::IncrementalCookConfig cfg{};
    bool check_deps = false;
    bool find_orphans = false;
    std::string reverse_deps_uri;
    bool out_specified = false;
    bool cache_specified = false;

    auto need_val = [&](int& idx, std::string_view flag, std::string& err_out) -> const char* {
        if (idx + 1 >= argc) {
            err_out = "Missing value for " + std::string(flag);
            return nullptr;
        }
        return argv[++idx];
    };

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        std::string parse_err;
        if (arg == "--help" || arg == "-h") {
            std::printf(
                "Usage: stratum cook [scene.stscene] [options]\n"
                "  --project <dir>               Project root directory (inferred from --scene if omitted)\n"
                "  --scene <path>                Root scene/asset (.stscene/.stworld/.stpartition) (repeatable)\n"
                "  --out <dir>                   Output directory for self-contained cooked bundle\n"
                "  --cache-dir <dir>             Persistent cook_manifest.json cache directory (alias: --cache)\n"
                "  --incremental                 Reuse up-to-date cooked artifacts (default)\n"
                "  --clean                       Force full clean rebuild (alias: --force)\n"
                "  --check-deps                  Validate dependency graph (cycles & missing refs)\n"
                "  --find-orphans                Report project asset files unreachable from root scenes\n"
                "  --reverse-deps <uri>          Report direct and transitive reverse dependents of <uri>\n"
                "  --dry-run                     Plan incremental cook without writing files to disk\n"
                "  --strict                      Exit non-zero on missing dependencies, cycles, or cook errors\n"
                "  --compress <none|bc1|bc3|bc5> Optional texture compression override\n"
                "  --plugin <path>               Load Stratum plugin shared library (repeatable)\n"
                "  --json                        Emit pure JSON to stdout (routes engine logs to stderr)\n");
            return 0;
        } else if (arg == "--project") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            cfg.project_root = v;
        } else if (arg == "--scene") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            cfg.root_scenes.emplace_back(v);
        } else if (arg == "--out") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            cfg.out_dir = v;
            out_specified = true;
        } else if (arg == "--cache-dir" || arg == "--cache") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            cfg.cache_dir = v;
            cache_specified = true;
        } else if (arg == "--incremental") {
            cfg.incremental = true;
        } else if (arg == "--clean" || arg == "--force") {
            cfg.clean = true;
            cfg.incremental = false;
        } else if (arg == "--check-deps") {
            check_deps = true;
        } else if (arg == "--find-orphans") {
            find_orphans = true;
        } else if (arg == "--reverse-deps") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            reverse_deps_uri = v;
        } else if (arg == "--dry-run") {
            cfg.dry_run = true;
        } else if (arg == "--strict") {
            cfg.strict = true;
        } else if (arg == "--compress" || arg == "--compression") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            auto comp = assets::parse_texture_compression(v);
            if (!comp) return emit_error(comp.error().code, comp.error().message, 2);
            cfg.compression_override = *comp;
        } else if (arg == "--plugin") {
            const char* v = need_val(i, arg, parse_err);
            if (!v) return emit_error(ErrorCode::InvalidArgument, parse_err, 2);
            (void)v; // handled by stratum main() before invoking run_cook_cli
        } else if (arg == "--json") {
            json_out = true;
        } else if (!arg.empty() && arg.front() == '-') {
            return emit_error(ErrorCode::InvalidArgument,
                              "Unknown flag for cook: " + std::string(arg), 2);
        } else {
            cfg.root_scenes.emplace_back(arg);
        }
    }

    if (cfg.project_root.empty() && cfg.root_scenes.empty()) {
        return emit_error(ErrorCode::InvalidArgument,
                          "cook requires --scene <path>, <scene.stscene>, or --project <dir>", 2);
    }

    const bool analyze_only = !out_specified && !cache_specified && !cfg.dry_run && !cfg.clean &&
                              (check_deps || find_orphans || !reverse_deps_uri.empty());

    if (analyze_only) {
        assets::DependencyGraphBuildOptions gopts{};
        gopts.project_root = cfg.project_root;
        gopts.root_assets = cfg.root_scenes;
        gopts.scan_project_for_orphans = true;
        gopts.auto_discover_scenes_if_empty = true;
        gopts.compression_override = cfg.compression_override;

        auto gres = assets::AssetDependencyGraph::build(gopts);
        if (!gres) {
            return emit_error(gres.error().code, gres.error().message, 1);
        }

        const assets::AssetDependencyGraph& graph = *gres;
        bool ok = true;
        ErrorCode err_code = ErrorCode::Ok;
        std::string err_msg;

        if (graph.diagnostics().has_cycles()) {
            ok = false;
            err_code = ErrorCode::ValidationError;
            std::ostringstream cs;
            cs << "Dependency cycle detected: ";
            const auto& cp = graph.diagnostics().cycles.front().path;
            for (size_t k = 0u; k < cp.size(); ++k) {
                if (k > 0u) cs << " -> ";
                cs << cp[k];
            }
            err_msg = cs.str();
        } else if (cfg.strict && graph.diagnostics().has_missing_dependencies()) {
            ok = false;
            err_code = ErrorCode::NotFound;
            const auto& fm = graph.diagnostics().missing_dependencies.front();
            err_msg = std::format("Missing asset dependency: '{}' field '{}' references '{}'",
                                  fm.referencing_uri, fm.field, fm.missing_uri);
        }

        const assets::AssetDependencyNode* rev_node = nullptr;
        std::vector<std::string> direct_rev;
        std::vector<std::string> trans_rev;
        if (!reverse_deps_uri.empty()) {
            rev_node = graph.find_node(reverse_deps_uri);
            if (rev_node) {
                direct_rev = graph.reverse_dependents(rev_node->uri);
                trans_rev = graph.transitive_dependents(rev_node->uri);
            } else if (cfg.strict && ok) {
                ok = false;
                err_code = ErrorCode::NotFound;
                err_msg = "Asset URI not found in dependency graph for --reverse-deps: " + reverse_deps_uri;
            }
        }

        if (json_out) {
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", ok);
            root.set("mode", "analyze");
            root.set("project_root", graph.project_root().generic_string());
            root.set("strict", cfg.strict);
            if (!ok) {
                root.set("error_code", std::string(to_string(err_code)));
                root.set("error", err_msg);
            }
            root.set("graph", graph_to_json_obj(graph, true));
            if (!reverse_deps_uri.empty()) {
                scene::JsonValue rj = scene::JsonValue::make_object();
                rj.set("query", reverse_deps_uri);
                rj.set("found", rev_node != nullptr);
                rj.set("target_uri", rev_node ? rev_node->uri : std::string{});
                scene::JsonValue d_arr = scene::JsonValue::make_array();
                for (const std::string& s : direct_rev) d_arr.push_back(s);
                rj.set("direct_dependents", std::move(d_arr));
                scene::JsonValue t_arr = scene::JsonValue::make_array();
                for (const std::string& s : trans_rev) t_arr.push_back(s);
                rj.set("transitive_dependents", std::move(t_arr));
                root.set("reverse_deps", std::move(rj));
            }
            root.set("live_bytes", MemoryTracker::total_live_bytes());
            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            if (!ok) {
                std::fprintf(stderr, "cook check failed: %s\n", err_msg.c_str());
            } else {
                std::printf("Dependency graph OK: nodes=%zu, edges=%zu, cycles=%zu, missing=%zu, orphans=%zu\n",
                            graph.node_count(),
                            graph.edge_count(),
                            graph.diagnostics().cycles.size(),
                            graph.diagnostics().missing_dependencies.size(),
                            graph.diagnostics().orphan_assets.size());
            }
            if (find_orphans) {
                for (const std::string& o : graph.diagnostics().orphan_assets) {
                    std::printf("  orphan: %s\n", o.c_str());
                }
            }
            if (!reverse_deps_uri.empty()) {
                std::printf("Reverse dependents of '%s' (%zu direct, %zu transitive):\n",
                            rev_node ? rev_node->uri.c_str() : reverse_deps_uri.c_str(),
                            direct_rev.size(), trans_rev.size());
                for (const std::string& t : trans_rev) {
                    std::printf("  <- %s\n", t.c_str());
                }
            }
        }
        return ok ? 0 : 1;
    }

    // Full incremental / clean / dry-run cook path
    cfg.scan_orphans = true;
    int exit_rc = 0;
    std::string rendered_output;

    {
        auto res = cmd_cook_incremental(cfg);
        if (!res) {
            return emit_error(res.error().code, res.error().message, 1);
        }

        const assets::IncrementalCookReport& rep = *res;
        bool ok = rep.ok;
        ErrorCode err_code = rep.error_code;
        std::string err_msg = rep.error_message;

        const assets::AssetDependencyNode* rev_node = nullptr;
        std::vector<std::string> direct_rev;
        std::vector<std::string> trans_rev;
        if (!reverse_deps_uri.empty()) {
            rev_node = rep.graph.find_node(reverse_deps_uri);
            if (rev_node) {
                direct_rev = rep.graph.reverse_dependents(rev_node->uri);
                trans_rev = rep.graph.transitive_dependents(rev_node->uri);
            } else if (cfg.strict && ok) {
                ok = false;
                err_code = ErrorCode::NotFound;
                err_msg = "Asset URI not found in dependency graph for --reverse-deps: " + reverse_deps_uri;
            }
        }

        exit_rc = ok ? 0 : 1;

        if (json_out) {
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", ok);
            root.set("mode", rep.dry_run ? "dry_run" : "cook");
            root.set("project_root", rep.project_root.generic_string());
            root.set("out_dir", rep.out_dir.generic_string());
            root.set("cache_dir", rep.cache_dir.generic_string());
            root.set("manifest_path", rep.manifest_path.generic_string());
            root.set("incremental", rep.incremental);
            root.set("clean", rep.clean);
            root.set("dry_run", rep.dry_run);
            root.set("strict", cfg.strict);
            root.set("cooker_abi_version", static_cast<uint64_t>(assets::kCookerAbiVersion));
            root.set("manifest_quarantined", rep.manifest_quarantined);
            if (!ok) {
                root.set("error_code", std::string(to_string(err_code)));
                root.set("error", err_msg);
            }
            root.set("total_assets", static_cast<uint64_t>(rep.stats.total_assets));
            root.set("cooked_count", static_cast<uint64_t>(rep.stats.cooked_count));
            root.set("cache_hits", static_cast<uint64_t>(rep.stats.cache_hits));
            root.set("skipped_up_to_date", static_cast<uint64_t>(rep.stats.skipped_up_to_date));
            root.set("failed_count", static_cast<uint64_t>(rep.stats.failed_count));
            root.set("total_cooked_bytes", rep.stats.total_cooked_bytes);
            root.set("cache_hit_rate", rep.stats.cache_hit_rate);
            root.set("elapsed_ms", rep.stats.elapsed_ms);

            root.set("graph", graph_to_json_obj(rep.graph, find_orphans || check_deps));

            if (!reverse_deps_uri.empty()) {
                scene::JsonValue rj = scene::JsonValue::make_object();
                rj.set("query", reverse_deps_uri);
                rj.set("found", rev_node != nullptr);
                rj.set("target_uri", rev_node ? rev_node->uri : std::string{});
                scene::JsonValue d_arr = scene::JsonValue::make_array();
                for (const std::string& s : direct_rev) d_arr.push_back(s);
                rj.set("direct_dependents", std::move(d_arr));
                scene::JsonValue t_arr = scene::JsonValue::make_array();
                for (const std::string& s : trans_rev) t_arr.push_back(s);
                rj.set("transitive_dependents", std::move(t_arr));
                root.set("reverse_deps", std::move(rj));
            }

            scene::JsonValue assets_arr = scene::JsonValue::make_array();
            for (const auto& item : rep.items) {
                scene::JsonValue aj = scene::JsonValue::make_object();
                aj.set("asset_id", item.entry.asset_id);
                aj.set("uri", item.entry.uri);
                aj.set("type", std::string(assets::asset_type_to_string(item.entry.type)));
                aj.set("content_sha256", item.entry.content_sha256);
                aj.set("import_settings_sha256", item.entry.import_settings_sha256);
                aj.set("transitive_sha256", item.entry.transitive_sha256);
                aj.set("cooked_rel_path", item.entry.cooked_rel_path);
                aj.set("cooked_sha256", item.entry.cooked_sha256);
                aj.set("cooked_bytes", item.entry.cooked_bytes);
                aj.set("cache_hit", item.cache_hit);
                aj.set("reason", std::string(assets::incremental_cook_reason_to_string(item.reason)));
                assets_arr.push_back(std::move(aj));
            }
            root.set("assets", std::move(assets_arr));
            root.set("live_bytes", MemoryTracker::total_live_bytes());
            rendered_output = scene::dump_json(root, 2);
        } else if (!ok) {
            std::fprintf(stderr, "cook failed: %s\n", err_msg.c_str());
        } else {
            std::ostringstream oss;
            oss << (rep.dry_run ? "[dry-run] " : "")
                << "Cooked " << rep.stats.cooked_count
                << ", cached " << rep.stats.cache_hits
                << " (total " << rep.stats.total_assets
                << ", " << rep.stats.total_cooked_bytes << " bytes, "
                << std::format("{:.1f}% hit rate, {:.2f} ms",
                               rep.stats.cache_hit_rate * 100.0, rep.stats.elapsed_ms)
                << ") -> " << rep.out_dir.string();
            if (find_orphans) {
                oss << "\nOrphans (" << rep.graph.diagnostics().orphan_assets.size() << "):";
                for (const std::string& o : rep.graph.diagnostics().orphan_assets) {
                    oss << "\n  " << o;
                }
            }
            if (!reverse_deps_uri.empty()) {
                oss << "\nReverse dependents of '"
                    << (rev_node ? rev_node->uri : reverse_deps_uri)
                    << "' (" << direct_rev.size() << " direct, " << trans_rev.size() << " transitive):";
                for (const std::string& t : trans_rev) {
                    oss << "\n  <- " << t;
                }
            }
            rendered_output = oss.str();
        }
    }

    if (!rendered_output.empty()) {
        std::fwrite(rendered_output.data(), 1, rendered_output.size(), stdout);
        std::fputc('\n', stdout);
    }

    const uint64_t live_after = MemoryTracker::total_live_bytes();
    if (live_after != 0ULL) {
        std::fprintf(stderr, "Memory leak detected after cook: %llu bytes live\n",
                     static_cast<unsigned long long>(live_after));
        return 1;
    }
    return exit_rc;
}

Result<scene::GltfImportResult> cmd_import(const std::filesystem::path& input_path,
                                           const scene::GltfImportOptions& options) {
    return scene::import_gltf_asset(input_path, options);
}

Result<assets::GltfExportResult> cmd_export(const std::filesystem::path& scene_path,
                                            const std::filesystem::path& output_path,
                                            const assets::GltfExportOptions& options) {
    return assets::export_scene_to_glb(scene_path, output_path, options);
}

Result<scene::PartitionResult> cmd_partition(const std::filesystem::path& scene_path,
                                             const std::filesystem::path& out_dir,
                                             const scene::PartitionOptions& options) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return scene::partition_scene_to_grid(*doc_res, scene_path.parent_path(), out_dir, options);
}

Result<std::string> cmd_assets_scan(const std::filesystem::path& dir, bool json_output) {
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    db.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    if (auto st = db.scan(dir, true); !st) {
        return std::unexpected(st.error());
    }

    const auto list = db.list_all();
    if (json_output) {
        scene::JsonValue root = scene::JsonValue::make_object();
        root.set("root", db.project_root().generic_string());
        root.set("asset_count", static_cast<uint64_t>(list.size()));
        scene::JsonValue arr = scene::JsonValue::make_array();
        for (const assets::AssetRecord* rec : list) {
            scene::JsonValue o = scene::JsonValue::make_object();
            o.set("uuid", rec->uuid.to_string());
            o.set("type", std::string(assets::asset_type_to_string(rec->type)));
            o.set("path", rec->rel_path);
            o.set("content_hash", std::format("{:016x}", rec->meta.content_hash));
            o.set("settings_hash", std::format("{:016x}", rec->meta.settings_hash));
            o.set("dependencies", static_cast<uint64_t>(rec->dependencies.size()));
            o.set("dependents", static_cast<uint64_t>(rec->dependents.size()));
            arr.push_back(std::move(o));
        }
        root.set("assets", std::move(arr));
        return scene::dump_json(root, 2);
    }

    std::ostringstream oss;
    oss << "Scanned " << list.size() << " assets under " << db.project_root().generic_string() << "\n";
    for (const assets::AssetRecord* rec : list) {
        oss << "  [" << assets::asset_type_to_string(rec->type) << "] "
            << rec->rel_path << "  uuid=" << rec->uuid.to_string()
            << "  deps=" << rec->dependencies.size() << "\n";
    }
    return oss.str();
}

Result<std::string> cmd_assets_list(const std::filesystem::path& dir,
                                    std::optional<assets::AssetType> filter,
                                    bool json_output) {
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    db.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    if (auto st = db.scan(dir, false); !st) {
        return std::unexpected(st.error());
    }

    const auto list = db.list_all(filter);
    if (json_output) {
        scene::JsonValue arr = scene::JsonValue::make_array();
        for (const assets::AssetRecord* rec : list) {
            scene::JsonValue o = scene::JsonValue::make_object();
            o.set("uuid", rec->uuid.to_string());
            o.set("type", std::string(assets::asset_type_to_string(rec->type)));
            o.set("path", rec->rel_path);
            if (rec->type == assets::AssetType::Texture) {
                o.set("compression", std::string(assets::texture_compression_to_string(rec->meta.texture.compression)));
                o.set("srgb", rec->meta.texture.srgb);
            }
            o.set("dependencies", static_cast<uint64_t>(rec->dependencies.size()));
            arr.push_back(std::move(o));
        }
        return scene::dump_json(arr, 2);
    }

    std::ostringstream oss;
    for (const assets::AssetRecord* rec : list) {
        oss << rec->uuid.to_string() << "  "
            << assets::asset_type_to_string(rec->type) << "  "
            << rec->rel_path;
        if (rec->type == assets::AssetType::Texture) {
            oss << "  (" << assets::texture_compression_to_string(rec->meta.texture.compression)
                << ", " << (rec->meta.texture.srgb ? "srgb" : "linear") << ")";
        }
        oss << "  deps=" << rec->dependencies.size() << "\n";
    }
    return oss.str();
}

Result<std::string> cmd_assets_deps(const std::filesystem::path& dir,
                                    std::string_view uuid_or_path,
                                    bool transitive,
                                    bool reverse,
                                    bool json_output) {
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    db.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    if (auto st = db.scan(dir, false); !st) {
        return std::unexpected(st.error());
    }

    const assets::AssetRecord* rec = db.find_by_uri_or_path(uuid_or_path, db.project_root());
    if (!rec) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Asset not found for deps query: " + std::string(uuid_or_path)));
    }

    const std::vector<assets::AssetUuid> ids = reverse
        ? db.dependents_of(rec->uuid, transitive)
        : db.dependencies_of(rec->uuid, transitive);

    if (json_output) {
        scene::JsonValue root = scene::JsonValue::make_object();
        root.set("uuid", rec->uuid.to_string());
        root.set("path", rec->rel_path);
        root.set("direction", reverse ? "dependents" : "dependencies");
        root.set("transitive", transitive);
        scene::JsonValue arr = scene::JsonValue::make_array();
        for (const assets::AssetUuid& id : ids) {
            if (const assets::AssetRecord* d = db.find_by_uuid(id)) {
                scene::JsonValue o = scene::JsonValue::make_object();
                o.set("uuid", d->uuid.to_string());
                o.set("type", std::string(assets::asset_type_to_string(d->type)));
                o.set("path", d->rel_path);
                arr.push_back(std::move(o));
            }
        }
        root.set("items", std::move(arr));
        return scene::dump_json(root, 2);
    }

    std::ostringstream oss;
    oss << (reverse ? "Dependents" : "Dependencies") << " of " << rec->rel_path
        << " (" << rec->uuid.to_string() << "): " << ids.size() << "\n";
    for (const assets::AssetUuid& id : ids) {
        if (const assets::AssetRecord* d = db.find_by_uuid(id)) {
            oss << "  [" << assets::asset_type_to_string(d->type) << "] "
                << d->rel_path << " (" << d->uuid.to_string() << ")\n";
        }
    }
    return oss.str();
}

Status cmd_assets_reimport(const std::filesystem::path& dir,
                           std::string_view uuid_or_path,
                           std::optional<assets::TextureImportSettings> tex_settings,
                           std::optional<assets::MeshImportSettings> mesh_settings) {
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    db.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    if (auto st = db.scan(dir, true); !st) {
        return st;
    }

    auto res = db.reimport(uuid_or_path, tex_settings, mesh_settings);
    if (!res) {
        return std::unexpected(res.error());
    }
    return {};
}

Result<std::filesystem::path> cmd_plugin_new(std::string_view plugin_name,
                                             const std::filesystem::path& parent_dir) {
    if (plugin_name.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Plugin name cannot be empty"));
    }
    const std::string safe_id = sanitize_identifier(plugin_name);
    const std::filesystem::path root = parent_dir.empty()
        ? std::filesystem::path(safe_id)
        : (parent_dir / safe_id);

    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed creating plugin directory '" + root.string() + "': " + ec.message()));
    }

    auto write_text = [&](const std::filesystem::path& p, std::string_view content) -> Status {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed opening file: " + p.string()));
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing file: " + p.string()));
        }
        return {};
    };

    const std::string cmake_src = std::format(
R"cmake(cmake_minimum_required(VERSION 3.25)
project({0} VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(STRATUM_INCLUDE_DIR "" CACHE PATH "Path to Stratum include/ directory (optional if Stratum_DIR is provided)")

add_library({0} SHARED
    {0}_plugin.cpp
)

if(STRATUM_INCLUDE_DIR)
    target_include_directories({0} PRIVATE "${{STRATUM_INCLUDE_DIR}}")
else()
    find_package(Stratum CONFIG REQUIRED)
    target_link_libraries({0} PRIVATE Stratum::PluginAPI)
endif()

if(MSVC)
    target_compile_options({0} PRIVATE /W4 /permissive- /utf-8 /EHsc)
else()
    target_compile_options({0} PRIVATE -Wall -Wextra -Wpedantic)
endif()
)cmake",
        safe_id);

    const std::string cpp_src = std::format(
R"cpp(#include "stratum/plugin/plugin_abi.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {{

struct PluginState {{
    const StratumPluginHost* host = nullptr;
    uint64_t fixed_ticks = 0ULL;
}};

PluginState* g_state = nullptr;

void on_fixed_tick(const StratumPluginSystemContext* sys_ctx, void* user_data) {{
    (void)sys_ctx;
    auto* st = static_cast<PluginState*>(user_data);
    if (st) {{
        ++st->fixed_ticks;
    }}
}}

int32_t on_cli_info(const StratumPluginCliContext* cli_ctx, void* user_data) {{
    auto* st = static_cast<PluginState*>(user_data);
    const std::string msg =
        "{0} plugin OK (ticks=" + std::to_string(st ? st->fixed_ticks : 0ULL) + ")\n";
    if (cli_ctx && cli_ctx->write_stdout && !msg.empty()) {{
        cli_ctx->write_stdout(msg.data(), msg.size(), cli_ctx->stream_ctx);
    }}
    return STRATUM_PLUGIN_OK;
}}

int32_t on_mcp_info(StratumPluginMcpCallContext* call_ctx, void* user_data) {{
    if (!call_ctx || !call_ctx->out_json || call_ctx->out_json_cap == 0u) {{
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }}
    auto* st = static_cast<PluginState*>(user_data);
    const int n = std::snprintf(
        call_ctx->out_json, call_ctx->out_json_cap,
        "{{\"plugin\":\"{0}\",\"version\":\"0.1.0\",\"fixed_ticks\":%llu}}",
        static_cast<unsigned long long>(st ? st->fixed_ticks : 0ULL));
    if (n < 0 || static_cast<size_t>(n) >= call_ctx->out_json_cap) {{
        return STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL;
    }}
    if (call_ctx->out_json_len) {{
        *call_ctx->out_json_len = static_cast<size_t>(n);
    }}
    return STRATUM_PLUGIN_OK;
}}

int32_t plugin_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {{
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {{
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }}
    auto* mem = static_cast<PluginState*>(host->alloc(ctx, sizeof(PluginState), alignof(PluginState)));
    if (!mem) {{
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }}
    *mem = PluginState{{host, 0ULL}};
    g_state = mem;

    StratumPluginComponentDesc comp{{}};
    comp.name = "{0}Tag";
    comp.data_size = 8u;
    comp.data_align = 4u;
    comp.schema_json = "{{\"type\":\"object\"}}";
    if (host->register_component(ctx, &comp) != STRATUM_PLUGIN_OK) {{
        host->free(ctx, g_state, sizeof(PluginState));
        g_state = nullptr;
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }}
    if (host->register_system(ctx, "{0}_fixed", STRATUM_PLUGIN_PHASE_FIXED_UPDATE,
                              &on_fixed_tick, g_state) != STRATUM_PLUGIN_OK) {{
        host->free(ctx, g_state, sizeof(PluginState));
        g_state = nullptr;
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }}
    if (host->register_cli_command(ctx, "{0}-info", "Print {0} plugin status",
                                   &on_cli_info, g_state) != STRATUM_PLUGIN_OK) {{
        host->free(ctx, g_state, sizeof(PluginState));
        g_state = nullptr;
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }}
    if (host->register_mcp_tool(ctx, "{0}.info", "Inspect {0} plugin runtime status",
                                "{{\"type\":\"object\",\"properties\":{{}}}}",
                                &on_mcp_info, g_state) != STRATUM_PLUGIN_OK) {{
        host->free(ctx, g_state, sizeof(PluginState));
        g_state = nullptr;
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }}
    host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "{0}", "Loaded {0} plugin");
    return STRATUM_PLUGIN_OK;
}}

void plugin_on_unload(StratumPluginContext* ctx) {{
    if (g_state) {{
        const StratumPluginHost* host = g_state->host;
        PluginState* doomed = g_state;
        g_state = nullptr;
        if (host && host->free) {{
            host->free(ctx, doomed, sizeof(PluginState));
        }}
    }}
}}

const StratumPluginDesc kDescriptor{{
    STRATUM_PLUGIN_API_VERSION,
    "{0}",
    "0.1.0",
    &plugin_on_load,
    &plugin_on_unload
}};

}} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {{
    return &kDescriptor;
}}
)cpp",
        safe_id);

    if (auto st = write_text(root / "CMakeLists.txt", cmake_src); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = write_text(root / (safe_id + "_plugin.cpp"), cpp_src); !st) {
        return std::unexpected(st.error());
    }
    return root;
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
            "  import <input.gltf|glb> [--out <dir>] [--as prefab|scene|kit] [--name <Name>] [--compress none|bc1|bc3|bc5] [--json]\n"
            "  build <scene.stscene> [--out <dir>] [--deploy] [--target auto|linux|windows|macos|all]\n"
            "  deploy verify <bundle_dir> [--target auto|linux|windows|macos|all] [--smoke-frames N] [--backend auto|vulkan|opengl|software] [--relocate] [--json]\n");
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
            "  import <input.gltf|glb> [--out <dir>] [--as prefab|scene|kit] [--name <Name>] [--compress none|bc1|bc3|bc5] [--json]\n"
            "  build <scene.stscene> [--out <dir>] [--deploy] [--target auto|linux|windows|macos|all]\n"
            "  deploy verify <bundle_dir> [--target auto|linux|windows|macos|all] [--smoke-frames N] [--backend auto|vulkan|opengl|software] [--relocate] [--json]\n");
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
            } else if (flag == "--expected-revision") {
                const char* v = need_val(flag); if (!v) return 1;
                opts.expected_revision = v;
            } else {
                std::fprintf(stderr, "Unknown flag for add: %.*s\n", static_cast<int>(flag.size()), flag.data());
                return 1;
            }
        }
        std::string new_rev;
        opts.out_new_revision = &new_rev;
        if (auto st = cmd_add(argv[2], opts); !st) {
            std::fprintf(stderr, "add failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Added entity '%s' to %s (revision %s)\n", opts.name.c_str(), argv[2], new_rev.c_str());
        return 0;
    }

    if (cmd == "set") {
        std::vector<std::string> pos;
        std::string expected_rev;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--expected-revision") {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for --expected-revision\n");
                    return 1;
                }
                expected_rev = argv[++i];
            } else if (arg.starts_with("--")) {
                std::fprintf(stderr, "Unknown flag for set: %.*s\n", static_cast<int>(arg.size()), arg.data());
                return 1;
            } else {
                pos.emplace_back(arg);
            }
        }
        if (pos.size() < 4u) {
            std::fprintf(stderr, "set requires <scene.stscene> <entity> <key> <value> [--expected-revision <rev>]\n");
            return 1;
        }
        std::string new_rev;
        if (auto st = cmd_set(pos[0], pos[1], pos[2], pos[3], expected_rev, &new_rev); !st) {
            std::fprintf(stderr, "set failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Updated '%s.%s' in %s (revision %s)\n", pos[1].c_str(), pos[2].c_str(), pos[0].c_str(), new_rev.c_str());
        return 0;
    }

    if (cmd == "remove") {
        std::vector<std::string> pos;
        std::string expected_rev;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--expected-revision") {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for --expected-revision\n");
                    return 1;
                }
                expected_rev = argv[++i];
            } else if (arg.starts_with("--")) {
                std::fprintf(stderr, "Unknown flag for remove: %.*s\n", static_cast<int>(arg.size()), arg.data());
                return 1;
            } else {
                pos.emplace_back(arg);
            }
        }
        if (pos.size() < 2u) {
            std::fprintf(stderr, "remove requires <scene.stscene> <entity> [--expected-revision <rev>]\n");
            return 1;
        }
        std::string new_rev;
        if (auto st = cmd_remove(pos[0], pos[1], expected_rev, &new_rev); !st) {
            std::fprintf(stderr, "remove failed: %s\n", st.error().message.c_str());
            return 1;
        }
        std::printf("Removed entity '%s' from %s (revision %s)\n", pos[1].c_str(), pos[0].c_str(), new_rev.c_str());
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

    if (cmd == "build" || cmd == "package") {
        bool json_out = false;
        for (int i = 2; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--json") {
                json_out = true;
                break;
            }
        }
        struct BuildLogStderrGuard {
            bool prev = false;
            bool active = false;
            explicit BuildLogStderrGuard(bool on)
                : prev(stratum::is_log_stderr_only()), active(on) {
                if (active) stratum::set_log_stderr_only(true);
            }
            ~BuildLogStderrGuard() noexcept {
                if (active) stratum::set_log_stderr_only(prev);
            }
        } build_log_guard{json_out};

        auto emit_build_err = [&](ErrorCode code, const std::string& msg) -> int {
            if (json_out) {
                scene::JsonValue root = scene::JsonValue::make_object();
                root.set("ok", false);
                root.set("error_code", std::string(to_string(code)));
                root.set("error", msg);
                const std::string dumped = scene::dump_json(root, 2);
                std::fwrite(dumped.data(), 1, dumped.size(), stdout);
                std::fputc('\n', stdout);
            } else {
                std::fprintf(stderr, "%.*s failed: %s\n",
                             static_cast<int>(cmd.size()), cmd.data(), msg.c_str());
            }
            return 1;
        };

        std::filesystem::path build_scene;
        BuildOptions opts{};
        if (cmd == "package") {
            opts.deploy = true;
        }
        for (int i = 2; i < argc; ++i) {
            const std::string_view flag(argv[i]);
            if (flag == "--scene" && i + 1 < argc) {
                build_scene = argv[++i];
            } else if (flag == "--out" && i + 1 < argc) {
                opts.out_dir = argv[++i];
            } else if ((flag == "--cache" || flag == "--cache-dir") && i + 1 < argc) {
                opts.cache_dir = argv[++i];
            } else if (flag == "--compress" && i + 1 < argc) {
                auto comp = assets::parse_texture_compression(argv[++i]);
                if (!comp) {
                    return emit_build_err(comp.error().code, comp.error().message);
                }
                opts.compression_override = *comp;
            } else if (flag == "--force" || flag == "--clean") {
                opts.force_recook = true;
                opts.incremental = false;
            } else if (flag == "--incremental") {
                opts.incremental = true;
            } else if (flag == "--check-deps") {
                opts.check_deps = true;
            } else if (flag == "--no-check-deps") {
                opts.check_deps = false;
            } else if (flag == "--strict") {
                opts.strict_deps = true;
            } else if (flag == "--deploy") {
                opts.deploy = true;
            } else if (flag == "--no-deploy") {
                opts.deploy = false;
            } else if (flag == "--target" && i + 1 < argc) {
                opts.target_platform = argv[++i];
                opts.deploy = true;
            } else if (flag == "--target") {
                return emit_build_err(ErrorCode::InvalidArgument, "Missing value for --target");
            } else if (flag == "--runtime-bin" && i + 1 < argc) {
                opts.runtime_binary = argv[++i];
                opts.deploy = true;
            } else if (flag == "--shader-dir" && i + 1 < argc) {
                opts.shader_dir = argv[++i];
                opts.deploy = true;
            } else if (flag == "--plugin" && i + 1 < argc) {
                opts.plugin_paths.emplace_back(argv[++i]);
            } else if (flag == "--no-bundle-runtime") {
                opts.bundle_runtime = false;
            } else if (flag == "--no-bundle-shaders") {
                opts.bundle_shaders = false;
            } else if (flag == "--no-bundle-plugins") {
                opts.bundle_plugins = false;
            } else if (flag == "--json") {
                json_out = true;
            } else if (!flag.empty() && flag.front() == '-') {
                return emit_build_err(ErrorCode::InvalidArgument,
                                      "Unknown flag for " + std::string(cmd) + ": " + std::string(flag));
            } else if (build_scene.empty()) {
                build_scene = flag;
            } else {
                return emit_build_err(ErrorCode::InvalidArgument,
                                      "Unexpected argument for " + std::string(cmd) + ": " + std::string(flag));
            }
        }
        if (build_scene.empty()) {
            return emit_build_err(ErrorCode::InvalidArgument,
                                  std::string(cmd) + " requires <scene.stscene>");
        }
        if (auto st = cmd_build(build_scene, opts); !st) {
            return emit_build_err(st.error().code, st.error().message);
        }
        const std::filesystem::path resolved_out = resolve_build_out_dir(build_scene, opts.out_dir);
        if (json_out) {
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", true);
            root.set("out_dir", resolved_out.generic_string());
            if (auto mtxt = read_text_file(resolved_out / "manifest.json")) {
                if (auto mj = scene::parse_json(*mtxt)) {
                    root.set("manifest", std::move(*mj));
                }
            }
            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf("Built scene bundle at %s\n", resolved_out.string().c_str());
        }
        return 0;
    }

    if (cmd == "export") {
        std::filesystem::path scene_path;
        std::filesystem::path out_path;
        assets::GltfExportOptions opts{};
        bool json_out = false;
        std::string parse_err;

        for (int i = 2; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--json") {
                json_out = true;
                break;
            }
        }

        auto emit_export_json_error = [&](ErrorCode code, std::string_view message) {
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

        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            auto need_v = [&](std::string_view fl) -> const char* {
                if (i + 1 >= argc) {
                    parse_err = "Missing value for " + std::string(fl);
                    return nullptr;
                }
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") {
                std::printf(
                    "Usage: stratum export <scene.stscene> --out <file.glb> [options]\n"
                    "  --out <file.glb>                  Destination binary GLB 2.0 path (required)\n"
                    "  --entities <a,b,...>              Export only selected entities & descendant subtrees\n"
                    "  --no-colliders                    Skip emitting UBX_/USP_/UCP_ collider proxy nodes\n"
                    "  --no-textures                     Skip embedding PNG textures in GLB BIN chunk\n"
                    "  --no-cameras                      Skip exporting scene cameras\n"
                    "  --no-lights                       Skip exporting KHR_lights_punctual lights\n"
                    "  --no-extras                       Skip embedding extras.stratum metadata\n"
                    "  --resolve-prefabs                 Flatten prefab_instances before export\n"
                    "  --json                            Emit structured JSON export summary\n");
                return 0;
            } else if (arg == "--out" || arg == "-o") {
                const char* v = need_v(arg); if (!v) break;
                out_path = v;
            } else if (arg == "--entities") {
                const char* v = need_v(arg); if (!v) break;
                std::string_view list(v);
                size_t start = 0;
                while (start <= list.size()) {
                    const size_t comma = list.find(',', start);
                    std::string_view tok = (comma == std::string_view::npos)
                        ? list.substr(start) : list.substr(start, comma - start);
                    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1);
                    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1);
                    if (!tok.empty()) {
                        opts.entity_filter.emplace_back(tok);
                    }
                    if (comma == std::string_view::npos) break;
                    start = comma + 1u;
                }
            } else if (arg == "--no-colliders") {
                opts.include_colliders = false;
            } else if (arg == "--no-textures") {
                opts.embed_textures = false;
            } else if (arg == "--no-cameras") {
                opts.include_cameras = false;
            } else if (arg == "--no-lights") {
                opts.include_lights = false;
            } else if (arg == "--no-extras") {
                opts.include_stratum_extras = false;
            } else if (arg == "--resolve-prefabs") {
                opts.resolve_prefabs = true;
            } else if (arg == "--json") {
                json_out = true;
            } else if (!arg.empty() && arg.front() == '-') {
                parse_err = "Unknown flag for export: " + std::string(arg);
                break;
            } else if (scene_path.empty()) {
                scene_path = arg;
            } else {
                parse_err = "Unexpected positional argument for export: " + std::string(arg);
                break;
            }
        }

        if (parse_err.empty() && scene_path.empty()) {
            parse_err = "export requires <scene.stscene>";
        }
        if (parse_err.empty() && out_path.empty()) {
            parse_err = "export requires --out <file.glb>";
        }
        if (!parse_err.empty()) {
            if (json_out) emit_export_json_error(ErrorCode::InvalidArgument, parse_err);
            else std::fprintf(stderr, "export failed: %s\n", parse_err.c_str());
            return 1;
        }

        auto res = cmd_export(scene_path, out_path, opts);
        if (!res) {
            if (json_out) emit_export_json_error(res.error().code, res.error().message);
            else std::fprintf(stderr, "export failed: %s\n", res.error().message.c_str());
            return 1;
        }

        if (json_out) {
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", true);
            root.set("output_path", res->output_path.generic_string());
            root.set("bytes_written", res->bytes_written);
            root.set("glb_hash", std::format("{:016x}", res->glb_hash));
            root.set("node_count", static_cast<uint64_t>(res->node_count));
            root.set("mesh_count", static_cast<uint64_t>(res->mesh_count));
            root.set("material_count", static_cast<uint64_t>(res->material_count));
            root.set("texture_count", static_cast<uint64_t>(res->texture_count));
            root.set("collider_count", static_cast<uint64_t>(res->collider_count));
            root.set("camera_count", static_cast<uint64_t>(res->camera_count));
            root.set("light_count", static_cast<uint64_t>(res->light_count));
            root.set("scene_revision", res->scene_revision);
            root.set("is_selection_export", res->is_selection_export);
            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf("Exported %s -> %s (%llu bytes, nodes=%u, meshes=%u, materials=%u, textures=%u, colliders=%u, cameras=%u, lights=%u)\n",
                        scene_path.filename().string().c_str(),
                        res->output_path.string().c_str(),
                        static_cast<unsigned long long>(res->bytes_written),
                        res->node_count,
                        res->mesh_count,
                        res->material_count,
                        res->texture_count,
                        res->collider_count,
                        res->camera_count,
                        res->light_count);
        }
        return 0;
    }

    if (cmd == "import") {
        std::filesystem::path input_path;
        scene::GltfImportOptions opts{};
        bool json_out = false;
        bool diff_json = false;
        bool dry_run = false;
        bool as_kit = false;
        std::string parse_err;

        // Pre-scan argv so `--json` or `--diff-json` formats flag/argument errors as JSON
        for (int i = 2; i < argc; ++i) {
            const std::string_view a(argv[i]);
            if (a == "--json") {
                json_out = true;
            } else if (a == "--diff-json") {
                diff_json = true;
                json_out = true;
            }
        }

        auto emit_import_json_error = [&](ErrorCode code, std::string_view message) {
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

        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            auto need_v = [&](std::string_view fl) -> const char* {
                if (i + 1 >= argc) {
                    parse_err = "Missing value for " + std::string(fl);
                    return nullptr;
                }
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") {
                std::printf(
                    "Usage: stratum import <input.gltf|glb> [options]\n"
                    "  --out <dir>                       Output directory (default: input parent dir)\n"
                    "  --as <prefab|scene|kit>           Emit .stprefab (default), standalone .stscene, or a kit:\n"
                    "                                    one .stprefab per top-level object, sharing meshes and textures\n"
                    "  --name <Name>                     Override imported asset/output base name\n"
                    "  --compress <none|bc1|bc3|bc5>     Block-compress cooked .sttex textures\n"
                    "  --max-size <N>                    Optional max texture dimension\n"
                    "  --preserve-overrides              3-way merge preserving Stratum-authored components & overrides\n"
                    "  --no-colliders                    Disable UBX_/USP_/UCP_/UCX_ collider extraction\n"
                    "  --dry-run                         Preview 3-way reimport diff without writing files\n"
                    "  --diff-json                       Include structured 3-way reimport diff JSON\n"
                    "  --no-meta                         Skip writing .stmeta UUID sidecars\n"
                    "  --json                            Emit structured JSON import summary\n");
                return 0;
            } else if (arg == "--out") {
                const char* v = need_v(arg); if (!v) break;
                opts.out_dir = v;
            } else if (arg == "--as") {
                const char* v = need_v(arg); if (!v) break;
                const std::string_view mode(v);
                if (mode == "prefab") {
                    opts.target = scene::GltfImportTarget::Prefab;
                } else if (mode == "scene") {
                    opts.target = scene::GltfImportTarget::Scene;
                } else if (mode == "kit") {
                    as_kit = true;
                } else {
                    parse_err = "Invalid --as value (expected 'prefab', 'scene' or 'kit'): " + std::string(mode);
                    break;
                }
            } else if (arg == "--name") {
                const char* v = need_v(arg); if (!v) break;
                opts.asset_name = v;
            } else if (arg == "--compress" || arg == "--compression") {
                const char* v = need_v(arg); if (!v) break;
                auto comp = assets::parse_texture_compression(v);
                if (!comp) {
                    parse_err = comp.error().message;
                    break;
                }
                opts.compression = *comp;
            } else if (arg == "--max-size") {
                const char* v = need_v(arg); if (!v) break;
                uint32_t ms = 0;
                const std::string_view sv(v);
                const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), ms);
                if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
                    parse_err = "Invalid --max-size value: " + std::string(v);
                    break;
                }
                opts.max_texture_size = ms;
            } else if (arg == "--preserve-overrides") {
                opts.preserve_authored_overrides = true;
            } else if (arg == "--no-colliders") {
                opts.extract_colliders = false;
            } else if (arg == "--dry-run") {
                dry_run = true;
            } else if (arg == "--diff-json") {
                diff_json = true;
                json_out = true;
            } else if (arg == "--no-meta") {
                opts.write_meta = false;
            } else if (arg == "--json") {
                json_out = true;
            } else if (!arg.empty() && arg.front() == '-') {
                parse_err = "Unknown flag for import: " + std::string(arg);
                break;
            } else if (input_path.empty()) {
                input_path = arg;
            } else {
                parse_err = "Unexpected positional argument for import: " + std::string(arg);
                break;
            }
        }

        if (!parse_err.empty()) {
            if (json_out) emit_import_json_error(ErrorCode::InvalidArgument, parse_err);
            else std::fprintf(stderr, "import failed: %s\n", parse_err.c_str());
            return 1;
        }
        if (input_path.empty()) {
            constexpr std::string_view msg = "import requires <input.gltf|glb>";
            if (json_out) emit_import_json_error(ErrorCode::InvalidArgument, msg);
            else std::fprintf(stderr, "%.*s\n", static_cast<int>(msg.size()), msg.data());
            return 1;
        }

        if (as_kit) {
            if (dry_run || diff_json) {
                const std::string msg = "--as kit cannot be combined with --dry-run or --diff-json";
                if (json_out) emit_import_json_error(ErrorCode::InvalidArgument, msg);
                else std::fprintf(stderr, "%s\n", msg.c_str());
                return 1;
            }
            auto kit = scene::import_gltf_kit(input_path, opts);
            if (!kit) {
                if (json_out) emit_import_json_error(kit.error().code, kit.error().message);
                else std::fprintf(stderr, "import failed: %s\n", kit.error().message.c_str());
                return 1;
            }
            const auto f3 = [](Float3 v) {
                scene::JsonValue a = scene::JsonValue::make_array();
                for (const float c : {v.x, v.y, v.z}) a.push_back(scene::JsonValue(static_cast<double>(c)));
                return a;
            };
            scene::JsonValue pieces = scene::JsonValue::make_array();
            for (const scene::GltfKitPiece& p : kit->pieces) {
                const Float3 size{p.bounds_max.x - p.bounds_min.x, p.bounds_max.y - p.bounds_min.y,
                                  p.bounds_max.z - p.bounds_min.z};
                if (!json_out) {
                    std::printf("%-24s %6.2f x %6.2f x %6.2f m  %s\n", p.name.c_str(), static_cast<double>(size.x),
                                static_cast<double>(size.y), static_cast<double>(size.z),
                                p.prefab_path.generic_string().c_str());
                    continue;
                }
                scene::JsonValue pj = scene::JsonValue::make_object();
                pj.set("name", p.name);
                pj.set("prefab", p.prefab_path.generic_string());
                pj.set("entity_count", static_cast<uint64_t>(p.entity_count));
                pj.set("size", f3(size));
                pj.set("bounds_min", f3(p.bounds_min));
                pj.set("bounds_max", f3(p.bounds_max));
                pieces.push_back(std::move(pj));
            }
            if (json_out) {
                scene::JsonValue root = scene::JsonValue::make_object();
                root.set("ok", true);
                root.set("target", "kit");
                root.set("asset_name", kit->files.asset_name);
                root.set("mesh_count", static_cast<uint64_t>(kit->files.mesh_count));
                root.set("texture_count", static_cast<uint64_t>(kit->files.texture_count));
                root.set("source_hash", std::format("{:016x}", kit->files.source_hash));
                root.set("pieces", std::move(pieces));
                const std::string dumped = scene::dump_json(root, 2);
                std::fwrite(dumped.data(), 1, dumped.size(), stdout);
                std::fputc('\n', stdout);
            }
            return 0;
        }

        if (dry_run) {
            auto diff_res = scene::preview_gltf_reimport_diff(input_path, opts);
            if (!diff_res) {
                if (json_out) emit_import_json_error(diff_res.error().code, diff_res.error().message);
                else std::fprintf(stderr, "import diff preview failed: %s\n", diff_res.error().message.c_str());
                return 1;
            }
            if (json_out) {
                scene::JsonValue root = scene::JsonValue::make_object();
                root.set("ok", true);
                root.set("dry_run", true);
                root.set("diff", scene::gltf_reimport_diff_to_json(*diff_res));
                const std::string dumped = scene::dump_json(root, 2);
                std::fwrite(dumped.data(), 1, dumped.size(), stdout);
                std::fputc('\n', stdout);
            } else {
                std::printf("Reimport diff preview (%s -> %s): +%zu added, ~%zu updated, -%zu removed, colliders=%u, materials=%u, preserved_overrides=%u\n",
                            input_path.filename().string().c_str(),
                            diff_res->target_path.string().c_str(),
                            diff_res->added_entities.size(),
                            diff_res->updated_entities.size(),
                            diff_res->removed_entities.size(),
                            diff_res->collider_changes,
                            diff_res->material_changes,
                            diff_res->preserved_override_count);
            }
            return 0;
        }

        auto res = cmd_import(input_path, opts);
        if (!res) {
            if (json_out) emit_import_json_error(res.error().code, res.error().message);
            else std::fprintf(stderr, "import failed: %s\n", res.error().message.c_str());
            return 1;
        }

        if (json_out) {
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("ok", true);
            root.set("output_path", res->output_path.generic_string());
            if (res->output_uuid.is_valid()) {
                root.set("output_uuid", res->output_uuid.to_string());
            }
            root.set("target", res->target == scene::GltfImportTarget::Scene ? "scene" : "prefab");
            root.set("asset_name", res->asset_name);
            root.set("was_reimport", res->was_reimport);
            root.set("preserve_overrides", opts.preserve_authored_overrides);
            root.set("entity_count", static_cast<uint64_t>(res->entity_count));
            root.set("mesh_count", static_cast<uint64_t>(res->mesh_count));
            root.set("texture_count", static_cast<uint64_t>(res->texture_count));
            root.set("camera_count", static_cast<uint64_t>(res->camera_count));
            root.set("light_count", static_cast<uint64_t>(res->light_count));
            root.set("skin_count", static_cast<uint64_t>(res->skin_count));
            root.set("animation_count", static_cast<uint64_t>(res->animation_count));
            root.set("collider_count", static_cast<uint64_t>(res->collider_count));
            root.set("morph_target_count", static_cast<uint64_t>(res->morph_target_count));
            root.set("source_hash", std::format("{:016x}", res->source_hash));

            scene::JsonValue mf = scene::JsonValue::make_array();
            for (const auto& p : res->mesh_files) mf.push_back(p.generic_string());
            root.set("mesh_files", std::move(mf));

            scene::JsonValue tf = scene::JsonValue::make_array();
            for (const auto& p : res->texture_files) tf.push_back(p.generic_string());
            root.set("texture_files", std::move(tf));

            scene::JsonValue sf = scene::JsonValue::make_array();
            for (const auto& p : res->skeleton_files) sf.push_back(p.generic_string());
            root.set("skeleton_files", std::move(sf));

            if (diff_json || res->was_reimport) {
                root.set("diff", scene::gltf_reimport_diff_to_json(res->diff));
            }

            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf("Imported %s -> %s (entities=%u, meshes=%u, textures=%u, colliders=%u, cameras=%u, lights=%u, skins=%u%s)\n",
                        input_path.filename().string().c_str(),
                        res->output_path.string().c_str(),
                        res->entity_count,
                        res->mesh_count,
                        res->texture_count,
                        res->collider_count,
                        res->camera_count,
                        res->light_count,
                        res->skin_count,
                        res->was_reimport ? ", reimport" : "");
        }
        return 0;
    }

    if (cmd == "cook") {
        return run_cook_cli(argc, argv);
    }

    if (cmd == "assets") {
        if (argc < 3) {
            std::fprintf(stderr,
                "Usage: stratum assets <scan|list|deps|reimport> [options]\n"
                "  scan [dir] [--json]\n"
                "  list [dir] [--type mesh|texture|skeleton|audio|script|scene|buffer] [--json]\n"
                "  deps [dir] <uuid_or_path> [--transitive|--direct] [--reverse] [--json]\n"
                "  reimport [dir] <uuid_or_path> [--compression none|bc1|bc3|bc5] [--srgb true|false]\n"
                "           [--mipmaps true|false] [--flip-y true|false] [--normal-map true|false]\n"
                "           [--max-size N] [--scale F]\n");
            return 1;
        }
        const std::string_view sub(argv[2]);

        if (sub == "scan") {
            std::filesystem::path dir = ".";
            bool json_out = false;
            for (int i = 3; i < argc; ++i) {
                const std::string_view a(argv[i]);
                if (a == "--json") json_out = true;
                else if (!a.starts_with("-")) dir = a;
            }
            auto res = cmd_assets_scan(dir, json_out);
            if (!res) {
                std::fprintf(stderr, "assets scan failed: %s\n", res.error().message.c_str());
                return 1;
            }
            std::fwrite(res->data(), 1, res->size(), stdout);
            if (!res->empty() && res->back() != '\n') std::fputc('\n', stdout);
            return 0;
        }

        if (sub == "list") {
            std::filesystem::path dir = ".";
            std::optional<assets::AssetType> filter;
            bool json_out = false;
            for (int i = 3; i < argc; ++i) {
                const std::string_view a(argv[i]);
                if (a == "--json") {
                    json_out = true;
                } else if (a == "--type" && i + 1 < argc) {
                    const assets::AssetType t = assets::parse_asset_type(argv[++i]);
                    if (t == assets::AssetType::Unknown) {
                        std::fprintf(stderr, "Unknown asset type filter\n");
                        return 1;
                    }
                    filter = t;
                } else if (!a.starts_with("-")) {
                    dir = a;
                }
            }
            auto res = cmd_assets_list(dir, filter, json_out);
            if (!res) {
                std::fprintf(stderr, "assets list failed: %s\n", res.error().message.c_str());
                return 1;
            }
            std::fwrite(res->data(), 1, res->size(), stdout);
            if (!res->empty() && res->back() != '\n') std::fputc('\n', stdout);
            return 0;
        }

        if (sub == "deps") {
            std::vector<std::string> pos;
            std::filesystem::path root_opt;
            bool transitive = true;
            bool reverse = false;
            bool json_out = false;
            for (int i = 3; i < argc; ++i) {
                const std::string_view a(argv[i]);
                if (a == "--json") json_out = true;
                else if (a == "--transitive") transitive = true;
                else if (a == "--direct") transitive = false;
                else if (a == "--reverse") reverse = true;
                else if (a == "--root" && i + 1 < argc) root_opt = argv[++i];
                else if (!a.starts_with("-")) pos.emplace_back(a);
            }
            if (pos.empty()) {
                std::fprintf(stderr, "assets deps requires [dir] <uuid_or_path>\n");
                return 1;
            }
            std::filesystem::path dir = root_opt.empty() ? std::filesystem::path(".") : root_opt;
            std::string target;
            if (pos.size() >= 2) {
                dir = pos[0];
                target = pos[1];
            } else {
                target = pos[0];
                if (root_opt.empty()) {
                    std::error_code ec;
                    const std::filesystem::path p(target);
                    if (std::filesystem::is_regular_file(p, ec) && p.has_parent_path()) {
                        dir = p.parent_path();
                    }
                }
            }
            auto res = cmd_assets_deps(dir, target, transitive, reverse, json_out);
            if (!res) {
                std::fprintf(stderr, "assets deps failed: %s\n", res.error().message.c_str());
                return 1;
            }
            std::fwrite(res->data(), 1, res->size(), stdout);
            if (!res->empty() && res->back() != '\n') std::fputc('\n', stdout);
            return 0;
        }

        if (sub == "reimport") {
            std::vector<std::string> pos;
            std::filesystem::path root_opt;
            std::optional<assets::TextureCompression> comp_opt;
            std::optional<bool> srgb_opt;
            std::optional<bool> mipmaps_opt;
            std::optional<bool> flip_y_opt;
            std::optional<bool> normal_map_opt;
            std::optional<uint32_t> max_size_opt;
            std::optional<float> scale_opt;

            for (int i = 3; i < argc; ++i) {
                const std::string_view a(argv[i]);
                auto need_v = [&](std::string_view fl) -> const char* {
                    if (i + 1 >= argc) {
                        std::fprintf(stderr, "Missing value for %.*s\n", static_cast<int>(fl.size()), fl.data());
                        return nullptr;
                    }
                    return argv[++i];
                };
                if (a == "--root") {
                    const char* v = need_v(a); if (!v) return 1;
                    root_opt = v;
                } else if (a == "--compression" || a == "--compress") {
                    const char* v = need_v(a); if (!v) return 1;
                    auto c = assets::parse_texture_compression(v);
                    if (!c) { std::fprintf(stderr, "%s\n", c.error().message.c_str()); return 1; }
                    comp_opt = *c;
                } else if (a == "--srgb") {
                    const char* v = need_v(a); if (!v) return 1;
                    auto b = parse_bool_arg(v);
                    if (!b) { std::fprintf(stderr, "%s\n", b.error().message.c_str()); return 1; }
                    srgb_opt = *b;
                } else if (a == "--mipmaps" || a == "--mips") {
                    const char* v = need_v(a); if (!v) return 1;
                    auto b = parse_bool_arg(v);
                    if (!b) { std::fprintf(stderr, "%s\n", b.error().message.c_str()); return 1; }
                    mipmaps_opt = *b;
                } else if (a == "--flip-y") {
                    const char* v = need_v(a); if (!v) return 1;
                    auto b = parse_bool_arg(v);
                    if (!b) { std::fprintf(stderr, "%s\n", b.error().message.c_str()); return 1; }
                    flip_y_opt = *b;
                } else if (a == "--normal-map") {
                    const char* v = need_v(a); if (!v) return 1;
                    auto b = parse_bool_arg(v);
                    if (!b) { std::fprintf(stderr, "%s\n", b.error().message.c_str()); return 1; }
                    normal_map_opt = *b;
                } else if (a == "--max-size") {
                    const char* v = need_v(a); if (!v) return 1;
                    uint32_t ms = 0;
                    const std::string_view sv(v);
                    auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), ms);
                    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
                        std::fprintf(stderr, "Invalid --max-size value: %s\n", v);
                        return 1;
                    }
                    max_size_opt = ms;
                } else if (a == "--scale" || a == "--mesh-scale") {
                    const char* v = need_v(a); if (!v) return 1;
                    auto f = parse_float_str(v);
                    if (!f || *f <= 0.0f) { std::fprintf(stderr, "Invalid --scale value\n"); return 1; }
                    scale_opt = *f;
                } else if (!a.starts_with("-")) {
                    pos.emplace_back(a);
                } else {
                    std::fprintf(stderr, "Unknown flag for assets reimport: %.*s\n",
                                 static_cast<int>(a.size()), a.data());
                    return 1;
                }
            }

            if (pos.empty()) {
                std::fprintf(stderr, "assets reimport requires [dir] <uuid_or_path>\n");
                return 1;
            }
            std::filesystem::path dir = root_opt.empty() ? std::filesystem::path(".") : root_opt;
            std::string target;
            if (pos.size() >= 2) {
                dir = pos[0];
                target = pos[1];
            } else {
                target = pos[0];
                if (root_opt.empty()) {
                    std::error_code ec;
                    const std::filesystem::path p(target);
                    if (std::filesystem::is_regular_file(p, ec) && p.has_parent_path()) {
                        dir = p.parent_path();
                    }
                }
            }

            // Load existing record first so unspecified flags preserve current .stmeta settings
            assets::AssetDatabase db;
            db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
                return scene::extract_scene_dependencies(sp);
            });
            if (auto st = db.scan(dir, true); !st) {
                std::fprintf(stderr, "assets reimport failed: %s\n", st.error().message.c_str());
                return 1;
            }
            const assets::AssetRecord* rec = db.find_by_uri_or_path(target, db.project_root());
            if (!rec) {
                std::fprintf(stderr, "assets reimport failed: asset not found: %s\n", target.c_str());
                return 1;
            }

            std::optional<assets::TextureImportSettings> tset;
            std::optional<assets::MeshImportSettings> mset;
            if (rec->type == assets::AssetType::Texture) {
                assets::TextureImportSettings s = rec->meta.texture;
                if (comp_opt) s.compression = *comp_opt;
                if (srgb_opt) s.srgb = *srgb_opt;
                if (mipmaps_opt) s.generate_mipmaps = *mipmaps_opt;
                if (flip_y_opt) s.flip_y = *flip_y_opt;
                if (normal_map_opt) s.is_normal_map = *normal_map_opt;
                if (max_size_opt) s.max_size = *max_size_opt;
                tset = s;
            } else if (rec->type == assets::AssetType::Mesh) {
                assets::MeshImportSettings s = rec->meta.mesh;
                if (scale_opt) s.mesh_scale = *scale_opt;
                mset = s;
            }

            if (auto st = cmd_assets_reimport(dir, rec->uuid.to_string(), tset, mset); !st) {
                std::fprintf(stderr, "assets reimport failed: %s\n", st.error().message.c_str());
                return 1;
            }
            std::printf("Reimported %s (%s)\n", rec->rel_path.c_str(), rec->uuid.to_string().c_str());
            return 0;
        }

        std::fprintf(stderr, "Unknown assets subcommand: %.*s\n", static_cast<int>(sub.size()), sub.data());
        return 1;
    }

    if (cmd == "partition") {
        std::filesystem::path scene_path;
        std::filesystem::path out_dir;
        scene::PartitionOptions opts{};
        bool load_specified = false;
        bool unload_specified = false;
        bool hlod_specified = false;
        bool json_output = false;

        for (int i = 2; i < argc; ++i) {
            const std::string_view a(argv[i]);
            auto need_v = [&](std::string_view fl) -> const char* {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for %.*s\n", static_cast<int>(fl.size()), fl.data());
                    return nullptr;
                }
                return argv[++i];
            };
            if (a == "--out" || a == "-o") {
                const char* v = need_v(a);
                if (!v) return 1;
                out_dir = v;
            } else if (a == "--cell-size") {
                const char* v = need_v(a);
                if (!v) return 1;
                auto f = parse_float_str(v);
                if (!f || *f < 1.0f) { std::fprintf(stderr, "Invalid --cell-size value\n"); return 1; }
                opts.grid.cell_size_m = *f;
            } else if (a == "--load-radius") {
                const char* v = need_v(a);
                if (!v) return 1;
                auto f = parse_float_str(v);
                if (!f || *f < 0.0f) { std::fprintf(stderr, "Invalid --load-radius value\n"); return 1; }
                opts.grid.load_radius_m = *f;
                load_specified = true;
            } else if (a == "--unload-radius") {
                const char* v = need_v(a);
                if (!v) return 1;
                auto f = parse_float_str(v);
                if (!f || *f < 0.0f) { std::fprintf(stderr, "Invalid --unload-radius value\n"); return 1; }
                opts.grid.unload_radius_m = *f;
                unload_specified = true;
            } else if (a == "--hlod-radius") {
                const char* v = need_v(a);
                if (!v) return 1;
                auto f = parse_float_str(v);
                if (!f || *f < 0.0f) { std::fprintf(stderr, "Invalid --hlod-radius value\n"); return 1; }
                opts.grid.hlod_radius_m = *f;
                hlod_specified = true;
            } else if (a == "--json") {
                json_output = true;
            } else if (!a.starts_with("-") && scene_path.empty()) {
                scene_path = a;
            } else {
                std::fprintf(stderr, "Unknown argument for partition: %.*s\n", static_cast<int>(a.size()), a.data());
                return 1;
            }
        }

        if (scene_path.empty() || out_dir.empty()) {
            std::fprintf(stderr, "Usage: stratum partition <scene.stscene> --out <dir> [--cell-size <m>] [--load-radius <m>] [--unload-radius <m>] [--hlod-radius <m>] [--json]\n");
            return 1;
        }
        if (load_specified && !unload_specified) {
            opts.grid.unload_radius_m = std::max(opts.grid.load_radius_m * 1.25f, opts.grid.load_radius_m + 1.0f);
        }
        if (!hlod_specified && opts.grid.hlod_radius_m > 0.0f && opts.grid.hlod_radius_m < opts.grid.unload_radius_m) {
            opts.grid.hlod_radius_m = opts.grid.unload_radius_m * 1.8f;
        }

        auto res = cmd_partition(scene_path, out_dir, opts);
        if (!res) {
            std::fprintf(stderr, "partition failed: %s\n", res.error().message.c_str());
            return 1;
        }

        if (json_output) {
            scene::JsonValue o = scene::JsonValue::make_object();
            o.set("manifest_path", res->manifest_path.generic_string());
            o.set("base_scene_path", res->base_scene_path.generic_string());
            o.set("cell_count", static_cast<double>(res->cell_count));
            o.set("total_entities_partitioned", static_cast<double>(res->total_entities_partitioned));
            o.set("base_entities_count", static_cast<double>(res->base_entities_count));
            o.set("cell_size_m", static_cast<double>(res->manifest.grid.cell_size_m));
            o.set("load_radius_m", static_cast<double>(res->manifest.grid.load_radius_m));
            o.set("unload_radius_m", static_cast<double>(res->manifest.grid.unload_radius_m));
            o.set("hlod_radius_m", static_cast<double>(res->manifest.grid.hlod_radius_m));
            const std::string txt = scene::dump_json(o, 2);
            std::fwrite(txt.data(), 1, txt.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf("Partitioned %s -> %s (%u cells, %u entities, %u base entities)\n",
                        scene_path.string().c_str(),
                        res->manifest_path.string().c_str(),
                        res->cell_count,
                        res->total_entities_partitioned,
                        res->base_entities_count);
        }
        return 0;
    }

    if (cmd == "deploy") {
        bool json_out = false;
        for (int i = 2; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--json") {
                json_out = true;
                break;
            }
        }
        if (json_out) {
            set_log_stderr_only(true);
        }

        auto emit_deploy_json_err = [](std::string_view msg) {
            const uint64_t live = MemoryTracker::total_live_bytes();
            scene::JsonValue root = scene::JsonValue::make_object();
            root.set("passed", false);
            root.set("error", msg);
            root.set("live_bytes", live);
            const std::string out = scene::dump_json(root, 2);
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fputc('\n', stdout);
        };

        auto print_deploy_usage = [](FILE* stream) {
            std::fprintf(stream,
                "Usage: stratum deploy verify <bundle_dir> [options]\n"
                "  --target <auto|linux|windows|macos|all>      Target platform launchers to verify (default: auto)\n"
                "  --smoke-frames <N>                           Enable smoke launch and execute N frames\n"
                "  --backend <auto|vulkan|opengl|software>      Smoke launch RHI backend (default: auto)\n"
                "  --relocate                                   Copy bundle to isolated temp dir and smoke-launch from unrelated CWD\n"
                "  --smoke-launch                               Enable smoke launch without relocating\n"
                "  --no-checksums                               Skip SHA-256/FNV-1a64 verification\n"
                "  --no-launchers                               Skip cross-platform launcher audit\n"
                "  --no-dynamic-deps                            Skip ELF/ldd/PE and plugin ABI audit\n"
                "  --no-ppm                                     Skip rendered PPM output verification during smoke launch\n"
                "  --forbidden-path <substr>                    Reject any path/script/RPATH containing <substr> (repeatable)\n"
                "  --extra-arg <arg>                            Additional argument forwarded to launcher during smoke launch\n"
                "  --json                                       Output structured RFC-8259 JSON report to stdout\n"
                "  -h, --help                                   Show this help message\n");
        };

        if (argc < 3) {
            if (json_out) {
                emit_deploy_json_err("deploy requires subcommand 'verify <bundle_dir>'");
            } else {
                print_deploy_usage(stderr);
            }
            return 2;
        }

        const std::string_view subcmd(argv[2]);
        if (subcmd == "--help" || subcmd == "-h" || subcmd == "help") {
            print_deploy_usage(stdout);
            return 0;
        }
        if (subcmd != "verify") {
            const std::string msg = "Unknown deploy subcommand (expected 'verify'): " + std::string(subcmd);
            if (json_out) {
                emit_deploy_json_err(msg);
            } else {
                std::fprintf(stderr, "%s\n", msg.c_str());
                print_deploy_usage(stderr);
            }
            return 2;
        }

        scene::DeployVerifyOptions vopts{};
        std::string parse_err;
        for (int i = 3; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            auto need_v = [&](std::string_view fl) -> const char* {
                if (i + 1 >= argc) {
                    parse_err = "Missing value for " + std::string(fl);
                    return nullptr;
                }
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") {
                print_deploy_usage(stdout);
                return 0;
            } else if (arg == "--json") {
                json_out = true;
            } else if (arg == "--relocate") {
                vopts.relocate_before_smoke = true;
                vopts.smoke_launch = true;
            } else if (arg == "--smoke-launch" || arg == "--smoke") {
                vopts.smoke_launch = true;
            } else if (arg == "--no-checksums") {
                vopts.check_checksums = false;
            } else if (arg == "--no-launchers") {
                vopts.check_launchers = false;
            } else if (arg == "--no-dynamic-deps") {
                vopts.check_dynamic_deps = false;
            } else if (arg == "--no-ppm") {
                vopts.require_nonblank_ppm = false;
            } else if (arg == "--target") {
                const char* v = need_v(arg);
                if (!v) break;
                vopts.target_platform = v;
            } else if (arg == "--smoke-frames") {
                const char* v = need_v(arg);
                if (!v) break;
                uint32_t nf = 0u;
                const std::string_view sv(v);
                const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), nf);
                if (ec != std::errc{} || ptr != sv.data() + sv.size() || nf == 0u) {
                    parse_err = "Invalid --smoke-frames value (expected positive integer): " + std::string(sv);
                    break;
                }
                vopts.smoke_frames = nf;
                vopts.smoke_launch = true;
            } else if (arg == "--backend") {
                const char* v = need_v(arg);
                if (!v) break;
                vopts.smoke_backend = v;
            } else if (arg == "--forbidden-path") {
                const char* v = need_v(arg);
                if (!v) break;
                vopts.forbidden_path_substrings.emplace_back(v);
            } else if (arg == "--extra-arg") {
                const char* v = need_v(arg);
                if (!v) break;
                vopts.extra_args.emplace_back(v);
            } else if (arg == "--bundle") {
                const char* v = need_v(arg);
                if (!v) break;
                vopts.bundle_dir = v;
            } else if (!arg.empty() && arg.front() == '-') {
                parse_err = "Unknown flag for deploy verify: " + std::string(arg);
                break;
            } else if (vopts.bundle_dir.empty()) {
                vopts.bundle_dir = arg;
            } else {
                parse_err = "Unexpected positional argument for deploy verify: " + std::string(arg);
                break;
            }
        }

        if (parse_err.empty() && vopts.bundle_dir.empty()) {
            parse_err = "deploy verify requires <bundle_dir>";
        }
        if (!parse_err.empty()) {
            if (json_out) {
                emit_deploy_json_err(parse_err);
            } else {
                std::fprintf(stderr, "deploy verify failed: %s\n", parse_err.c_str());
                print_deploy_usage(stderr);
            }
            return 2;
        }

        const scene::DeployVerifyReport report = cmd_deploy_verify(vopts);
        const uint64_t live_bytes = MemoryTracker::total_live_bytes();
        const bool overall_pass = report.passed && (live_bytes == 0ULL);

        if (json_out) {
            scene::JsonValue root = scene::deploy_verify_report_to_json(report);
            root.set("live_bytes", live_bytes);
            if (live_bytes != 0ULL) {
                root.set("passed", false);
            }
            const std::string dumped = scene::dump_json(root, 2);
            std::fwrite(dumped.data(), 1, dumped.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            std::printf("DeployVerify | passed=%s | checks=%u/%u | target=%s | assets=%u | shaders=%u | plugins=%u | binaries=%u | launchers=%u | smoke_rc=%d | smoke_live_bytes=%llu | live_bytes=%llu\n",
                        overall_pass ? "true" : "false",
                        report.checks_passed,
                        report.checks_total,
                        report.target_platform.c_str(),
                        report.assets_verified,
                        report.shaders_verified,
                        report.plugins_verified,
                        report.binaries_verified,
                        report.launchers_verified,
                        report.smoke_exit_code,
                        static_cast<unsigned long long>(report.smoke_live_bytes),
                        static_cast<unsigned long long>(live_bytes));
            for (const scene::DeployVerifyIssue& iss : report.issues) {
                std::fprintf(stderr, "  [%.*s] (%s) %s: %s\n",
                             static_cast<int>(scene::to_string(iss.severity).size()),
                             scene::to_string(iss.severity).data(),
                             iss.category.c_str(),
                             iss.path.empty() ? "<bundle>" : iss.path.c_str(),
                             iss.message.c_str());
            }
        }
        return overall_pass ? 0 : 1;
    }

    if (cmd == "plugin") {
        if (argc < 4 || std::string_view(argv[2]) != "new") {
            std::fprintf(stderr, "Usage: stratum plugin new <name> [--dir <path>]\n");
            return 1;
        }
        std::string plugin_name;
        std::filesystem::path dir = ".";
        for (int i = 3; i < argc; ++i) {
            const std::string_view a(argv[i]);
            if ((a == "--dir" || a == "-d" || a == "--out" || a == "-o") && i + 1 < argc) {
                dir = argv[++i];
            } else if (!a.starts_with("-") && plugin_name.empty()) {
                plugin_name = std::string(a);
            } else {
                std::fprintf(stderr, "Unknown argument for plugin new: %.*s\n",
                             static_cast<int>(a.size()), a.data());
                return 1;
            }
        }
        if (plugin_name.empty()) {
            std::fprintf(stderr, "Usage: stratum plugin new <name> [--dir <path>]\n");
            return 1;
        }
        auto res = cmd_plugin_new(plugin_name, dir);
        if (!res) {
            std::fprintf(stderr, "plugin new failed: %s\n", res.error().message.c_str());
            return 1;
        }
        std::printf("Scaffolded Stratum plugin '%s' in %s\n",
                    plugin_name.c_str(), res->string().c_str());
        return 0;
    }

    std::fprintf(stderr, "Unknown command: %.*s\n", static_cast<int>(cmd.size()), cmd.data());
    return 1;
}

} // namespace stratum::cli
