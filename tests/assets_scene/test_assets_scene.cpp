#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view name) {
        path = fs::temp_directory_path() / ("stratum_m3_test_" + std::string(name));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file(const fs::path& p, const std::string& content) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::string read_file_str(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kChars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i < data.size()) {
        const uint32_t b0 = data[i++];
        const bool has1 = i < data.size();
        const uint32_t b1 = has1 ? data[i++] : 0;
        const bool has2 = i < data.size();
        const uint32_t b2 = has2 ? data[i++] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kChars[(triple >> 18) & 0x3Fu]);
        out.push_back(kChars[(triple >> 12) & 0x3Fu]);
        out.push_back(has1 ? kChars[(triple >> 6) & 0x3Fu] : '=');
        out.push_back(has2 ? kChars[triple & 0x3Fu] : '=');
    }
    return out;
}

struct CliCaptureResult {
    int exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

CliCaptureResult invoke_cli_captured(std::vector<std::string> args) {
    CliCaptureResult res;
    std::fflush(stdout);
    std::fflush(stderr);

    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
#ifdef _WIN32
    auto make_pipe = [](int p[2]) { return ::_pipe(p, 65536, _O_BINARY); };
    auto close_fd = [](int fd) { return ::_close(fd); };
    auto dup_fd = [](int fd) { return ::_dup(fd); };
    auto dup2_fd = [](int a, int b) { return ::_dup2(a, b); };
    const int kStdoutFd = ::_fileno(stdout);
    const int kStderrFd = ::_fileno(stderr);
#else
    auto make_pipe = [](int p[2]) { return ::pipe(p); };
    auto close_fd = [](int fd) { return ::close(fd); };
    auto dup_fd = [](int fd) { return ::dup(fd); };
    auto dup2_fd = [](int a, int b) { return ::dup2(a, b); };
    const int kStdoutFd = STDOUT_FILENO;
    const int kStderrFd = STDERR_FILENO;
#endif
    if (make_pipe(out_pipe) != 0 || make_pipe(err_pipe) != 0) {
        if (out_pipe[0] >= 0) {
            close_fd(out_pipe[0]);
            close_fd(out_pipe[1]);
        }
        if (err_pipe[0] >= 0) {
            close_fd(err_pipe[0]);
            close_fd(err_pipe[1]);
        }
        return res;
    }

    const int saved_out = dup_fd(kStdoutFd);
    const int saved_err = dup_fd(kStderrFd);
    if (saved_out < 0 || saved_err < 0) {
        if (saved_out >= 0) close_fd(saved_out);
        if (saved_err >= 0) close_fd(saved_err);
        close_fd(out_pipe[0]);
        close_fd(out_pipe[1]);
        close_fd(err_pipe[0]);
        close_fd(err_pipe[1]);
        return res;
    }

    dup2_fd(out_pipe[1], kStdoutFd);
    dup2_fd(err_pipe[1], kStderrFd);
    close_fd(out_pipe[1]);
    close_fd(err_pipe[1]);

    auto drain = [](int fd, std::string* dst) {
        char buf[1024];
        for (;;) {
#ifdef _WIN32
            const int n = ::_read(fd, buf, static_cast<unsigned int>(sizeof(buf)));
#else
            const ssize_t n = ::read(fd, buf, sizeof(buf));
#endif
            if (n > 0) {
                dst->append(buf, static_cast<size_t>(n));
            } else if (n == 0 || errno != EINTR) {
                break;
            }
        }
    };

    std::thread out_reader(drain, out_pipe[0], &res.stdout_str);
    std::thread err_reader(drain, err_pipe[0], &res.stderr_str);

    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& s : args) {
        argv.push_back(s.data());
    }
    res.exit_code = stratum::cli::run_authoring_cli(static_cast<int>(argv.size()), argv.data());

    std::fflush(stdout);
    std::fflush(stderr);
    dup2_fd(saved_out, kStdoutFd);
    dup2_fd(saved_err, kStderrFd);
    close_fd(saved_out);
    close_fd(saved_err);

    out_reader.join();
    err_reader.join();
    close_fd(out_pipe[0]);
    close_fd(err_pipe[0]);
    return res;
}

} // namespace

STRATUM_TEST(packed_vertex_f16_and_oct_normals) {
    using namespace stratum::assets;
    static_assert(sizeof(PackedVertex) == 24);
    static_assert(sizeof(StMeshHeader) == 64);

    // IEEE-754 f16 roundtrip checks
    const float f16_cases[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 0.125f, 3.5f, 1024.0f, 1e-4f};
    for (float f : f16_cases) {
        const uint16_t h = float_to_f16(f);
        const float back = f16_to_float(h);
        STRATUM_EXPECT_NEAR(back, f, std::max(1e-3f, std::abs(f) * 1e-3f));
    }

    // Cardinal directions
    const stratum::Float3 cardinals[] = {
        {1, 0, 0}, {-1, 0, 0},
        {0, 1, 0}, {0, -1, 0},
        {0, 0, 1}, {0, 0, -1},
    };
    for (const auto& c : cardinals) {
        const auto dec = decode_oct_snorm16x2(encode_oct_snorm16x2(c));
        STRATUM_EXPECT_NEAR(dec.x, c.x, 1e-4);
        STRATUM_EXPECT_NEAR(dec.y, c.y, 1e-4);
        STRATUM_EXPECT_NEAR(dec.z, c.z, 1e-4);
    }

    // 1000 random unit vectors across all octants -> error < 1e-3
    stratum::Xoroshiro128Plus rng(1234567ULL);
    double max_err = 0.0;
    for (int i = 0; i < 1000; ++i) {
        const float x = rng.range_f32(-1.0f, 1.0f);
        const float y = rng.range_f32(-1.0f, 1.0f);
        const float z = rng.range_f32(-1.0f, 1.0f);
        const stratum::Vec3 n = stratum::normalize(stratum::Vec3(x, y, z));
        if (stratum::length_sq(n) < 0.5f) continue;
        const auto dec = decode_oct_snorm16x2(encode_oct_snorm16x2(n.to_float3()));
        const double err = stratum::length(stratum::Vec3(dec) - n);
        max_err = std::max(max_err, err);
        STRATUM_EXPECT_TRUE(err < 1e-3);
    }
    STRATUM_EXPECT_TRUE(max_err < 1e-3);
}

STRATUM_TEST(procedural_meshes_and_stmesh_roundtrip) {
    using namespace stratum::assets;
    TempDirGuard tmp("stmesh");

    const char* uris[] = {
        "proc://cube", "proc://sphere", "proc://plane",
        "proc://capsule", "proc://cylinder", "proc://torus"
    };

    for (const char* uri : uris) {
        auto mesh_res = generate_procedural_mesh(uri);
        STRATUM_EXPECT_TRUE(mesh_res.has_value());
        const MeshData& mesh = *mesh_res;
        STRATUM_EXPECT_TRUE(!mesh.vertices.empty());
        STRATUM_EXPECT_TRUE(!mesh.indices.empty());
        STRATUM_EXPECT_EQ(mesh.indices.size() % 3, 0u);
        STRATUM_EXPECT_TRUE(mesh.bounding_sphere.w > 0.0f);

        for (uint32_t idx : mesh.indices) {
            STRATUM_EXPECT_TRUE(idx < mesh.vertices.size());
        }
        for (const PackedVertex& v : mesh.vertices) {
            const stratum::Float3 n = decode_oct_snorm16x2(v.normal_oct);
            const stratum::Float3 t = decode_oct_snorm16x2(v.tangent_oct);
            const float nlen = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            const float tlen = std::sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
            STRATUM_EXPECT_NEAR(nlen, 1.0f, 1e-3);
            STRATUM_EXPECT_NEAR(tlen, 1.0f, 1e-3);
            STRATUM_EXPECT_NEAR(stratum::dot(stratum::Vec3(n), stratum::Vec3(t)), 0.0f, 2e-3);
        }
    }

    auto cube = generate_procedural_mesh("proc://cube");
    STRATUM_EXPECT_TRUE(cube.has_value());
    STRATUM_EXPECT_EQ(cube->vertices.size(), 24u);
    STRATUM_EXPECT_EQ(cube->indices.size(), 36u);

    const fs::path mesh_path = tmp.path / "cube.stmesh";
    STRATUM_EXPECT_TRUE(save_stmesh(mesh_path, *cube).has_value());
    auto loaded = load_stmesh(mesh_path);
    STRATUM_EXPECT_TRUE(loaded.has_value());
    STRATUM_EXPECT_EQ(loaded->vertices.size(), cube->vertices.size());
    STRATUM_EXPECT_EQ(loaded->indices.size(), cube->indices.size());
    STRATUM_EXPECT_TRUE(loaded->vertices == cube->vertices);
    STRATUM_EXPECT_TRUE(loaded->indices == cube->indices);
    STRATUM_EXPECT_NEAR(loaded->aabb_min.x, -0.5f, 1e-5);
    STRATUM_EXPECT_NEAR(loaded->aabb_max.x, 0.5f, 1e-5);
}

STRATUM_TEST(obj_and_gltf_parsing_and_asset_registry_memory) {
    using namespace stratum::assets;
    TempDirGuard tmp("loaders");

    // 1. OBJ with quad face, texcoords, and missing normals (computed automatically)
    const fs::path obj_path = tmp.path / "quad.obj";
    write_file(obj_path,
        "# simple quad\n"
        "v -1 0 -1\n"
        "v  1 0 -1\n"
        "v  1 0  1\n"
        "v -1 0  1\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 1 1\n"
        "vt 0 1\n"
        "f 1/1 2/2 3/3 4/4\n");

    auto obj_res = load_obj(obj_path);
    STRATUM_EXPECT_TRUE(obj_res.has_value());
    STRATUM_EXPECT_EQ(obj_res->vertices.size(), 4u);
    STRATUM_EXPECT_EQ(obj_res->indices.size(), 6u);

    // 2. glTF 2.0 with external .bin file
    std::vector<uint8_t> bin_data;
    const float tri_pos[] = {0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f};
    const float tri_uv[] = {0.0f, 0.0f,  1.0f, 0.0f,  0.0f, 1.0f};
    const uint16_t tri_idx[] = {0, 1, 2};
    const size_t pos_off = 0;
    const size_t uv_off = sizeof(tri_pos);
    const size_t idx_off = uv_off + sizeof(tri_uv);
    bin_data.resize(idx_off + sizeof(tri_idx));
    std::memcpy(bin_data.data() + pos_off, tri_pos, sizeof(tri_pos));
    std::memcpy(bin_data.data() + uv_off, tri_uv, sizeof(tri_uv));
    std::memcpy(bin_data.data() + idx_off, tri_idx, sizeof(tri_idx));
    write_bytes(tmp.path / "tri.bin", bin_data);

    const fs::path gltf_path = tmp.path / "tri.gltf";
    write_file(gltf_path, R"({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "tri.bin", "byteLength": 66 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 24 },
            { "buffer": 0, "byteOffset": 60, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                "indices": 2
            }]
        }]
    })");

    auto gltf_res = load_gltf(gltf_path);
    STRATUM_EXPECT_TRUE(gltf_res.has_value());
    STRATUM_EXPECT_EQ(gltf_res->vertices.size(), 3u);
    STRATUM_EXPECT_EQ(gltf_res->indices.size(), 3u);
    const auto n0 = decode_oct_snorm16x2(gltf_res->vertices[0].normal_oct);
    STRATUM_EXPECT_NEAR(n0.z, 1.0f, 1e-3);

    // 3. glTF 2.0 with embedded base64 buffer
    const fs::path gltf_b64_path = tmp.path / "tri_b64.gltf";
    const std::string b64_uri = "data:application/octet-stream;base64," + base64_encode(bin_data);
    write_file(gltf_b64_path, std::string(R"({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": ")") + b64_uri + R"(", "byteLength": 66 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 60, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }]
    })");
    auto gltf_b64_res = load_gltf(gltf_b64_path);
    STRATUM_EXPECT_TRUE(gltf_b64_res.has_value());
    STRATUM_EXPECT_EQ(gltf_b64_res->vertices.size(), 3u);

    // 4. AssetRegistry caching + MemoryTracker::Assets accounting
    const uint64_t live_before = stratum::MemoryTracker::total_live_bytes();
    {
        AssetRegistry registry;
        auto id_cube = registry.load_mesh("proc://cube");
        auto id_cube2 = registry.load_mesh("proc://cube");
        auto id_obj = registry.load_mesh("quad.obj", tmp.path);
        auto id_gltf = registry.load_mesh("tri.gltf", tmp.path);
        STRATUM_EXPECT_TRUE(id_cube.has_value());
        STRATUM_EXPECT_TRUE(id_cube2.has_value());
        STRATUM_EXPECT_EQ(*id_cube, *id_cube2);
        STRATUM_EXPECT_TRUE(id_obj.has_value());
        STRATUM_EXPECT_TRUE(id_gltf.has_value());
        STRATUM_EXPECT_EQ(registry.mesh_count(), 3u);
        STRATUM_EXPECT_TRUE(registry.tracked_bytes() > 0u);
        STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Assets).current_bytes,
                          registry.tracked_bytes());
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Assets).current_bytes, 0u);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), live_before);
}

STRATUM_TEST(json_roundtrip_and_error_reporting) {
    using namespace stratum::scene;

    JsonValue obj = JsonValue::make_object();
    obj.set("z_first", 42);
    obj.set("a_second", "hello\nworld");
    obj.set("flag", true);
    obj.set("nothing", nullptr);
    JsonValue arr = JsonValue::make_array();
    arr.push_back(1.5);
    arr.push_back(-2.25);
    obj.set("vec", std::move(arr));

    const std::string dumped = dump_json(obj, 2);
    // Insertion order preserved: z_first appears before a_second
    STRATUM_EXPECT_TRUE(dumped.find("z_first") < dumped.find("a_second"));

    auto parsed = parse_json(dumped);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    STRATUM_EXPECT_TRUE(*parsed == obj);

    auto bad = parse_json("{\n  \"ok\": 1,\n  \"bad\": [1, 2,\n}");
    STRATUM_EXPECT_FALSE(bad.has_value());
    STRATUM_EXPECT_EQ(bad.error().code, stratum::ErrorCode::ParseError);
    STRATUM_EXPECT_TRUE(bad.error().message.find("line 4") != std::string::npos);
}

STRATUM_TEST(stscene_dsl_json_validation_and_ecs_instantiation) {
    using namespace stratum::scene;

    const char* src = R"stscene(
    scene "OrbitalFoundry" {
      settings { gravity: [0, -9.81, 0], ambient: [0.08, 0.10, 0.14] }
      camera "MainCamera" { pos: [0, 8, 18], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 500 }
      light "Sun" { type: directional, dir: [-0.5, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
      entity "Base" {
        pos: [1, 2, 3], rot: [0, 90, 0], scale: [1, 1, 1]
        mesh: "proc://cube"
        material: { albedo: [0.8, 0.3, 0.2], roughness: 0.4, metallic: 0.1, emissive: 0.0 }
        physics: { body: dynamic, mass: 2.0, shape: box, half_extents: [0.5, 0.5, 0.5], restitution: 0.3, friction: 0.6 }
      }
      entity "Turret" {
        parent: "Base"
        pos: [0, 1, 0], rot: [0, 0, 0], scale: [0.5, 0.5, 0.5]
        mesh: "proc://sphere"
      }
    }
    )stscene";

    auto parsed = parse_stscene(src);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    STRATUM_EXPECT_TRUE(validate_scene(*parsed).has_value());
    STRATUM_EXPECT_EQ(parsed->entities.size(), 2u);

    // .stscene -> format -> parse roundtrip
    const std::string formatted = format_stscene(*parsed);
    auto reparsed = parse_stscene(formatted);
    STRATUM_EXPECT_TRUE(reparsed.has_value());
    STRATUM_EXPECT_TRUE(*reparsed == *parsed);

    // .stscene <-> JSON roundtrip
    const JsonValue j = scene_to_json(*parsed);
    auto from_j = scene_from_json(j);
    STRATUM_EXPECT_TRUE(from_j.has_value());
    STRATUM_EXPECT_TRUE(*from_j == *parsed);

    // SceneBuilder fluent API + ECS instantiation
    auto built = SceneBuilder("BuilderTest")
        .settings({0.0f, -9.81f, 0.0f}, {0.1f, 0.1f, 0.1f})
        .camera("Cam", {0, 5, 10}, {0, 0, 0})
        .light("Sun", {-0.5f, -1.0f, -0.3f})
        .entity("Parent")
            .pos(10.0f, 0.0f, 0.0f)
            .mesh("proc://cube")
            .pbr({0.9f, 0.2f, 0.1f}, 0.3f, 0.2f)
            .box_physics(stratum::ecs::BodyType::Dynamic, 2.5f)
        .entity("Child")
            .parent("Parent")
            .pos(0.0f, 2.0f, 0.0f)
            .mesh("proc://sphere")
        .build();
    STRATUM_EXPECT_TRUE(built.has_value());

    {
        stratum::ecs::World world;
        stratum::assets::AssetRegistry registry;
        auto emap = instantiate_scene(*built, world, registry);
        STRATUM_EXPECT_TRUE(emap.has_value());
        STRATUM_EXPECT_EQ(emap->entities.size(), 2u);
        STRATUM_EXPECT_EQ(emap->cameras.size(), 1u);
        STRATUM_EXPECT_EQ(emap->lights.size(), 1u);

        const auto child = emap->entities.at("Child");
        const auto* child_tf = world.get<stratum::ecs::TransformComponent>(child);
        STRATUM_EXPECT_TRUE(child_tf != nullptr);
        STRATUM_EXPECT_NEAR(child_tf->world_matrix(0, 3), 10.0f, 1e-4);
        STRATUM_EXPECT_NEAR(child_tf->world_matrix(1, 3), 2.0f, 1e-4);
    }

    // Validation catches errors
    SceneDocument bad_cycle = *built;
    bad_cycle.entities[0].parent = "Child";
    STRATUM_EXPECT_FALSE(validate_scene(bad_cycle).has_value());

    SceneDocument bad_uri = *built;
    bad_uri.entities[0].mesh = "proc://nonexistent";
    STRATUM_EXPECT_FALSE(validate_scene(bad_uri).has_value());

    SceneDocument bad_mass = *built;
    bad_mass.entities[0].physics->mass = 0.0f;
    STRATUM_EXPECT_FALSE(validate_scene(bad_mass).has_value());
}

STRATUM_TEST(scene_cli_init_inspect_add_set_remove_validate_build) {
    using namespace stratum::cli;
    TempDirGuard tmp("cli");
    const fs::path proj_dir = tmp.path / "my_game";

    // 1. init
    STRATUM_EXPECT_TRUE(cmd_init(proj_dir, "my_game").has_value());
    STRATUM_EXPECT_TRUE(fs::exists(proj_dir / "CMakeLists.txt"));
    STRATUM_EXPECT_TRUE(fs::exists(proj_dir / "src" / "main.cpp"));
    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    STRATUM_EXPECT_TRUE(cmd_validate(scene_path).has_value());

    // 2. inspect (text + json)
    auto insp_txt = cmd_inspect(scene_path, false);
    STRATUM_EXPECT_TRUE(insp_txt.has_value());
    STRATUM_EXPECT_TRUE(insp_txt->find("PlayerCrate") != std::string::npos);

    auto insp_json = cmd_inspect(scene_path, true);
    STRATUM_EXPECT_TRUE(insp_json.has_value());
    auto parsed_insp = stratum::scene::parse_json(*insp_json);
    STRATUM_EXPECT_TRUE(parsed_insp.has_value());
    STRATUM_EXPECT_TRUE(parsed_insp->find("summary") != nullptr);

    // 3. add
    AddEntityOptions add_opts;
    add_opts.name = "ExtraTorus";
    add_opts.pos = {3.0f, 1.5f, -2.0f};
    add_opts.mesh = "proc://torus";
    add_opts.has_material = true;
    add_opts.material.albedo = {0.1f, 0.9f, 0.4f, 1.0f};
    add_opts.has_physics = true;
    add_opts.physics.body = stratum::ecs::BodyType::Dynamic;
    add_opts.physics.mass = 1.5f;
    STRATUM_EXPECT_TRUE(cmd_add(scene_path, add_opts).has_value());

    // 4. set
    STRATUM_EXPECT_TRUE(cmd_set(scene_path, "ExtraTorus", "pos", "5,2.5,-1").has_value());
    STRATUM_EXPECT_TRUE(cmd_set(scene_path, "ExtraTorus", "roughness", "0.25").has_value());
    auto after_set = stratum::scene::load_stscene(scene_path);
    STRATUM_EXPECT_TRUE(after_set.has_value());
    bool found_torus = false;
    for (const auto& e : after_set->entities) {
        if (e.name == "ExtraTorus") {
            found_torus = true;
            STRATUM_EXPECT_NEAR(e.pos.x, 5.0f, 1e-5);
            STRATUM_EXPECT_NEAR(e.pos.y, 2.5f, 1e-5);
            STRATUM_EXPECT_NEAR(e.material->roughness, 0.25f, 1e-5);
        }
    }
    STRATUM_EXPECT_TRUE(found_torus);

    // 5. remove
    STRATUM_EXPECT_TRUE(cmd_remove(scene_path, "ExtraTorus").has_value());
    auto after_remove = stratum::scene::load_stscene(scene_path);
    STRATUM_EXPECT_TRUE(after_remove.has_value());
    for (const auto& e : after_remove->entities) {
        STRATUM_EXPECT_NE(e.name, std::string("ExtraTorus"));
    }

    // 6. build (packs all referenced meshes into .stmesh + main.stscene + manifest.json)
    const fs::path build_out = tmp.path / "dist";
    STRATUM_EXPECT_TRUE(cmd_build(scene_path, build_out).has_value());
    STRATUM_EXPECT_TRUE(fs::exists(build_out / "main.stscene"));
    STRATUM_EXPECT_TRUE(fs::exists(build_out / "manifest.json"));
    auto built_scene = stratum::scene::load_stscene(build_out / "main.stscene");
    STRATUM_EXPECT_TRUE(built_scene.has_value());
    for (const auto& e : built_scene->entities) {
        if (!e.mesh.empty()) {
            STRATUM_EXPECT_TRUE(e.mesh.starts_with("assets/"));
            STRATUM_EXPECT_TRUE(e.mesh.ends_with(".stmesh"));
            STRATUM_EXPECT_TRUE(fs::exists(build_out / e.mesh));
        }
    }
    auto manifest_json = stratum::scene::parse_json(read_file_str(build_out / "manifest.json"));
    STRATUM_EXPECT_TRUE(manifest_json.has_value());
    const auto* assets_arr = manifest_json->find("assets");
    STRATUM_EXPECT_TRUE(assets_arr && assets_arr->is_array() && assets_arr->array_val.size() == 3u);

    // 7. run_authoring_cli argv dispatch
    std::string cmd0 = "stratum";
    std::string cmd1 = "validate";
    std::string cmd2 = (build_out / "main.stscene").string();
    char* argv[] = {cmd0.data(), cmd1.data(), cmd2.data()};
    STRATUM_EXPECT_EQ(run_authoring_cli(3, argv), 0);

    // 8. Verify StratumConfig.cmake works for scaffolded projects when full Stratum is built
    const fs::path bin_dir(STRATUM_TEST_BINARY_DIR);
    const fs::path src_dir(STRATUM_TEST_SOURCE_DIR);
    const bool has_render_lib =
        fs::exists(bin_dir / "src/render/libstratum_render.a") ||
        fs::exists(bin_dir / "src/render/stratum_render.lib");
    const bool has_physics_lib =
        fs::exists(bin_dir / "src/physics/libstratum_physics.a") ||
        fs::exists(bin_dir / "src/physics/stratum_physics.lib");
    if (fs::exists(bin_dir / "StratumConfig.cmake") &&
        fs::exists(src_dir / "include/stratum/render/renderer.hpp") &&
        fs::exists(src_dir / "include/stratum/physics/physics_world.hpp") &&
        has_render_lib && has_physics_lib) {
        const fs::path cmake_exe = stratum::core::os_find_executable("cmake");
        STRATUM_EXPECT_FALSE(cmake_exe.empty());
        if (!cmake_exe.empty()) {
            const fs::path game_build = proj_dir / "build";
            std::vector<std::string> cfg_args = {
                "-S", proj_dir.string(),
                "-B", game_build.string(),
                "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_PREFIX_PATH=" + bin_dir.string()
            };
#ifdef STRATUM_CXX_COMPILER
            if constexpr (!std::string_view(STRATUM_CXX_COMPILER).empty()) {
                cfg_args.push_back(std::string("-DCMAKE_CXX_COMPILER=") + STRATUM_CXX_COMPILER);
            } else
#endif
            if (const char* cxx_env = std::getenv("CXX"); cxx_env != nullptr && cxx_env[0] != '\0') {
                cfg_args.push_back(std::string("-DCMAKE_CXX_COMPILER=") + cxx_env);
            }
            std::string cfg_out;
            auto cfg_rc = stratum::core::os_run_process(cmake_exe, cfg_args, &cfg_out);
            STRATUM_EXPECT_TRUE(cfg_rc.has_value() && *cfg_rc == 0);

            std::string bld_out;
            auto bld_rc = stratum::core::os_run_process(cmake_exe, {
                "--build", game_build.string()
            }, &bld_out);
            STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);
        }
    }
}

STRATUM_TEST(regression_gltf_overflow_and_negative_offsets) {
    using namespace stratum::assets;
    TempDirGuard tmp("gltf_overflow");

    // 48-byte valid buffer (4 vec3s)
    std::vector<uint8_t> bin_data(48, 0);
    write_bytes(tmp.path / "buf.bin", bin_data);

    // (a) Negative byteOffset wraparound (-1000 + 1000 == 0)
    const fs::path neg_off_gltf = tmp.path / "neg_off.gltf";
    write_file(neg_off_gltf, R"({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "buf.bin", "byteLength": 48 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": -1000, "byteLength": 36 }
        ],
        "accessors": [
            { "bufferView": 0, "byteOffset": 1000, "componentType": 5126, "count": 3, "type": "VEC3" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    })");
    auto neg_res = load_gltf(neg_off_gltf);
    STRATUM_EXPECT_FALSE(neg_res.has_value());
    STRATUM_EXPECT_EQ(neg_res.error().code, stratum::ErrorCode::ParseError);

    // (b) (count - 1) * stride 64-bit integer overflow:
    //     count = 281474976710657 (2^48 + 1), byteStride = 65536 (2^16) => (count-1)*stride = 2^64 == 0
    const fs::path mul_overflow_gltf = tmp.path / "mul_overflow.gltf";
    write_file(mul_overflow_gltf, R"({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "buf.bin", "byteLength": 48 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteStride": 65536, "byteLength": 48 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 281474976710657, "type": "VEC3" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    })");
    auto mul_res = load_gltf(mul_overflow_gltf);
    STRATUM_EXPECT_FALSE(mul_res.has_value());
    STRATUM_EXPECT_EQ(mul_res.error().code, stratum::ErrorCode::ParseError);
}

STRATUM_TEST(regression_json_deep_nesting_guard) {
    TempDirGuard tmp("deep_json");
    constexpr size_t kDepth = 20000;

    // 20,000 nested '[' arrays
    std::string deep_arr(kDepth, '[');
    deep_arr.push_back('0');
    deep_arr.append(kDepth, ']');

    auto arr_res = stratum::scene::parse_json(deep_arr);
    STRATUM_EXPECT_FALSE(arr_res.has_value());
    STRATUM_EXPECT_EQ(arr_res.error().code, stratum::ErrorCode::ParseError);

    // 20,000 nested '{ "a": ... }' objects
    std::string deep_obj;
    deep_obj.reserve(kDepth * 7);
    for (size_t i = 0; i < kDepth; ++i) deep_obj += "{\"a\":";
    deep_obj += "1";
    for (size_t i = 0; i < kDepth; ++i) deep_obj += "}";

    auto obj_res = stratum::scene::parse_json(deep_obj);
    STRATUM_EXPECT_FALSE(obj_res.has_value());
    STRATUM_EXPECT_EQ(obj_res.error().code, stratum::ErrorCode::ParseError);

    // 20,000 nested '[' inside load_gltf (GltfJsonParser)
    const fs::path deep_gltf = tmp.path / "deep.gltf";
    write_file(deep_gltf, deep_arr);
    auto gltf_res = stratum::assets::load_gltf(deep_gltf);
    STRATUM_EXPECT_FALSE(gltf_res.has_value());
    STRATUM_EXPECT_EQ(gltf_res.error().code, stratum::ErrorCode::ParseError);
}

STRATUM_TEST(regression_stscene_damping_roundtrip) {
    using namespace stratum::scene;

    ScenePhysics phys;
    phys.body = stratum::ecs::BodyType::Dynamic;
    phys.mass = 3.0f;
    phys.linear_damping = 0.25f;
    phys.angular_damping = 0.42f;

    auto doc = SceneBuilder("DampingRoundtrip")
        .entity("DampedBox")
            .mesh("proc://cube")
            .physics(phys)
        .build();
    STRATUM_EXPECT_TRUE(doc.has_value());

    const std::string formatted = format_stscene(*doc);
    STRATUM_EXPECT_TRUE(formatted.find("linear_damping") != std::string::npos);
    STRATUM_EXPECT_TRUE(formatted.find("angular_damping") != std::string::npos);

    auto reparsed = parse_stscene(formatted);
    STRATUM_EXPECT_TRUE(reparsed.has_value());
    STRATUM_EXPECT_TRUE(reparsed->entities[0].physics.has_value());
    STRATUM_EXPECT_NEAR(reparsed->entities[0].physics->linear_damping, 0.25f, 1e-5);
    STRATUM_EXPECT_NEAR(reparsed->entities[0].physics->angular_damping, 0.42f, 1e-5);
}

STRATUM_TEST(scene_cli_inspect_json_structured_errors_and_summary) {
    using namespace stratum::scene;
    TempDirGuard tmp("cli_inspect_json");
    const fs::path proj_dir = tmp.path / "json_proj";
    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";
    const fs::path missing_path = tmp.path / "missing.stscene";
    const fs::path malformed_path = tmp.path / "malformed.stscene";

    const auto init_res = invoke_cli_captured({"stratum", "init", proj_dir.string(), "--name", "JsonProj"});
    STRATUM_EXPECT_EQ(init_res.exit_code, 0);

    write_file(malformed_path, "scene \"Broken\" {\n  entity \"Bad\" { pos: [1, 2\n");

    struct ErrorCase {
        std::vector<std::string> args;
        std::string expected_code;
    };
    const ErrorCase cases[] = {
        {{"stratum", "inspect", "--json"}, "InvalidArgument"},
        {{"stratum", "inspect", missing_path.string(), "--json"}, "NotFound"},
        {{"stratum", "inspect", "--json", malformed_path.string()}, "ParseError"},
        {{"stratum", "inspect", malformed_path.string(), "--json"}, "ParseError"},
        {{"stratum", "inspect", "--unknown-flag", "--json"}, "InvalidArgument"},
    };

    for (const ErrorCase& tc : cases) {
        const auto res = invoke_cli_captured(tc.args);
        STRATUM_EXPECT_EQ(res.exit_code, 1);
        STRATUM_EXPECT_TRUE(res.stderr_str.empty());

        std::string_view out_sv(res.stdout_str);
        while (!out_sv.empty() && (out_sv.front() == ' ' || out_sv.front() == '\n' ||
                                   out_sv.front() == '\r' || out_sv.front() == '\t')) {
            out_sv.remove_prefix(1);
        }
        STRATUM_EXPECT_TRUE(!out_sv.empty() && out_sv.front() == '{');

        auto parsed = parse_json(res.stdout_str);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* ok_val = parsed->find("ok");
            STRATUM_EXPECT_TRUE(ok_val && ok_val->is_bool() && !ok_val->bool_val);
            const auto* err_obj = parsed->find("error");
            STRATUM_EXPECT_TRUE(err_obj && err_obj->is_object());
            if (err_obj) {
                const auto* code_val = err_obj->find("code");
                const auto* msg_val = err_obj->find("message");
                STRATUM_EXPECT_TRUE(code_val && code_val->is_string() && !code_val->string_val.empty());
                STRATUM_EXPECT_TRUE(msg_val && msg_val->is_string() && !msg_val->string_val.empty());
                if (code_val && code_val->is_string()) {
                    STRATUM_EXPECT_EQ(code_val->string_val, tc.expected_code);
                }
            }
        }
    }

    const std::vector<std::vector<std::string>> ok_cases = {
        {"stratum", "inspect", scene_path.string(), "--json"},
        {"stratum", "inspect", "--json", scene_path.string()},
    };
    for (const auto& args : ok_cases) {
        const auto ok_res = invoke_cli_captured(args);
        STRATUM_EXPECT_EQ(ok_res.exit_code, 0);
        STRATUM_EXPECT_TRUE(ok_res.stderr_str.empty());
        auto parsed = parse_json(ok_res.stdout_str);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* summary = parsed->find("summary");
            STRATUM_EXPECT_TRUE(summary && summary->is_object());
            if (summary) {
                const auto* valid = summary->find("valid");
                STRATUM_EXPECT_TRUE(valid && valid->is_bool() && valid->bool_val);
            }
        }
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(scene_cli_confirmations_and_init_template_cwd_independence) {
    TempDirGuard tmp("cli_confirm");
    const fs::path proj_dir = tmp.path / "confirm_app";
    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";
    const fs::path custom_dist = tmp.path / "custom_dist";

    // 1. init confirmation + generated template checks
    const auto init_res = invoke_cli_captured({"stratum", "init", proj_dir.string(), "--name", "ConfirmApp"});
    STRATUM_EXPECT_EQ(init_res.exit_code, 0);
    STRATUM_EXPECT_TRUE(init_res.stderr_str.empty());
    STRATUM_EXPECT_TRUE(init_res.stdout_str.find("Initialized Stratum project") != std::string::npos);
    STRATUM_EXPECT_TRUE(init_res.stdout_str.find("ConfirmApp") != std::string::npos);

    const std::string cmake_txt = read_file_str(proj_dir / "CMakeLists.txt");
    const std::string main_cpp = read_file_str(proj_dir / "src" / "main.cpp");
    STRATUM_EXPECT_TRUE(cmake_txt.find("STRATUM_PROJECT_SOURCE_DIR") != std::string::npos);
    STRATUM_EXPECT_TRUE(main_cpp.find("resolve_scene_path") != std::string::npos);
    STRATUM_EXPECT_TRUE(main_cpp.find("STRATUM_PROJECT_SOURCE_DIR") != std::string::npos);
    STRATUM_EXPECT_TRUE(main_cpp.find("apply_impulse") != std::string::npos);

    // 2. add confirmation
    const auto add_res = invoke_cli_captured({
        "stratum", "add", scene_path.string(),
        "--name", "ConfirmCrate",
        "--pos", "1,2,3",
        "--mesh", "proc://cube"
    });
    STRATUM_EXPECT_EQ(add_res.exit_code, 0);
    STRATUM_EXPECT_TRUE(add_res.stderr_str.empty());
    STRATUM_EXPECT_TRUE(add_res.stdout_str.find("Added entity") != std::string::npos);
    STRATUM_EXPECT_TRUE(add_res.stdout_str.find("ConfirmCrate") != std::string::npos);

    // 3. set confirmation
    const auto set_res = invoke_cli_captured({
        "stratum", "set", scene_path.string(),
        "ConfirmCrate", "pos", "2,3,4"
    });
    STRATUM_EXPECT_EQ(set_res.exit_code, 0);
    STRATUM_EXPECT_TRUE(set_res.stderr_str.empty());
    STRATUM_EXPECT_TRUE(set_res.stdout_str.find("Updated") != std::string::npos);
    STRATUM_EXPECT_TRUE(set_res.stdout_str.find("ConfirmCrate.pos") != std::string::npos);

    // 4. remove confirmation
    const auto rm_res = invoke_cli_captured({
        "stratum", "remove", scene_path.string(),
        "ConfirmCrate"
    });
    STRATUM_EXPECT_EQ(rm_res.exit_code, 0);
    STRATUM_EXPECT_TRUE(rm_res.stderr_str.empty());
    STRATUM_EXPECT_TRUE(rm_res.stdout_str.find("Removed entity") != std::string::npos);
    STRATUM_EXPECT_TRUE(rm_res.stdout_str.find("ConfirmCrate") != std::string::npos);

    // 5. build confirmation (default --out and explicit --out)
    const auto build_def_res = invoke_cli_captured({"stratum", "build", scene_path.string()});
    STRATUM_EXPECT_EQ(build_def_res.exit_code, 0);
    STRATUM_EXPECT_TRUE(build_def_res.stderr_str.empty());
    STRATUM_EXPECT_TRUE(build_def_res.stdout_str.find("Built scene bundle") != std::string::npos);
    STRATUM_EXPECT_TRUE(fs::exists(proj_dir / "scenes" / "build" / "main.stscene"));
    STRATUM_EXPECT_TRUE(fs::exists(proj_dir / "scenes" / "build" / "manifest.json"));

    const auto build_out_res = invoke_cli_captured({
        "stratum", "build", scene_path.string(),
        "--out", custom_dist.string()
    });
    STRATUM_EXPECT_EQ(build_out_res.exit_code, 0);
    STRATUM_EXPECT_TRUE(build_out_res.stderr_str.empty());
    STRATUM_EXPECT_TRUE(build_out_res.stdout_str.find("Built scene bundle") != std::string::npos);
    STRATUM_EXPECT_TRUE(build_out_res.stdout_str.find(custom_dist.string()) != std::string::npos);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(regression_cli_and_stscene_reject_nan_inf) {
    using namespace stratum::scene;
    TempDirGuard tmp("cli_nan_inf");
    const fs::path proj_dir = tmp.path / "nan_proj";
    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";

    const auto init_res = invoke_cli_captured({"stratum", "init", proj_dir.string(), "--name", "NanProj"});
    STRATUM_EXPECT_EQ(init_res.exit_code, 0);
    const std::string original_scene = read_file_str(scene_path);

    // CLI set must reject nan and inf without modifying .stscene on disk
    const auto nan_res = invoke_cli_captured({
        "stratum", "set", scene_path.string(), "PlayerCrate", "roughness", "nan"
    });
    STRATUM_EXPECT_NE(nan_res.exit_code, 0);
    STRATUM_EXPECT_EQ(read_file_str(scene_path), original_scene);

    const auto inf_res = invoke_cli_captured({
        "stratum", "set", scene_path.string(), "PlayerCrate", "pos", "inf,0,0"
    });
    STRATUM_EXPECT_NE(inf_res.exit_code, 0);
    STRATUM_EXPECT_EQ(read_file_str(scene_path), original_scene);

    // parse_stscene / validate_scene reject NaN/Inf values
    auto base_doc = parse_stscene(original_scene);
    STRATUM_EXPECT_TRUE(base_doc.has_value());
    if (base_doc) {
        SceneDocument nan_doc = *base_doc;
        nan_doc.entities[1].pos.x = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(validate_scene(nan_doc).has_value());

        SceneDocument inf_doc = *base_doc;
        inf_doc.entities[1].material->roughness = std::numeric_limits<float>::infinity();
        STRATUM_EXPECT_FALSE(validate_scene(inf_doc).has_value());
    }

    auto parsed_nan = parse_stscene("scene \"Bad\" { entity \"E\" { pos: [nan, 0, 0] } }");
    STRATUM_EXPECT_TRUE(!parsed_nan.has_value() || !validate_scene(*parsed_nan).has_value());
    auto parsed_inf = parse_stscene("scene \"Bad\" { entity \"E\" { pos: [inf, 0, 0] } }");
    STRATUM_EXPECT_TRUE(!parsed_inf.has_value() || !validate_scene(*parsed_inf).has_value());

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(scene_cli_build_packages_all_dependencies_and_survives_source_deletion) {
    using namespace stratum::cli;
    using namespace stratum::scene;
    TempDirGuard tmp("cli_build_all_deps");

    auto crc32_ieee = [](std::span<const uint8_t> data) -> uint32_t {
        uint32_t crc = 0xFFFFFFFFu;
        for (uint8_t b : data) {
            crc ^= b;
            for (int i = 0; i < 8; ++i) {
                crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
            }
        }
        return ~crc;
    };
    auto adler32 = [](std::span<const uint8_t> data) -> uint32_t {
        uint32_t s1 = 1u, s2 = 0u;
        for (uint8_t b : data) {
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        return (s2 << 16) | s1;
    };
    auto make_stored_png = [&](uint32_t w, uint32_t h, std::span<const uint8_t> rgba) {
        auto push_be32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
        };
        auto push_chunk = [&](std::vector<uint8_t>& out, const char tag[4], std::span<const uint8_t> payload) {
            push_be32(out, static_cast<uint32_t>(payload.size()));
            const size_t start = out.size();
            out.insert(out.end(), tag, tag + 4);
            out.insert(out.end(), payload.begin(), payload.end());
            push_be32(out, crc32_ieee(std::span<const uint8_t>(out.data() + start, 4 + payload.size())));
        };
        std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        std::vector<uint8_t> ihdr;
        push_be32(ihdr, w);
        push_be32(ihdr, h);
        ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
        push_chunk(png, "IHDR", ihdr);
        std::vector<uint8_t> raw;
        for (uint32_t y = 0; y < h; ++y) {
            raw.push_back(0);
            raw.insert(raw.end(), rgba.begin() + static_cast<ptrdiff_t>(y * w * 4u),
                       rgba.begin() + static_cast<ptrdiff_t>((y + 1u) * w * 4u));
        }
        std::vector<uint8_t> zlib = {0x78, 0x01, 0x01};
        const uint16_t len = static_cast<uint16_t>(raw.size());
        const uint16_t nlen = static_cast<uint16_t>(~len);
        zlib.push_back(static_cast<uint8_t>(len & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
        zlib.insert(zlib.end(), raw.begin(), raw.end());
        push_be32(zlib, adler32(raw));
        push_chunk(png, "IDAT", zlib);
        push_chunk(png, "IEND", {});
        return png;
    };
    auto make_minimal_wav = []() -> std::vector<uint8_t> {
        std::vector<uint8_t> wav;
        auto push_tag = [&](const char tag[4]) { wav.insert(wav.end(), tag, tag + 4); };
        auto push_u16 = [&](uint16_t v) {
            wav.push_back(static_cast<uint8_t>(v & 0xFFu));
            wav.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        };
        auto push_u32 = [&](uint32_t v) {
            wav.push_back(static_cast<uint8_t>(v & 0xFFu));
            wav.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            wav.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            wav.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        constexpr uint32_t kSamples = 64u;
        constexpr uint32_t kDataBytes = kSamples * 2u;
        push_tag("RIFF"); push_u32(36u + kDataBytes); push_tag("WAVE");
        push_tag("fmt "); push_u32(16u); push_u16(1u); push_u16(1u);
        push_u32(48000u); push_u32(96000u); push_u16(2u); push_u16(16u);
        push_tag("data"); push_u32(kDataBytes);
        for (uint32_t i = 0; i < kSamples; ++i) {
            const int16_t s = static_cast<int16_t>((i & 1u) ? 4000 : -4000);
            push_u16(static_cast<uint16_t>(s));
        }
        return wav;
    };

    {
        const fs::path src_dir = tmp.path / "source_project";
        const fs::path dist_dir = tmp.path / "dist_bundle";
        fs::create_directories(src_dir / "meshes");
        fs::create_directories(src_dir / "textures");
        fs::create_directories(src_dir / "rigs");
        fs::create_directories(src_dir / "audio");
        fs::create_directories(src_dir / "scripts");

        // 1. OBJ mesh
        write_file(src_dir / "meshes" / "tri.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\n"
            "vn 0 0 1\n"
            "f 1/1/1 2/2/1 3/3/1\n");

        // 2. PNG (albedo), TGA (normal), PPM (orm)
        const std::vector<uint8_t> png_rgba = {
            220, 40, 20, 255,   30, 210, 40, 255,
            25, 45, 230, 255,   240, 220, 10, 255
        };
        write_bytes(src_dir / "textures" / "albedo.png", make_stored_png(2u, 2u, png_rgba));

        std::vector<uint8_t> tga(18u + 16u, 0u);
        tga[2] = 2; tga[12] = 2; tga[14] = 2; tga[16] = 32; tga[17] = 0x20;
        // BGRA = (255, 128, 128, 255) -> RGBA = (128, 128, 255, 255) flat tangent-space normal
        for (size_t p = 0; p < 4u; ++p) {
            tga[18 + p * 4 + 0] = 255;
            tga[18 + p * 4 + 1] = 128;
            tga[18 + p * 4 + 2] = 128;
            tga[18 + p * 4 + 3] = 255;
        }
        write_bytes(src_dir / "textures" / "normal.tga", tga);

        const std::string ppm_hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> ppm(ppm_hdr.begin(), ppm_hdr.end());
        const std::array<uint8_t, 12> orm_rgb = {
            255, 120, 20,   255, 120, 20,
            255, 120, 20,   255, 120, 20
        };
        ppm.insert(ppm.end(), orm_rgb.begin(), orm_rgb.end());
        write_bytes(src_dir / "textures" / "orm.ppm", ppm);

        // 3. Skeleton .gltf referencing external .bin buffer
        const std::vector<uint8_t> rig_bin = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        write_bytes(src_dir / "rigs" / "hero_data.bin", rig_bin);
        write_file(src_dir / "rigs" / "hero.gltf",
            R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "hero_data.bin", "byteLength": 16 }]
})");

        // 4. File-backed WAV audio & scripts (including a valid 0-byte empty script stub)
        const std::vector<uint8_t> wav_bytes = make_minimal_wav();
        write_bytes(src_dir / "audio" / "beep.wav", wav_bytes);
        const std::string script_txt = "on_update { add_pos(0.5 * dt, 0.0, 0.0) }\n";
        write_file(src_dir / "scripts" / "mover.stscript", script_txt);
        write_file(src_dir / "scripts" / "empty_stub.stscript", "");

        // 5. Author scene referencing every dependency type
        auto doc_res = SceneBuilder("PackAllDeps")
            .camera("MainCam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f})
            .entity("TexturedMesh")
                .pos(0.0f, 1.0f, 0.0f)
                .mesh("meshes/tri.obj")
                .pbr({1.0f, 1.0f, 1.0f}, 0.4f, 0.1f)
            .entity("Hero")
                .pos(2.0f, 0.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.8f, 0.3f, 0.2f}, 0.5f, 0.0f)
            .entity("SynthBeacon")
                .pos(-2.0f, 0.0f, 0.0f)
                .mesh("proc://sphere")
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        SceneDocument doc = *doc_res;
        doc.entities[0].material->albedo_tex = "textures/albedo.png";
        doc.entities[0].material->normal_tex = "textures/normal.tga";
        doc.entities[0].material->orm_tex = "textures/orm.ppm";
        doc.entities[0].material->emissive_tex = "tex://checker";
        doc.entities[1].skeleton = SceneSkeleton{.uri = "rigs/hero.gltf", .clip = 0, .speed = 1.0f, .playing = true, .looping = true};
        doc.entities[1].audio = SceneAudio{.uri = "audio/beep.wav", .volume = 0.7f, .playing = true};
        doc.entities[1].script = SceneScript{.uri = "scripts/mover.stscript", .kind = "vm", .enabled = true};
        doc.entities[2].audio = SceneAudio{.uri = "audio://sine/440", .volume = 0.4f, .playing = true};
        doc.entities[2].script = SceneScript{.uri = "scripts/empty_stub.stscript", .kind = "vm", .enabled = true};

        const fs::path scene_path = src_dir / "main.stscene";
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, doc).has_value());

        // Build self-contained bundle
        STRATUM_EXPECT_TRUE(cmd_build(scene_path, dist_dir).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "main.stscene"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "manifest.json"));

        // Inspect manifest for all asset types
        auto manifest = parse_json(read_file_str(dist_dir / "manifest.json"));
        STRATUM_EXPECT_TRUE(manifest.has_value());
        std::unordered_map<std::string, uint32_t> type_counts;
        if (manifest) {
            const auto* arr = manifest->find("assets");
            STRATUM_EXPECT_TRUE(arr && arr->is_array());
            if (arr) {
                for (const JsonValue& item : arr->array_val) {
                    const auto* ty = item.find("type");
                    const auto* packed = item.find("packed_path");
                    STRATUM_EXPECT_TRUE(ty && ty->is_string());
                    STRATUM_EXPECT_TRUE(packed && packed->is_string());
                    if (ty && packed) {
                        ++type_counts[ty->string_val];
                        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / packed->string_val));
                    }
                }
            }
        }
        STRATUM_EXPECT_EQ(type_counts["mesh"], 3u);
        STRATUM_EXPECT_EQ(type_counts["texture"], 4u);
        STRATUM_EXPECT_EQ(type_counts["skeleton"], 1u);
        STRATUM_EXPECT_EQ(type_counts["buffer"], 1u);
        STRATUM_EXPECT_EQ(type_counts["audio"], 1u);
        STRATUM_EXPECT_EQ(type_counts["script"], 2u);

        // DELETE entire original source directory before loading exported bundle!
        std::error_code rm_ec;
        fs::remove_all(src_dir, rm_ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));

        // Load exported bundle through a brand-new AssetRegistry & ecs::World
        auto dist_doc_res = load_stscene(dist_dir / "main.stscene");
        STRATUM_EXPECT_TRUE(dist_doc_res.has_value());
        const SceneDocument& dist_doc = *dist_doc_res;

        // Verify all file-backed URIs were rewritten to assets/ while audio:// stayed untouched
        STRATUM_EXPECT_TRUE(dist_doc.entities[0].mesh.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[0].material->albedo_tex.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[0].material->albedo_tex.ends_with(".sttex"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[0].material->normal_tex.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[0].material->orm_tex.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[0].material->emissive_tex.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[1].skeleton->uri.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[1].audio->uri.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(dist_doc.entities[1].script->uri.starts_with("assets/"));
        STRATUM_EXPECT_EQ(dist_doc.entities[2].audio->uri, std::string("audio://sine/440"));

        stratum::ecs::World fresh_world;
        stratum::assets::AssetRegistry fresh_registry;
        auto emap = instantiate_scene(dist_doc, fresh_world, fresh_registry, dist_dir);
        STRATUM_EXPECT_TRUE(emap.has_value());
        if (emap) {
            const stratum::ecs::Entity tm = emap->entities.at("TexturedMesh");
            const auto* mc = fresh_world.get<stratum::ecs::MaterialComponent>(tm);
            STRATUM_EXPECT_TRUE(mc != nullptr);
            if (mc) {
                const auto* alb = fresh_registry.get_texture(mc->albedo_tex_id);
                const auto* nrm = fresh_registry.get_texture(mc->normal_tex_id);
                const auto* orm = fresh_registry.get_texture(mc->orm_tex_id);
                const auto* emi = fresh_registry.get_texture(mc->emissive_tex_id);
                STRATUM_EXPECT_TRUE(alb != nullptr && alb->width == 2u && alb->height == 2u && alb->srgb);
                STRATUM_EXPECT_TRUE(nrm != nullptr && nrm->width == 2u && nrm->height == 2u && !nrm->srgb);
                STRATUM_EXPECT_TRUE(orm != nullptr && orm->width == 2u && orm->height == 2u && !orm->srgb);
                STRATUM_EXPECT_TRUE(emi != nullptr && emi->srgb);
                if (alb) {
                    STRATUM_EXPECT_TRUE(alb->rgba8 == png_rgba);
                }
                if (nrm) {
                    STRATUM_EXPECT_EQ(nrm->rgba8[0], 128u);
                    STRATUM_EXPECT_EQ(nrm->rgba8[1], 128u);
                    STRATUM_EXPECT_EQ(nrm->rgba8[2], 255u);
                }
                if (orm) {
                    STRATUM_EXPECT_EQ(orm->rgba8[0], 255u);
                    STRATUM_EXPECT_EQ(orm->rgba8[1], 120u);
                    STRATUM_EXPECT_EQ(orm->rgba8[2], 20u);
                }
            }
        }

        // Verify packed skeleton .gltf rewrote its buffer URI to a co-located .bin inside assets/
        const fs::path packed_gltf = dist_dir / dist_doc.entities[1].skeleton->uri;
        auto gltf_j = parse_json(read_file_str(packed_gltf));
        STRATUM_EXPECT_TRUE(gltf_j.has_value());
        if (gltf_j) {
            const auto* bufs = gltf_j->find("buffers");
            STRATUM_EXPECT_TRUE(bufs && bufs->is_array() && bufs->array_val.size() == 1u);
            if (bufs && bufs->is_array() && !bufs->array_val.empty()) {
                const auto* bu = bufs->array_val[0].find("uri");
                STRATUM_EXPECT_TRUE(bu && bu->is_string() && bu->string_val.ends_with(".bin"));
                if (bu) {
                    const fs::path packed_bin = packed_gltf.parent_path() / bu->string_val;
                    STRATUM_EXPECT_TRUE(fs::exists(packed_bin));
                    STRATUM_EXPECT_EQ(fs::file_size(packed_bin), rig_bin.size());
                }
            }
        }

        // Verify packed audio and script contents (including 0-byte empty stub)
        STRATUM_EXPECT_EQ(fs::file_size(dist_dir / dist_doc.entities[1].audio->uri), wav_bytes.size());
        STRATUM_EXPECT_EQ(read_file_str(dist_dir / dist_doc.entities[1].script->uri), script_txt);
        STRATUM_EXPECT_TRUE(dist_doc.entities[2].script->uri.starts_with("assets/"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / dist_doc.entities[2].script->uri));
        STRATUM_EXPECT_EQ(fs::file_size(dist_dir / dist_doc.entities[2].script->uri), 0u);

        // Missing dependency failure checks (NotFound)
        const fs::path bad_dir = tmp.path / "missing_dep_tests";
        fs::create_directories(bad_dir);
        auto expect_missing_fails = [&](const std::string& tag, auto mutate_fn) {
            auto base = SceneBuilder("BadDep")
                .camera("MainCam", {0.0f, 2.0f, 6.0f}, {0.0f, 0.0f, 0.0f})
                .entity("E")
                    .mesh("proc://cube")
                    .pbr({1.0f, 1.0f, 1.0f}, 0.5f, 0.0f)
                .build();
            STRATUM_EXPECT_TRUE(base.has_value());
            mutate_fn(*base);
            const fs::path sp = bad_dir / (tag + ".stscene");
            STRATUM_EXPECT_TRUE(save_stscene(sp, *base).has_value());
            const auto res = cmd_build(sp, bad_dir / ("out_" + tag));
            STRATUM_EXPECT_FALSE(res.has_value());
            if (!res) {
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(res.error().code),
                                  static_cast<uint32_t>(stratum::ErrorCode::NotFound));
            }
        };

        expect_missing_fails("tex", [](SceneDocument& d) {
            d.entities[0].material->albedo_tex = "missing_albedo.png";
        });
        expect_missing_fails("skel", [](SceneDocument& d) {
            d.entities[0].skeleton = SceneSkeleton{.uri = "missing_rig.gltf"};
        });
        write_file(bad_dir / "dangling_buf.gltf",
                   R"({ "asset": { "version": "2.0" }, "buffers": [{ "uri": "missing.bin", "byteLength": 16 }] })");
        expect_missing_fails("bin", [](SceneDocument& d) {
            d.entities[0].skeleton = SceneSkeleton{.uri = "dangling_buf.gltf"};
        });
        expect_missing_fails("audio", [](SceneDocument& d) {
            d.entities[0].audio = SceneAudio{.uri = "missing.wav"};
        });
        expect_missing_fails("script", [](SceneDocument& d) {
            d.entities[0].script = SceneScript{.uri = "missing.stscript", .kind = "vm"};
        });
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(asset_registry_relative_path_isolation_and_canonical_dedup) {
    using namespace stratum::assets;
    using namespace stratum::cli;
    using namespace stratum::scene;
    TempDirGuard tmp("asset_rel_path_04");

    auto make_solid_ppm = [](uint8_t r, uint8_t g, uint8_t b) -> std::vector<uint8_t> {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) {
            out.push_back(r);
            out.push_back(g);
            out.push_back(b);
        }
        return out;
    };

    auto make_solid_png = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a) -> std::vector<uint8_t> {
        auto crc32 = [](std::span<const uint8_t> data) -> uint32_t {
            uint32_t crc = 0xFFFFFFFFu;
            for (uint8_t byte : data) {
                crc ^= byte;
                for (int i = 0; i < 8; ++i) {
                    crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
                }
            }
            return ~crc;
        };
        auto adler32 = [](std::span<const uint8_t> data) -> uint32_t {
            uint32_t s1 = 1u, s2 = 0u;
            for (uint8_t byte : data) {
                s1 = (s1 + byte) % 65521u;
                s2 = (s2 + s1) % 65521u;
            }
            return (s2 << 16) | s1;
        };
        auto push_be32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
        };
        auto push_chunk = [&](std::vector<uint8_t>& out, const char tag[4], std::span<const uint8_t> payload) {
            push_be32(out, static_cast<uint32_t>(payload.size()));
            const size_t start = out.size();
            out.insert(out.end(), tag, tag + 4);
            out.insert(out.end(), payload.begin(), payload.end());
            push_be32(out, crc32(std::span<const uint8_t>(out.data() + start, 4 + payload.size())));
        };

        std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        std::vector<uint8_t> ihdr;
        push_be32(ihdr, 2u);
        push_be32(ihdr, 2u);
        ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
        push_chunk(png, "IHDR", ihdr);

        std::vector<uint8_t> raw;
        for (int y = 0; y < 2; ++y) {
            raw.push_back(0);
            for (int x = 0; x < 2; ++x) {
                raw.insert(raw.end(), {r, g, b, a});
            }
        }
        std::vector<uint8_t> zlib = {0x78, 0x01, 0x01};
        const uint16_t len = static_cast<uint16_t>(raw.size());
        const uint16_t nlen = static_cast<uint16_t>(~len);
        zlib.push_back(static_cast<uint8_t>(len & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
        zlib.insert(zlib.end(), raw.begin(), raw.end());
        push_be32(zlib, adler32(raw));
        push_chunk(png, "IDAT", zlib);
        push_chunk(png, "IEND", {});
        return png;
    };

    {
        const fs::path dir_a = tmp.path / "dir_a";
        const fs::path dir_b = tmp.path / "dir_b";
        fs::create_directories(dir_a / "sub");
        fs::create_directories(dir_b / "sub");

        // Distinct textures with identical relative filenames across dir_a and dir_b
        write_bytes(dir_a / "albedo.png", make_solid_png(250, 15, 25, 255));
        write_bytes(dir_b / "albedo.png", make_solid_png(20, 30, 245, 255));
        write_bytes(dir_a / "diffuse.ppm", make_solid_ppm(10, 230, 40));
        write_bytes(dir_b / "diffuse.ppm", make_solid_ppm(240, 220, 15));

        // Distinct meshes with identical relative filename prop.obj across dir_a and dir_b
        write_file(dir_a / "prop.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vn 0 0 1\nf 1//1 2//1 3//1\n");
        write_file(dir_b / "prop.obj",
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
            "vn 0 0 1\nf 1//1 2//1 3//1 4//1\n");

        AssetRegistry reg;

        // 1. Identical relative texture names from distinct base_dirs resolve to distinct assets
        auto tex_a = reg.load_texture("albedo.png", dir_a);
        auto tex_b = reg.load_texture("albedo.png", dir_b);
        STRATUM_EXPECT_TRUE(tex_a.has_value());
        STRATUM_EXPECT_TRUE(tex_b.has_value());
        STRATUM_EXPECT_NE(*tex_a, *tex_b);
        STRATUM_EXPECT_EQ(reg.texture_count(), 2u);

        const TextureData* data_a = reg.get_texture(*tex_a);
        const TextureData* data_b = reg.get_texture(*tex_b);
        STRATUM_EXPECT_TRUE(data_a != nullptr && data_b != nullptr);
        if (data_a && data_b) {
            STRATUM_EXPECT_EQ(data_a->rgba8[0], 250u);
            STRATUM_EXPECT_EQ(data_a->rgba8[2], 25u);
            STRATUM_EXPECT_EQ(data_b->rgba8[0], 20u);
            STRATUM_EXPECT_EQ(data_b->rgba8[2], 245u);
        }

        // Same check for PPM
        auto ppm_a = reg.load_texture("diffuse.ppm", dir_a);
        auto ppm_b = reg.load_texture("diffuse.ppm", dir_b);
        STRATUM_EXPECT_TRUE(ppm_a.has_value() && ppm_b.has_value());
        STRATUM_EXPECT_NE(*ppm_a, *ppm_b);
        STRATUM_EXPECT_EQ(reg.get_texture(*ppm_a)->rgba8[1], 230u);
        STRATUM_EXPECT_EQ(reg.get_texture(*ppm_b)->rgba8[0], 240u);

        // 2. Equivalent path spellings deduplicate cleanly to the same cached asset
        auto tex_a_dot = reg.load_texture("./albedo.png", dir_a);
        auto tex_a_parent = reg.load_texture("sub/../albedo.png", dir_a);
        auto tex_a_file = reg.load_texture("file://" + (dir_a / "albedo.png").string());
        auto tex_a_abs = reg.load_texture((dir_a / "albedo.png").string());
        STRATUM_EXPECT_TRUE(tex_a_dot.has_value() && *tex_a_dot == *tex_a);
        STRATUM_EXPECT_TRUE(tex_a_parent.has_value() && *tex_a_parent == *tex_a);
        STRATUM_EXPECT_TRUE(tex_a_file.has_value() && *tex_a_file == *tex_a);
        STRATUM_EXPECT_TRUE(tex_a_abs.has_value() && *tex_a_abs == *tex_a);
        STRATUM_EXPECT_EQ(reg.texture_count(), 4u);

        STRATUM_EXPECT_EQ(reg.find_texture_id("albedo.png", dir_a).value_or(0ULL), *tex_a);
        STRATUM_EXPECT_EQ(reg.find_texture_id("albedo.png", dir_b).value_or(0ULL), *tex_b);
        STRATUM_EXPECT_EQ(reg.find_texture_id("./albedo.png", dir_a).value_or(0ULL), *tex_a);

        // 3. Virtual tex:// URIs remain shared across base_dirs
        auto virt_a = reg.load_texture("tex://checker", dir_a);
        auto virt_b = reg.load_texture("tex://checker", dir_b);
        STRATUM_EXPECT_TRUE(virt_a.has_value() && virt_b.has_value() && *virt_a == *virt_b);
        STRATUM_EXPECT_EQ(reg.find_texture_id("tex://checker").value_or(0ULL), *virt_a);

        // 4. Unloading dir_a's texture removes only dir_a and reloads cleanly
        STRATUM_EXPECT_TRUE(reg.unload_texture(*tex_a));
        STRATUM_EXPECT_FALSE(reg.find_texture_id("albedo.png", dir_a).has_value());
        STRATUM_EXPECT_EQ(reg.find_texture_id("albedo.png", dir_b).value_or(0ULL), *tex_b);
        STRATUM_EXPECT_EQ(reg.get_texture(*tex_b)->rgba8[2], 245u);
        auto tex_a_reload = reg.load_texture("albedo.png", dir_a);
        STRATUM_EXPECT_TRUE(tex_a_reload.has_value() && *tex_a_reload == *tex_a);
        STRATUM_EXPECT_EQ(reg.get_texture(*tex_a_reload)->rgba8[0], 250u);

        // 5. Meshes with identical relative filenames across dir_a and dir_b stay distinct too
        auto mesh_a = reg.load_mesh("prop.obj", dir_a);
        auto mesh_b = reg.load_mesh("prop.obj", dir_b);
        STRATUM_EXPECT_TRUE(mesh_a.has_value() && mesh_b.has_value());
        STRATUM_EXPECT_NE(*mesh_a, *mesh_b);
        STRATUM_EXPECT_EQ(reg.get_mesh(*mesh_a)->vertices.size(), 3u);
        STRATUM_EXPECT_EQ(reg.get_mesh(*mesh_b)->vertices.size(), 4u);
        STRATUM_EXPECT_EQ(reg.load_mesh("./prop.obj", dir_a).value_or(0ULL), *mesh_a);
        STRATUM_EXPECT_EQ(reg.load_mesh("sub/../prop.obj", dir_a).value_or(0ULL), *mesh_a);
        STRATUM_EXPECT_EQ(reg.load_mesh("file://" + (dir_a / "prop.obj").string()).value_or(0ULL), *mesh_a);
        STRATUM_EXPECT_EQ(reg.find_id("prop.obj", dir_a).value_or(0ULL), *mesh_a);
        STRATUM_EXPECT_EQ(reg.find_id("prop.obj", dir_b).value_or(0ULL), *mesh_b);

        auto proc_a = reg.load_mesh("proc://cube", dir_a);
        auto proc_b = reg.load_mesh("proc://cube", dir_b);
        STRATUM_EXPECT_TRUE(proc_a.has_value() && proc_b.has_value() && *proc_a == *proc_b);

        // 6. Chained 0.3 + 0.4: two scenes in dir_a & dir_b referencing identical relative
        //    filenames ("prop.obj", "albedo.png") built with cmd_build -> delete sources ->
        //    loaded together into ONE fresh AssetRegistry stay completely distinct!
        auto make_scene_in = [](const fs::path& dir, const char* name) {
            auto doc_res = SceneBuilder(name)
                .camera("Cam", {0.0f, 2.0f, 6.0f}, {0.0f, 0.0f, 0.0f})
                .entity("Item")
                    .mesh("prop.obj")
                    .pbr({1.0f, 1.0f, 1.0f}, 0.5f, 0.0f)
                .build();
            STRATUM_EXPECT_TRUE(doc_res.has_value());
            doc_res->entities[0].material->albedo_tex = "albedo.png";
            const fs::path sp = dir / "scene.stscene";
            STRATUM_EXPECT_TRUE(save_stscene(sp, *doc_res).has_value());
            return sp;
        };

        const fs::path scene_a = make_scene_in(dir_a, "SceneA");
        const fs::path scene_b = make_scene_in(dir_b, "SceneB");
        const fs::path dist_a = tmp.path / "dist_a";
        const fs::path dist_b = tmp.path / "dist_b";
        STRATUM_EXPECT_TRUE(cmd_build(scene_a, dist_a).has_value());
        STRATUM_EXPECT_TRUE(cmd_build(scene_b, dist_b).has_value());

        std::error_code ec;
        fs::remove_all(dir_a, ec);
        fs::remove_all(dir_b, ec);

        auto built_a = load_stscene(dist_a / "main.stscene");
        auto built_b = load_stscene(dist_b / "main.stscene");
        STRATUM_EXPECT_TRUE(built_a.has_value() && built_b.has_value());

        stratum::ecs::World world_a, world_b;
        AssetRegistry shared_reg;
        auto emap_a = instantiate_scene(*built_a, world_a, shared_reg, dist_a);
        auto emap_b = instantiate_scene(*built_b, world_b, shared_reg, dist_b);
        STRATUM_EXPECT_TRUE(emap_a.has_value() && emap_b.has_value());

        const auto* ma = world_a.get<stratum::ecs::MaterialComponent>(emap_a->entities.at("Item"));
        const auto* mb = world_b.get<stratum::ecs::MaterialComponent>(emap_b->entities.at("Item"));
        const auto* mra = world_a.get<stratum::ecs::MeshRendererComponent>(emap_a->entities.at("Item"));
        const auto* mrb = world_b.get<stratum::ecs::MeshRendererComponent>(emap_b->entities.at("Item"));
        STRATUM_EXPECT_TRUE(ma && mb && mra && mrb);
        if (ma && mb && mra && mrb) {
            STRATUM_EXPECT_NE(ma->albedo_tex_id, mb->albedo_tex_id);
            STRATUM_EXPECT_EQ(shared_reg.get_texture(ma->albedo_tex_id)->rgba8[0], 250u);
            STRATUM_EXPECT_EQ(shared_reg.get_texture(mb->albedo_tex_id)->rgba8[2], 245u);
            STRATUM_EXPECT_NE(mra->mesh_asset_id, mrb->mesh_asset_id);
            STRATUM_EXPECT_EQ(shared_reg.get_mesh(mra->mesh_asset_id)->vertices.size(), 3u);
            STRATUM_EXPECT_EQ(shared_reg.get_mesh(mrb->mesh_asset_id)->vertices.size(), 4u);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Assets).current_bytes, 0u);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(asset_registry_srgb_and_linear_color_space_isolation) {
    using namespace stratum::assets;
    using namespace stratum::cli;
    using namespace stratum::scene;
    TempDirGuard tmp("asset_srgb_linear_05");

    auto make_solid_png = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a) -> std::vector<uint8_t> {
        auto crc32 = [](std::span<const uint8_t> data) -> uint32_t {
            uint32_t crc = 0xFFFFFFFFu;
            for (uint8_t byte : data) {
                crc ^= byte;
                for (int i = 0; i < 8; ++i) {
                    crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
                }
            }
            return ~crc;
        };
        auto adler32 = [](std::span<const uint8_t> data) -> uint32_t {
            uint32_t s1 = 1u, s2 = 0u;
            for (uint8_t byte : data) {
                s1 = (s1 + byte) % 65521u;
                s2 = (s2 + s1) % 65521u;
            }
            return (s2 << 16) | s1;
        };
        auto push_be32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
        };
        auto push_chunk = [&](std::vector<uint8_t>& out, const char tag[4], std::span<const uint8_t> payload) {
            push_be32(out, static_cast<uint32_t>(payload.size()));
            const size_t start = out.size();
            out.insert(out.end(), tag, tag + 4);
            out.insert(out.end(), payload.begin(), payload.end());
            push_be32(out, crc32(std::span<const uint8_t>(out.data() + start, 4 + payload.size())));
        };

        std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        std::vector<uint8_t> ihdr;
        push_be32(ihdr, 2u);
        push_be32(ihdr, 2u);
        ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
        push_chunk(png, "IHDR", ihdr);

        std::vector<uint8_t> raw;
        for (int y = 0; y < 2; ++y) {
            raw.push_back(0);
            for (int x = 0; x < 2; ++x) {
                raw.insert(raw.end(), {r, g, b, a});
            }
        }
        std::vector<uint8_t> zlib = {0x78, 0x01, 0x01};
        const uint16_t len = static_cast<uint16_t>(raw.size());
        const uint16_t nlen = static_cast<uint16_t>(~len);
        zlib.push_back(static_cast<uint8_t>(len & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
        zlib.insert(zlib.end(), raw.begin(), raw.end());
        push_be32(zlib, adler32(raw));
        push_chunk(png, "IDAT", zlib);
        push_chunk(png, "IEND", {});
        return png;
    };

    {
        const fs::path src_dir = tmp.path / "src";
        const fs::path dir_a = src_dir / "dir_a";
        const fs::path dir_b = src_dir / "dir_b";
        fs::create_directories(dir_a);
        fs::create_directories(dir_b);

        write_bytes(dir_a / "tex.png", make_solid_png(220, 130, 40, 255));
        write_bytes(dir_b / "tex.png", make_solid_png(128, 128, 255, 255));

        std::vector<uint8_t> tga(18u + 16u, 0u);
        tga[2] = 2; tga[12] = 2; tga[14] = 2; tga[16] = 32; tga[17] = 0x20;
        for (size_t i = 0; i < 4u; ++i) {
            tga[18 + i * 4 + 0] = 50;
            tga[18 + i * 4 + 1] = 100;
            tga[18 + i * 4 + 2] = 200;
            tga[18 + i * 4 + 3] = 255;
        }
        write_bytes(dir_a / "shared.tga", tga);

        const std::string ppm_hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> ppm(ppm_hdr.begin(), ppm_hdr.end());
        for (int i = 0; i < 4; ++i) {
            ppm.insert(ppm.end(), {90, 180, 60});
        }
        write_bytes(dir_a / "shared.ppm", ppm);

        TextureData st_src{};
        st_src.width = 2u;
        st_src.height = 2u;
        st_src.mip_levels = 2u;
        st_src.srgb = true;
        st_src.rgba8.assign(16u, 175u);
        STRATUM_EXPECT_TRUE(save_sttex(dir_a / "shared.sttex", st_src).has_value());

        AssetRegistry reg;

        // 1. PNG: sRGB then linear
        auto png_srgb = reg.load_texture("tex.png", dir_a, true);
        auto png_lin = reg.load_texture("tex.png", dir_a, false);
        STRATUM_EXPECT_TRUE(png_srgb.has_value() && png_lin.has_value());
        STRATUM_EXPECT_NE(*png_srgb, *png_lin);
        STRATUM_EXPECT_TRUE(reg.get_texture(*png_srgb)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(*png_lin)->srgb);
        STRATUM_EXPECT_EQ(reg.get_texture(*png_srgb)->rgba8[0], 220u);
        STRATUM_EXPECT_EQ(reg.get_texture(*png_lin)->rgba8[0], 220u);
        STRATUM_EXPECT_EQ(*reg.get_texture_uri(*png_srgb), *reg.get_texture_uri(*png_lin));
        STRATUM_EXPECT_EQ(reg.get_texture_uri(*png_srgb)->find('\0'), std::string::npos);

        // Repeat loads hit exact color-space entries
        STRATUM_EXPECT_EQ(reg.load_texture("./tex.png", dir_a, true).value_or(0ULL), *png_srgb);
        STRATUM_EXPECT_EQ(reg.load_texture("./tex.png", dir_a, false).value_or(0ULL), *png_lin);
        STRATUM_EXPECT_EQ(reg.find_texture_id("tex.png", dir_a, true).value_or(0ULL), *png_srgb);
        STRATUM_EXPECT_EQ(reg.find_texture_id("tex.png", dir_a, false).value_or(0ULL), *png_lin);
        STRATUM_EXPECT_EQ(reg.texture_count(), 2u);

        // 2. TGA: linear then sRGB (reverse order)
        auto tga_lin = reg.load_texture("shared.tga", dir_a, false);
        auto tga_srgb = reg.load_texture("shared.tga", dir_a, true);
        STRATUM_EXPECT_TRUE(tga_lin.has_value() && tga_srgb.has_value());
        STRATUM_EXPECT_NE(*tga_lin, *tga_srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(*tga_lin)->srgb);
        STRATUM_EXPECT_TRUE(reg.get_texture(*tga_srgb)->srgb);

        // 3. PPM & .sttex color-space override
        auto ppm_srgb = reg.load_texture("shared.ppm", dir_a, true);
        auto ppm_lin = reg.load_texture("shared.ppm", dir_a, false);
        STRATUM_EXPECT_TRUE(ppm_srgb.has_value() && ppm_lin.has_value());
        STRATUM_EXPECT_NE(*ppm_srgb, *ppm_lin);
        STRATUM_EXPECT_TRUE(reg.get_texture(*ppm_srgb)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(*ppm_lin)->srgb);

        auto st_srgb = reg.load_texture("shared.sttex", dir_a, true);
        auto st_lin = reg.load_texture("shared.sttex", dir_a, false);
        STRATUM_EXPECT_TRUE(st_srgb.has_value() && st_lin.has_value());
        STRATUM_EXPECT_NE(*st_srgb, *st_lin);
        STRATUM_EXPECT_TRUE(reg.get_texture(*st_srgb)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(*st_lin)->srgb);

        // 4. Procedural tex:// URIs honor requested sRGB vs linear
        auto white_srgb = reg.load_texture("tex://white", {}, true);
        auto white_lin = reg.load_texture("tex://white", {}, false);
        STRATUM_EXPECT_TRUE(white_srgb.has_value() && white_lin.has_value());
        STRATUM_EXPECT_NE(*white_srgb, *white_lin);
        STRATUM_EXPECT_TRUE(reg.get_texture(*white_srgb)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(*white_lin)->srgb);

        auto brick_lin = reg.load_texture("tex://brick_normal", {}, false);
        auto brick_srgb = reg.load_texture("tex://brick_normal", {}, true);
        STRATUM_EXPECT_TRUE(brick_lin.has_value() && brick_srgb.has_value());
        STRATUM_EXPECT_NE(*brick_lin, *brick_srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(*brick_lin)->srgb);
        STRATUM_EXPECT_TRUE(reg.get_texture(*brick_srgb)->srgb);

        // 5. Targeted unload_texture removes only the requested color-space interpretation
        STRATUM_EXPECT_TRUE(reg.unload_texture(*png_srgb));
        STRATUM_EXPECT_FALSE(reg.find_texture_id("tex.png", dir_a, true).has_value());
        STRATUM_EXPECT_EQ(reg.find_texture_id("tex.png", dir_a, false).value_or(0ULL), *png_lin);
        STRATUM_EXPECT_FALSE(reg.get_texture(*png_lin)->srgb);

        // In-memory register_texture supports sRGB and linear under the same URI
        TextureData mem_srgb{.width = 1u, .height = 1u, .mip_levels = 1u, .srgb = true, .rgba8 = {10, 20, 30, 255}};
        TextureData mem_lin{.width = 1u, .height = 1u, .mip_levels = 1u, .srgb = false, .rgba8 = {40, 50, 60, 255}};
        const uint64_t mem_id_srgb = reg.register_texture("mem://dual", mem_srgb);
        const uint64_t mem_id_lin = reg.register_texture("mem://dual", mem_lin);
        STRATUM_EXPECT_NE(mem_id_srgb, mem_id_lin);
        STRATUM_EXPECT_EQ(reg.find_texture_id("mem://dual", {}, true).value_or(0ULL), mem_id_srgb);
        STRATUM_EXPECT_EQ(reg.find_texture_id("mem://dual", {}, false).value_or(0ULL), mem_id_lin);
        STRATUM_EXPECT_EQ(reg.get_texture(mem_id_srgb)->rgba8[0], 10u);
        STRATUM_EXPECT_EQ(reg.get_texture(mem_id_lin)->rgba8[0], 40u);

        // 6. Chained 0.3 + 0.4 + 0.5: scene using dir_a/tex.png as BOTH albedo_tex (sRGB) and
        //    orm_tex (linear) plus dir_b/tex.png as normal_tex (linear) -> cmd_build -> delete
        //    source dirs -> fresh instantiate_scene yields 3 distinct texture IDs, flags & pixels!
        auto doc_res = SceneBuilder("Chain030405")
            .camera("Cam", {0.0f, 2.0f, 6.0f}, {0.0f, 0.0f, 0.0f})
            .entity("DualSpaceCrate")
                .mesh("proc://cube")
                .pbr({1.0f, 1.0f, 1.0f}, 0.5f, 0.1f)
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        doc_res->entities[0].material->albedo_tex = "dir_a/tex.png";
        doc_res->entities[0].material->orm_tex = "dir_a/tex.png";
        doc_res->entities[0].material->normal_tex = "dir_b/tex.png";

        const fs::path scene_path = src_dir / "dual.stscene";
        const fs::path dist_dir = tmp.path / "dist_030405";
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, *doc_res).has_value());

        // Direct instantiation before build
        {
            stratum::ecs::World w;
            AssetRegistry direct_reg;
            auto emap = instantiate_scene(*doc_res, w, direct_reg, src_dir);
            STRATUM_EXPECT_TRUE(emap.has_value());
            const auto* mc = w.get<stratum::ecs::MaterialComponent>(emap->entities.at("DualSpaceCrate"));
            STRATUM_EXPECT_TRUE(mc != nullptr);
            if (mc) {
                STRATUM_EXPECT_NE(mc->albedo_tex_id, mc->orm_tex_id);
                STRATUM_EXPECT_NE(mc->albedo_tex_id, mc->normal_tex_id);
                STRATUM_EXPECT_NE(mc->orm_tex_id, mc->normal_tex_id);
                STRATUM_EXPECT_EQ(direct_reg.texture_count(), 3u);
                STRATUM_EXPECT_TRUE(direct_reg.get_texture(mc->albedo_tex_id)->srgb);
                STRATUM_EXPECT_FALSE(direct_reg.get_texture(mc->orm_tex_id)->srgb);
                STRATUM_EXPECT_FALSE(direct_reg.get_texture(mc->normal_tex_id)->srgb);
                STRATUM_EXPECT_EQ(direct_reg.get_texture(mc->albedo_tex_id)->rgba8[0], 220u);
                STRATUM_EXPECT_EQ(direct_reg.get_texture(mc->orm_tex_id)->rgba8[0], 220u);
                STRATUM_EXPECT_EQ(direct_reg.get_texture(mc->normal_tex_id)->rgba8[2], 255u);
            }
        }

        // Build bundle, delete original source dirs, reload into fresh AssetRegistry
        STRATUM_EXPECT_TRUE(cmd_build(scene_path, dist_dir).has_value());
        std::error_code ec;
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));

        auto built_doc = load_stscene(dist_dir / "main.stscene");
        STRATUM_EXPECT_TRUE(built_doc.has_value());
        stratum::ecs::World built_w;
        AssetRegistry built_reg;
        auto built_emap = instantiate_scene(*built_doc, built_w, built_reg, dist_dir);
        STRATUM_EXPECT_TRUE(built_emap.has_value());
        const auto* bmc = built_w.get<stratum::ecs::MaterialComponent>(built_emap->entities.at("DualSpaceCrate"));
        STRATUM_EXPECT_TRUE(bmc != nullptr);
        if (bmc) {
            STRATUM_EXPECT_NE(bmc->albedo_tex_id, bmc->orm_tex_id);
            STRATUM_EXPECT_NE(bmc->albedo_tex_id, bmc->normal_tex_id);
            STRATUM_EXPECT_NE(bmc->orm_tex_id, bmc->normal_tex_id);
            STRATUM_EXPECT_EQ(built_reg.texture_count(), 3u);
            STRATUM_EXPECT_TRUE(built_reg.get_texture(bmc->albedo_tex_id)->srgb);
            STRATUM_EXPECT_FALSE(built_reg.get_texture(bmc->orm_tex_id)->srgb);
            STRATUM_EXPECT_FALSE(built_reg.get_texture(bmc->normal_tex_id)->srgb);
            STRATUM_EXPECT_EQ(built_reg.get_texture(bmc->albedo_tex_id)->rgba8[0], 220u);
            STRATUM_EXPECT_EQ(built_reg.get_texture(bmc->orm_tex_id)->rgba8[0], 220u);
            STRATUM_EXPECT_EQ(built_reg.get_texture(bmc->normal_tex_id)->rgba8[2], 255u);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Assets).current_bytes, 0u);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(instantiate_scene_atomic_rollback_on_failure) {
    using namespace stratum::assets;
    using namespace stratum::ecs;
    using namespace stratum::scene;
    TempDirGuard tmp("scene_atomic_inst_06");

    {
        // 1. Empty world + multi-entity scene failing on missing mesh on entity 2
        {
            auto doc_res = SceneBuilder("FailEmptyWorld")
                .camera("MainCam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.0f, 0.0f})
                .light("Sun", {-0.4f, -1.0f, -0.3f})
                .entity("GoodFirst")
                    .pos(1.0f, 2.0f, 3.0f)
                    .mesh("proc://cube")
                    .pbr({0.8f, 0.2f, 0.1f}, 0.4f, 0.1f)
                .entity("BadSecond")
                    .mesh("does_not_exist_mesh.obj")
                .build();
            STRATUM_EXPECT_TRUE(doc_res.has_value());
            doc_res->entities[0].material->albedo_tex = "tex://checker";

            World world;
            AssetRegistry registry;
            auto res = instantiate_scene(*doc_res, world, registry, tmp.path);
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_EQ(world.alive_count(), 0u);
            STRATUM_EXPECT_EQ(world.slot_capacity(), 0u);
            STRATUM_EXPECT_EQ(registry.mesh_count(), 0u);
            STRATUM_EXPECT_EQ(registry.texture_count(), 0u);
            STRATUM_EXPECT_EQ(registry.tracked_bytes(), 0u);
        }

        // 2. Empty world + validation failures (missing parent & cycle)
        {
            SceneDocument missing_parent{};
            missing_parent.name = "MissingParent";
            SceneEntity e1{};
            e1.name = "Orphan";
            e1.parent = "NonExistentParent";
            e1.mesh = "proc://cube";
            missing_parent.entities.push_back(e1);

            World world;
            AssetRegistry registry;
            auto res1 = instantiate_scene(missing_parent, world, registry, tmp.path);
            STRATUM_EXPECT_FALSE(res1.has_value());
            STRATUM_EXPECT_EQ(world.alive_count(), 0u);
            STRATUM_EXPECT_EQ(registry.mesh_count(), 0u);

            SceneDocument cycle{};
            cycle.name = "Cycle";
            SceneEntity a{}; a.name = "A"; a.parent = "B"; a.mesh = "proc://cube";
            SceneEntity b{}; b.name = "B"; b.parent = "A"; b.mesh = "proc://sphere";
            cycle.entities.push_back(a);
            cycle.entities.push_back(b);

            auto res2 = instantiate_scene(cycle, world, registry, tmp.path);
            STRATUM_EXPECT_FALSE(res2.has_value());
            STRATUM_EXPECT_EQ(world.alive_count(), 0u);
            STRATUM_EXPECT_EQ(registry.mesh_count(), 0u);
        }

        // 3. Pre-populated world + pre-cached assets + failure on later entity's missing texture
        {
            World world;
            AssetRegistry registry;

            auto pre_mesh = registry.load_mesh("proc://cube");
            auto pre_tex = registry.load_texture("tex://checker", {}, true);
            STRATUM_EXPECT_TRUE(pre_mesh.has_value() && pre_tex.has_value());

            const Entity anchor = world.create_entity();
            NameComponent anc{}; anc.set_name("ExistingAnchor");
            world.add_component(anchor, anc);
            world.add_component(anchor, TransformComponent{.position = {10.0f, 20.0f, 30.0f}});

            const Entity anchor_child = world.create_entity();
            NameComponent cnc{}; cnc.set_name("ExistingChild");
            world.add_component(anchor_child, cnc);
            world.add_component(anchor_child, TransformComponent{.position = {1.0f, 0.0f, 0.0f}});
            attach_child(world, anchor_child, anchor);
            propagate_transforms(world);

            const uint32_t alive_before = world.alive_count();
            const uint32_t slot_cap_before = world.slot_capacity();
            const size_t mesh_before = registry.mesh_count();
            const size_t tex_before = registry.texture_count();
            const uint64_t bytes_before = registry.tracked_bytes();
            STRATUM_EXPECT_EQ(alive_before, 2u);
            STRATUM_EXPECT_EQ(mesh_before, 1u);
            STRATUM_EXPECT_EQ(tex_before, 1u);

            auto doc_res = SceneBuilder("FailNonEmptyWorld")
                .camera("MainCam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.0f, 0.0f})
                .light("Sun", {-0.4f, -1.0f, -0.3f})
                .entity("NewParent")
                    .mesh("proc://torus")
                    .pbr({1.0f, 1.0f, 1.0f}, 0.5f, 0.1f)
                .entity("NewChild")
                    .parent("NewParent")
                    .mesh("proc://cylinder")
                    .pbr({0.5f, 0.6f, 0.7f}, 0.4f, 0.2f)
                .build();
            STRATUM_EXPECT_TRUE(doc_res.has_value());
            doc_res->entities[0].material->albedo_tex = "tex://white";
            doc_res->entities[0].material->orm_tex = "tex://checker"; // linear (new entry alongside pre-cached sRGB)
            doc_res->entities[1].material->normal_tex = "missing_normal_map.png";

            auto res = instantiate_scene(*doc_res, world, registry, tmp.path);
            STRATUM_EXPECT_FALSE(res.has_value());

            // Pre-existing world entities, handles, transforms, hierarchy & pre-cached assets untouched
            STRATUM_EXPECT_EQ(world.alive_count(), alive_before);
            STRATUM_EXPECT_EQ(world.slot_capacity(), slot_cap_before);
            STRATUM_EXPECT_TRUE(world.is_alive(anchor));
            STRATUM_EXPECT_TRUE(world.is_alive(anchor_child));
            STRATUM_EXPECT_EQ(world.get<HierarchyComponent>(anchor_child)->parent, anchor);
            STRATUM_EXPECT_NEAR(world.get<TransformComponent>(anchor)->position.x, 10.0f, 1e-5);
            STRATUM_EXPECT_EQ(registry.mesh_count(), mesh_before);
            STRATUM_EXPECT_EQ(registry.texture_count(), tex_before);
            STRATUM_EXPECT_EQ(registry.tracked_bytes(), bytes_before);
            STRATUM_EXPECT_TRUE(registry.get_mesh(*pre_mesh) != nullptr);
            STRATUM_EXPECT_TRUE(registry.get_texture(*pre_tex) != nullptr);
            STRATUM_EXPECT_TRUE(registry.get_texture(*pre_tex)->srgb);

            // Recovery: fix the missing texture -> instantiates cleanly alongside existing entities
            doc_res->entities[1].material->normal_tex = "tex://brick_normal";
            auto ok_res = instantiate_scene(*doc_res, world, registry, tmp.path);
            STRATUM_EXPECT_TRUE(ok_res.has_value());
            STRATUM_EXPECT_EQ(world.alive_count(), alive_before + 4u); // cam + sun + 2 entities
            STRATUM_EXPECT_TRUE(world.is_alive(anchor));
            STRATUM_EXPECT_TRUE(world.is_alive(anchor_child));
            STRATUM_EXPECT_TRUE(registry.get_mesh(*pre_mesh) != nullptr);
            STRATUM_EXPECT_TRUE(registry.get_texture(*pre_tex) != nullptr);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Assets).current_bytes, 0u);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(staged_scene_transactional_stage_rollback_and_reconcile) {
    using namespace stratum::assets;
    using namespace stratum::ecs;
    using namespace stratum::scene;
    TempDirGuard tmp("staged_scene_tx");

    auto make_ppm = [](uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) {
            out.push_back(r);
            out.push_back(g);
            out.push_back(b);
        }
        return out;
    };

    {
        fs::create_directories(tmp.path / "dir_a");
        fs::create_directories(tmp.path / "dir_b");
        write_bytes(tmp.path / "dir_a" / "tex.ppm", make_ppm(240, 60, 40));
        write_bytes(tmp.path / "dir_b" / "tex.ppm", make_ppm(40, 210, 90));
        write_file(tmp.path / "valid.stscript", "on_update { add_pos(0.0, 0.0, 0.0) }\n");
        write_file(tmp.path / "rig.gltf", "{\"asset\":{\"version\":\"2.0\"}}\n");

        AssetRegistry reg;
        World world;

        auto base_doc_res = SceneBuilder("TxBase")
            .camera("MainCam", {0.0f, 3.0f, 9.0f}, {0.0f, 0.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f})
            .entity("Parent")
                .pos(1.0f, 2.0f, 3.0f)
                .mesh("proc://cube")
                .pbr({1.0f, 1.0f, 1.0f}, 0.5f, 0.1f)
            .entity("Child")
                .parent("Parent")
                .pos(0.0f, 1.5f, 0.0f)
                .mesh("proc://sphere")
                .pbr({0.4f, 0.8f, 0.9f}, 0.3f, 0.2f)
            .build();
        STRATUM_EXPECT_TRUE(base_doc_res.has_value());
        SceneDocument active_doc = *base_doc_res;
        active_doc.entities[0].material->albedo_tex = "dir_a/tex.ppm";
        active_doc.entities[0].material->orm_tex = "dir_a/tex.ppm"; // sRGB + linear dual cache (0.5)
        active_doc.entities[0].script = SceneScript{.uri = "valid.stscript", .kind = "vm", .enabled = true};

        auto staged0 = StagedScene::stage_document(active_doc, reg, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged0.has_value());
        auto emap_res = staged0->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        EntityMap emap = std::move(*emap_res);

        const Entity parent_h = emap.entities.at("Parent");
        const Entity child_h = emap.entities.at("Child");
        const Entity cam_h = emap.cameras.at("MainCam");
        const size_t meshes_before = reg.mesh_count();
        const size_t tex_before = reg.texture_count();
        const uint64_t bytes_before = reg.tracked_bytes();
        STRATUM_EXPECT_EQ(tex_before, 2u); // dir_a/tex.ppm sRGB + linear

        // 1. Uncommitted StagedScene RAII rollback unloads ONLY newly staged assets
        {
            SceneDocument temp_doc = active_doc;
            SceneEntity extra{};
            extra.name = "TempTorus";
            extra.mesh = "proc://torus";
            SceneMaterial mat{};
            mat.albedo_tex = "dir_b/tex.ppm";
            extra.material = mat;
            temp_doc.entities.push_back(extra);

            auto temp_staged = StagedScene::stage_document(temp_doc, reg, tmp.path, true);
            STRATUM_EXPECT_TRUE(temp_staged.has_value());
            STRATUM_EXPECT_EQ(temp_staged->newly_loaded_meshes().size(), 1u);
            STRATUM_EXPECT_EQ(temp_staged->newly_loaded_textures().size(), 1u);
            STRATUM_EXPECT_EQ(reg.mesh_count(), meshes_before + 1u);
            STRATUM_EXPECT_EQ(reg.texture_count(), tex_before + 1u);
            // Destroy without committing -> RAII rolls back only TempTorus assets
        }
        STRATUM_EXPECT_EQ(reg.mesh_count(), meshes_before);
        STRATUM_EXPECT_EQ(reg.texture_count(), tex_before);
        STRATUM_EXPECT_EQ(reg.tracked_bytes(), bytes_before);

        // 2. External dependency verification rejects missing mesh/tex/skeleton/audio/script with 0 leaks
        auto expect_stage_fail = [&](auto mutate_fn) {
            SceneDocument bad = active_doc;
            SceneEntity newcomer{};
            newcomer.name = "NewTorus";
            newcomer.mesh = "proc://torus";
            SceneMaterial mat{};
            mat.albedo_tex = "dir_b/tex.ppm";
            newcomer.material = mat;
            bad.entities.push_back(newcomer);
            mutate_fn(bad);

            auto res = StagedScene::stage_document(bad, reg, tmp.path, true);
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_EQ(reg.mesh_count(), meshes_before);
            STRATUM_EXPECT_EQ(reg.texture_count(), tex_before);
            STRATUM_EXPECT_EQ(reg.tracked_bytes(), bytes_before);
        };
        expect_stage_fail([](SceneDocument& d) { d.entities.back().mesh = "missing.obj"; });
        expect_stage_fail([](SceneDocument& d) { d.entities.back().material->normal_tex = "missing_nrm.png"; });
        expect_stage_fail([](SceneDocument& d) { d.entities.back().skeleton = SceneSkeleton{.uri = "missing.gltf"}; });
        expect_stage_fail([](SceneDocument& d) { d.entities.back().audio = SceneAudio{.uri = "missing.wav"}; });
        expect_stage_fail([](SceneDocument& d) { d.entities.back().audio = SceneAudio{.uri = "audio://unknown_wave"}; });
        expect_stage_fail([](SceneDocument& d) { d.entities.back().script = SceneScript{.uri = "missing.stscript", .kind = "vm"}; });

        // 3. In-place reconciliation preserves surviving handles, camera, hierarchy, & updates bindings
        SceneDocument updated = active_doc;
        updated.entities[0].pos = {5.0f, 2.0f, -1.0f};
        updated.entities[0].material->normal_tex = "dir_b/tex.ppm";
        updated.entities[0].audio = SceneAudio{.uri = "audio://sine/440", .playing = true};
        updated.entities[1].pos = {0.0f, 3.0f, 0.0f};
        SceneEntity added{};
        added.name = "GrandChild";
        added.parent = "Child";
        added.pos = {0.0f, 1.0f, 0.0f};
        added.mesh = "proc://cylinder";
        updated.entities.push_back(added);

        auto staged_upd = StagedScene::stage_document(updated, reg, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged_upd.has_value());
        STRATUM_EXPECT_TRUE(staged_upd->commit_reconcile(active_doc, world, emap).has_value());

        STRATUM_EXPECT_EQ(emap.entities.at("Parent"), parent_h);
        STRATUM_EXPECT_EQ(emap.entities.at("Child"), child_h);
        STRATUM_EXPECT_EQ(emap.cameras.at("MainCam"), cam_h);
        STRATUM_EXPECT_TRUE(world.is_alive(parent_h) && world.is_alive(child_h) && world.is_alive(cam_h));
        STRATUM_EXPECT_TRUE(emap.entities.contains("GrandChild"));
        const Entity gc_h = emap.entities.at("GrandChild");
        STRATUM_EXPECT_EQ(world.get<HierarchyComponent>(child_h)->parent, parent_h);
        STRATUM_EXPECT_EQ(world.get<HierarchyComponent>(gc_h)->parent, child_h);
        // World Y = Parent(2.0) + Child(3.0) + GrandChild(1.0) = 6.0
        STRATUM_EXPECT_NEAR(world.get<TransformComponent>(gc_h)->world_matrix.cols[3].y, 6.0f, 1e-4f);
        STRATUM_EXPECT_EQ(emap.audio_bindings.size(), 1u);
        STRATUM_EXPECT_EQ(emap.script_bindings.size(), 1u);
        STRATUM_EXPECT_TRUE(world.has<AudioListenerComponent>(cam_h));
        // Distinct multi-dir normal_tex vs sRGB albedo_tex & linear orm_tex
        const auto* pmc = world.get<MaterialComponent>(parent_h);
        STRATUM_EXPECT_TRUE(pmc != nullptr);
        STRATUM_EXPECT_NE(pmc->albedo_tex_id, pmc->orm_tex_id);
        STRATUM_EXPECT_NE(pmc->orm_tex_id, pmc->normal_tex_id);
        STRATUM_EXPECT_TRUE(reg.get_texture(pmc->albedo_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(pmc->orm_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(pmc->normal_tex_id)->srgb);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_asset_uuid_stmeta_move_stability_and_dep_graph) {
    using namespace stratum::assets;
    using namespace stratum::ecs;
    using namespace stratum::scene;
    TempDirGuard tmp("rank3_uuid_deps");

    auto make_ppm = [](uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n4 4\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 16; ++i) {
            out.push_back(r);
            out.push_back(g);
            out.push_back(b);
        }
        return out;
    };

    {
        fs::create_directories(tmp.path / "assets" / "meshes");
        fs::create_directories(tmp.path / "assets" / "textures");
        fs::create_directories(tmp.path / "assets" / "rigs");
        fs::create_directories(tmp.path / "assets" / "scripts");

        // Simple OBJ triangle
        write_file(tmp.path / "assets" / "meshes" / "tri.obj",
                   "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\n");
        write_bytes(tmp.path / "assets" / "textures" / "albedo.ppm", make_ppm(210, 80, 50));
        write_bytes(tmp.path / "assets" / "rigs" / "rig.bin", std::vector<uint8_t>(64, 0xABu));
        write_file(tmp.path / "assets" / "rigs" / "hero.gltf",
                   R"({"asset":{"version":"2.0"},"buffers":[{"uri":"rig.bin","byteLength":64}],"skins":[{"joints":[0]}]})");
        write_file(tmp.path / "assets" / "scripts" / "ai.stscript",
                   "on_update { add_pos(0.0, 0.0, 0.0) }\n");
        write_file(tmp.path / "main.stscene", R"stscene(
scene "DepScene" {
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Hero" {
    mesh: "assets/meshes/tri.obj"
    material: { albedo: [1, 1, 1], albedo_tex: "assets/textures/albedo.ppm" }
    skeleton: { uri: "assets/rigs/hero.gltf", clip: 0 }
    script: { uri: "assets/scripts/ai.stscript", kind: "vm" }
  }
}
)stscene");

        AssetDatabase db;
        db.set_scene_dependency_extractor([](const fs::path& p) {
            return extract_scene_dependencies(p);
        });
        STRATUM_EXPECT_TRUE(db.scan(tmp.path, true).has_value());

        const AssetRecord* mesh_rec = db.find_by_path("assets/meshes/tri.obj");
        const AssetRecord* tex_rec = db.find_by_path("assets/textures/albedo.ppm");
        const AssetRecord* rig_rec = db.find_by_path("assets/rigs/hero.gltf");
        const AssetRecord* bin_rec = db.find_by_path("assets/rigs/rig.bin");
        const AssetRecord* scr_rec = db.find_by_path("assets/scripts/ai.stscript");
        const AssetRecord* scene_rec = db.find_by_path("main.stscene");
        STRATUM_EXPECT_TRUE(mesh_rec && tex_rec && rig_rec && bin_rec && scr_rec && scene_rec);
        STRATUM_EXPECT_EQ(rig_rec->type, AssetType::Skeleton);
        STRATUM_EXPECT_TRUE(fs::exists(meta_path_for(mesh_rec->abs_path)));

        const AssetUuid mesh_uuid = mesh_rec->uuid;
        const AssetUuid tex_uuid = tex_rec->uuid;
        const AssetUuid bin_uuid = bin_rec->uuid;
        const AssetUuid scene_uuid = scene_rec->uuid;

        // Verify transitive dependencies: main.stscene -> hero.gltf -> rig.bin
        const auto direct_deps = db.dependencies_of(scene_uuid, false);
        const auto trans_deps = db.dependencies_of(scene_uuid, true);
        STRATUM_EXPECT_EQ(direct_deps.size(), 4u); // mesh, tex, rig, script
        STRATUM_EXPECT_EQ(trans_deps.size(), 5u);  // + rig.bin!
        STRATUM_EXPECT_TRUE(std::find(trans_deps.begin(), trans_deps.end(), bin_uuid) != trans_deps.end());

        // Verify reverse transitive dependents: rig.bin -> hero.gltf -> main.stscene
        const auto bin_dependents = db.dependents_of(bin_uuid, true);
        STRATUM_EXPECT_EQ(bin_dependents.size(), 2u);
        STRATUM_EXPECT_TRUE(std::find(bin_dependents.begin(), bin_dependents.end(), scene_uuid) != bin_dependents.end());

        // 1. Move mesh via AssetDatabase::move_asset -> UUID stable & asset://<uuid> resolves
        STRATUM_EXPECT_TRUE(db.move_asset("assets/meshes/tri.obj", "assets/meshes/moved/hero_tri.obj").has_value());
        const AssetRecord* moved_mesh = db.find_by_uuid(mesh_uuid);
        STRATUM_EXPECT_TRUE(moved_mesh != nullptr);
        STRATUM_EXPECT_EQ(moved_mesh->rel_path, std::string("assets/meshes/moved/hero_tri.obj"));

        // 2. Rename texture raw on disk (without moving .stmeta!) -> orphan adoption preserves exact UUID!
        {
            std::error_code ec;
            fs::create_directories(tmp.path / "assets" / "textures" / "renamed", ec);
            fs::rename(tmp.path / "assets" / "textures" / "albedo.ppm",
                       tmp.path / "assets" / "textures" / "renamed" / "brick_albedo.ppm", ec);
            STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        }
        STRATUM_EXPECT_TRUE(db.scan(tmp.path, true).has_value());
        const AssetRecord* moved_tex = db.find_by_uuid(tex_uuid);
        STRATUM_EXPECT_TRUE(moved_tex != nullptr);
        STRATUM_EXPECT_EQ(moved_tex->rel_path, std::string("assets/textures/renamed/brick_albedo.ppm"));
        STRATUM_EXPECT_TRUE(fs::exists(meta_path_for(moved_tex->abs_path)));
        STRATUM_EXPECT_FALSE(fs::exists(tmp.path / "assets" / "textures" / "albedo.ppm.stmeta"));

        // 3. Load moved mesh & texture via stable `asset://<uuid>` URIs in AssetRegistry & StagedScene
        AssetRegistry reg;
        reg.set_asset_database(&db);
        auto mid = reg.load_mesh(mesh_uuid.to_uri());
        auto tid = reg.load_texture(tex_uuid.to_uri(), {}, true);
        STRATUM_EXPECT_TRUE(mid.has_value() && tid.has_value());
        STRATUM_EXPECT_TRUE(reg.get_mesh(*mid) != nullptr && reg.get_mesh(*mid)->vertices.size() == 3u);
        STRATUM_EXPECT_TRUE(reg.get_texture(*tid) != nullptr && reg.get_texture(*tid)->width == 4u);

        SceneDocument uuid_doc{};
        uuid_doc.name = "UuidScene";
        SceneEntity ent{};
        ent.name = "UuidActor";
        ent.mesh = mesh_uuid.to_uri();
        ent.material = SceneMaterial{};
        ent.material->albedo_tex = tex_uuid.to_uri();
        uuid_doc.entities.push_back(ent);
        World world;
        auto staged = StagedScene::stage_document(uuid_doc, reg, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        auto emap = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap.has_value());
        STRATUM_EXPECT_EQ(world.get<MeshRendererComponent>(emap->entities.at("UuidActor"))->mesh_asset_id, *mid);
        STRATUM_EXPECT_EQ(world.get<MaterialComponent>(emap->entities.at("UuidActor"))->albedo_tex_id, *tid);

        // 4. Reimport updates .stmeta settings_hash cleanly
        const uint64_t old_sh = moved_tex->meta.settings_hash;
        TextureImportSettings next_set = moved_tex->meta.texture;
        next_set.compression = TextureCompression::BC3;
        STRATUM_EXPECT_TRUE(db.reimport(tex_uuid, next_set).has_value());
        const AssetRecord* reimp_tex = db.find_by_uuid(tex_uuid);
        STRATUM_EXPECT_EQ(reimp_tex->meta.texture.compression, TextureCompression::BC3);
        STRATUM_EXPECT_NE(reimp_tex->meta.settings_hash, old_sh);

        auto reloaded_meta = load_asset_meta(reimp_tex->meta_path);
        STRATUM_EXPECT_TRUE(reloaded_meta.has_value());
        STRATUM_EXPECT_EQ(reloaded_meta->uuid, tex_uuid);
        STRATUM_EXPECT_EQ(reloaded_meta->texture.compression, TextureCompression::BC3);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_bc1_bc3_bc5_compression_sttex_v2_and_incremental_cook) {
    using namespace stratum::assets;
    TempDirGuard tmp("rank3_bc_cook");

    {
        // 1. Build 64x64 test texture with smooth RGB gradient + alpha ramp
        TextureData src{};
        src.width = 64;
        src.height = 64;
        src.mip_levels = compute_mip_levels(64, 64);
        src.srgb = true;
        src.rgba8.resize(64u * 64u * 4u);
        for (uint32_t y = 0; y < 64; ++y) {
            for (uint32_t x = 0; x < 64; ++x) {
                const size_t i = (static_cast<size_t>(y) * 64u + x) * 4u;
                src.rgba8[i + 0] = static_cast<uint8_t>((x * 255u) / 63u);
                src.rgba8[i + 1] = static_cast<uint8_t>((y * 255u) / 63u);
                src.rgba8[i + 2] = static_cast<uint8_t>(((x + y) * 127u) / 63u);
                src.rgba8[i + 3] = static_cast<uint8_t>(255u - (x * 200u) / 63u);
            }
        }

        // BC1 encode -> .sttex v2 roundtrip -> decode PSNR >= 35 dB
        {
            TextureImportSettings s{};
            s.srgb = true;
            s.generate_mipmaps = true;
            s.compression = TextureCompression::BC1;
            auto bc1 = compress_texture_mipchain(src, s);
            STRATUM_EXPECT_TRUE(bc1.has_value());
            STRATUM_EXPECT_EQ(bc1->format, TextureFormat::BC1);
            STRATUM_EXPECT_EQ(bc1->mip_levels, 7u);
            STRATUM_EXPECT_EQ(bc1->mips.size(), 7u);
            STRATUM_EXPECT_TRUE(bc1->rgba8.empty());

            const fs::path p = tmp.path / "grad_bc1.sttex";
            STRATUM_EXPECT_TRUE(save_sttex(p, *bc1).has_value());
            auto rt = load_sttex(p);
            STRATUM_EXPECT_TRUE(rt.has_value());
            STRATUM_EXPECT_EQ(rt->format, TextureFormat::BC1);
            STRATUM_EXPECT_EQ(rt->mip_levels, 7u);
            STRATUM_EXPECT_TRUE(rt->srgb);

            auto dec = decompress_texture_to_rgba8(*rt);
            STRATUM_EXPECT_TRUE(dec.has_value());
            const double psnr = compute_rgba8_psnr_db(src.rgba8, dec->rgba8, 3u);
            STRATUM_EXPECT_TRUE(psnr > 34.0);
        }

        // BC3 encode -> .sttex v2 roundtrip -> decode RGBA PSNR >= 35 dB
        {
            TextureImportSettings s{};
            s.srgb = true;
            s.generate_mipmaps = true;
            s.compression = TextureCompression::BC3;
            auto bc3 = compress_texture_mipchain(src, s);
            STRATUM_EXPECT_TRUE(bc3.has_value());
            STRATUM_EXPECT_EQ(bc3->format, TextureFormat::BC3);
            const fs::path p = tmp.path / "grad_bc3.sttex";
            STRATUM_EXPECT_TRUE(save_sttex(p, *bc3).has_value());
            auto rt = load_sttex(p);
            STRATUM_EXPECT_TRUE(rt.has_value());
            STRATUM_EXPECT_EQ(rt->format, TextureFormat::BC3);

            auto dec = decompress_texture_to_rgba8(*rt);
            STRATUM_EXPECT_TRUE(dec.has_value());
            const double psnr_rgba = compute_rgba8_psnr_db(src.rgba8, dec->rgba8, 4u);
            STRATUM_EXPECT_TRUE(psnr_rgba > 34.0);
        }

        // BC5 normal map encode -> .sttex v2 roundtrip -> reconstructed normal PSNR >= 35 dB & linear forced
        {
            auto norm_res = generate_procedural_texture("tex://brick_normal");
            STRATUM_EXPECT_TRUE(norm_res.has_value());
            TextureImportSettings s{};
            s.srgb = true; // BC5 must force linear (srgb=false)
            s.generate_mipmaps = true;
            s.is_normal_map = true;
            s.compression = TextureCompression::BC5;
            auto bc5 = compress_texture_mipchain(*norm_res, s);
            STRATUM_EXPECT_TRUE(bc5.has_value());
            STRATUM_EXPECT_EQ(bc5->format, TextureFormat::BC5);
            STRATUM_EXPECT_FALSE(bc5->srgb);

            const fs::path p = tmp.path / "brick_bc5.sttex";
            STRATUM_EXPECT_TRUE(save_sttex(p, *bc5).has_value());
            auto rt = load_sttex(p);
            STRATUM_EXPECT_TRUE(rt.has_value());
            STRATUM_EXPECT_EQ(rt->format, TextureFormat::BC5);
            STRATUM_EXPECT_FALSE(rt->srgb);

            auto dec_norm = decompress_texture_to_rgba8(*rt, true);
            STRATUM_EXPECT_TRUE(dec_norm.has_value());
            const double psnr_xy = compute_rgba8_psnr_db(norm_res->rgba8, dec_norm->rgba8, 2u);
            STRATUM_EXPECT_TRUE(psnr_xy > 35.0);
        }

        // Cooking a texture that is stored as it should be changes nothing: a second compression would only lose quality
        {
            TextureData rough = src; // noise, because every compression changes it visibly
            for (size_t i = 0; i < rough.rgba8.size(); ++i) {
                rough.rgba8[i] = static_cast<uint8_t>((i * 2654435761u) >> 21u);
            }
            for (const TextureCompression c : {TextureCompression::BC1, TextureCompression::BC3, TextureCompression::BC5}) {
                TextureImportSettings s{};
                s.srgb = true;
                s.compression = c;
                s.is_normal_map = c == TextureCompression::BC5;
                const auto once = compress_texture_mipchain(rough, s);
                STRATUM_EXPECT_TRUE(once.has_value());
                const auto twice = compress_texture_mipchain(*once, s);
                STRATUM_EXPECT_TRUE(twice.has_value());
                STRATUM_EXPECT_TRUE(twice->compressed_data == once->compressed_data);
                STRATUM_EXPECT_EQ(twice->mips.size(), 7u);
                STRATUM_EXPECT_EQ(twice->srgb, c != TextureCompression::BC5);

                // Settings that ask for something else still apply
                s.max_size = 32u;
                const auto smaller = compress_texture_mipchain(*once, s);
                STRATUM_EXPECT_TRUE(smaller.has_value());
                STRATUM_EXPECT_EQ(smaller->width, 32u);
                s.max_size = 0u;
                s.flip_y = true;
                const auto flipped = compress_texture_mipchain(*once, s);
                STRATUM_EXPECT_TRUE(flipped.has_value() && flipped->compressed_data != once->compressed_data);
                s.flip_y = false;
                s.generate_mipmaps = false;
                const auto single = compress_texture_mipchain(*once, s);
                STRATUM_EXPECT_TRUE(single.has_value());
                STRATUM_EXPECT_EQ(single->mips.size(), 1u);
                s.generate_mipmaps = true;
                s.compression = c == TextureCompression::BC1 ? TextureCompression::BC3 : TextureCompression::BC1;
                const auto other = compress_texture_mipchain(*once, s);
                STRATUM_EXPECT_TRUE(other.has_value());
                STRATUM_EXPECT_EQ(other->format, compression_to_texture_format(s.compression));
            }
        }

        // .sttex v1 backward compatibility
        {
            const fs::path v1_path = tmp.path / "legacy_v1.sttex";
            STRATUM_EXPECT_TRUE(save_sttex(v1_path, src).has_value());
            auto loaded_v1 = load_sttex(v1_path);
            STRATUM_EXPECT_TRUE(loaded_v1.has_value());
            STRATUM_EXPECT_EQ(loaded_v1->format, TextureFormat::RGBA8);
            STRATUM_EXPECT_EQ(loaded_v1->rgba8, src.rgba8);
        }

        // 2. Incremental AssetCooker with JobSystem: 1st cooks N, 2nd skips N, 1 reimport recooks ONLY 1
        const fs::path proj = tmp.path / "cook_proj";
        fs::create_directories(proj / "assets");
        write_file(proj / "assets" / "mesh_a.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        write_file(proj / "assets" / "mesh_b.obj", "v 0 0 0\nv 0 0 1\nv 0 1 0\nf 1 2 3\n");
        auto make_ppm_16 = [](uint8_t r, uint8_t g, uint8_t b) {
            const std::string h = "P6\n16 16\n255\n";
            std::vector<uint8_t> out(h.begin(), h.end());
            for (int i = 0; i < 256; ++i) { out.push_back(r); out.push_back(g); out.push_back(b); }
            return out;
        };
        write_bytes(proj / "assets" / "tex_a.ppm", make_ppm_16(200, 60, 40));
        write_bytes(proj / "assets" / "tex_b.ppm", make_ppm_16(40, 180, 90));
        write_file(proj / "main.stscene", R"stscene(
scene "CookScene" {
  camera "C" { pos: [0, 2, 6], look_at: [0, 0, 0] }
  entity "E1" { mesh: "assets/mesh_a.obj", material: { albedo: [1,1,1], albedo_tex: "assets/tex_a.ppm" } }
  entity "E2" { mesh: "assets/mesh_b.obj", material: { albedo: [1,1,1], albedo_tex: "assets/tex_b.ppm" } }
}
)stscene");

        AssetDatabase db;
        db.set_scene_dependency_extractor([](const fs::path& p) {
            return stratum::scene::extract_scene_dependencies(p);
        });
        STRATUM_EXPECT_TRUE(db.scan(proj, true).has_value());
        const AssetRecord* sc_rec = db.find_by_path("main.stscene");
        const AssetRecord* tex_a_rec = db.find_by_path("assets/tex_a.ppm");
        STRATUM_EXPECT_TRUE(sc_rec && tex_a_rec);

        stratum::core::JobSystem jobs;
        AssetCooker cooker;
        CookOptions copts{};
        copts.cache_dir = tmp.path / "cook_cache";
        copts.job_system = &jobs;

        // 1st cook: processes all 4 assets
        auto c1 = cooker.cook_scene(db, sc_rec->uuid, copts);
        STRATUM_EXPECT_TRUE(c1.has_value());
        STRATUM_EXPECT_EQ(c1->stats.total_assets, 4u);
        STRATUM_EXPECT_EQ(c1->stats.cooked_count, 4u);
        STRATUM_EXPECT_EQ(c1->stats.skipped_up_to_date, 0u);

        // 2nd cook unchanged: skips all 4 assets
        auto c2 = cooker.cook_scene(db, sc_rec->uuid, copts);
        STRATUM_EXPECT_TRUE(c2.has_value());
        STRATUM_EXPECT_EQ(c2->stats.total_assets, 4u);
        STRATUM_EXPECT_EQ(c2->stats.cooked_count, 0u);
        STRATUM_EXPECT_EQ(c2->stats.skipped_up_to_date, 4u);

        // Reimport 1 texture (.stmeta -> BC3) -> 3rd cook recooks ONLY that 1 asset!
        TextureImportSettings reimp_s = tex_a_rec->meta.texture;
        reimp_s.compression = TextureCompression::BC3;
        STRATUM_EXPECT_TRUE(db.reimport(tex_a_rec->uuid, reimp_s).has_value());

        auto c3 = cooker.cook_scene(db, sc_rec->uuid, copts);
        STRATUM_EXPECT_TRUE(c3.has_value());
        STRATUM_EXPECT_EQ(c3->stats.total_assets, 4u);
        STRATUM_EXPECT_EQ(c3->stats.cooked_count, 1u);
        STRATUM_EXPECT_EQ(c3->stats.skipped_up_to_date, 3u);

        const size_t idx_a = c3->by_uuid.at(tex_a_rec->uuid);
        STRATUM_EXPECT_EQ(c3->entries[idx_a].texture_format, TextureFormat::BC3);
        STRATUM_EXPECT_FALSE(c3->entries[idx_a].was_cached);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_async_job_system_loading_and_unused_eviction) {
    using namespace stratum::assets;
    TempDirGuard tmp("rank3_async_evict");

    {
        // Generate 16 distinct OBJ meshes and 16 distinct PPM textures (32 total assets)
        for (int i = 0; i < 16; ++i) {
            write_file(tmp.path / ("m_" + std::to_string(i) + ".obj"),
                       "v 0 0 0\nv " + std::to_string(1 + i) + " 0 0\nv 0 1 0\nf 1 2 3\n");
            const std::string h = "P6\n8 8\n255\n";
            std::vector<uint8_t> ppm(h.begin(), h.end());
            for (int p = 0; p < 64; ++p) {
                ppm.push_back(static_cast<uint8_t>(i * 15));
                ppm.push_back(static_cast<uint8_t>(255 - i * 15));
                ppm.push_back(120u);
            }
            write_bytes(tmp.path / ("t_" + std::to_string(i) + ".ppm"), ppm);
        }

        AssetDatabase db;
        STRATUM_EXPECT_TRUE(db.scan(tmp.path, true).has_value());

        stratum::core::JobSystem jobs;
        AssetRegistry reg;
        reg.set_asset_database(&db);

        std::vector<AsyncLoadHandle> handles;
        handles.reserve(34);
        for (int i = 0; i < 16; ++i) {
            handles.push_back(reg.load_mesh_async(jobs, "m_" + std::to_string(i) + ".obj", tmp.path));
            const AssetRecord* trec = db.find_by_path("t_" + std::to_string(i) + ".ppm");
            STRATUM_EXPECT_TRUE(trec != nullptr);
            handles.push_back(reg.load_texture_async(jobs, trec->uuid.to_uri(), tmp.path, true));
        }
        // Duplicate in-flight dedup request
        const AsyncLoadHandle dup_mesh = reg.load_mesh_async(jobs, "m_0.obj", tmp.path);
        STRATUM_EXPECT_TRUE(dup_mesh.is_valid());

        reg.wait_async_loads(jobs);
        STRATUM_EXPECT_EQ(reg.pending_async_count(), 0u);
        STRATUM_EXPECT_EQ(reg.mesh_count(), 16u);
        STRATUM_EXPECT_EQ(reg.texture_count(), 16u);
        STRATUM_EXPECT_TRUE(reg.tracked_bytes() > 0ULL);

        uint64_t keep_mesh_id = 0;
        uint64_t retain_tex_id = 0;
        for (const AsyncLoadHandle& h : handles) {
            STRATUM_EXPECT_EQ(reg.async_state(h), AsyncLoadState::Ready);
            auto r = reg.async_result(h);
            STRATUM_EXPECT_TRUE(r.has_value());
            if (!h.is_texture && keep_mesh_id == 0) keep_mesh_id = *r;
            if (h.is_texture && retain_tex_id == 0) retain_tex_id = *r;
        }
        STRATUM_EXPECT_EQ(reg.async_state(dup_mesh), AsyncLoadState::Ready);

        // Retain 1 texture via ref_count and keep 1 mesh via keep set -> evict the other 30
        reg.retain_texture(retain_tex_id);
        const EvictionReport ev1 = reg.evict_unused({keep_mesh_id}, {});
        STRATUM_EXPECT_EQ(ev1.evicted_meshes, 15u);
        STRATUM_EXPECT_EQ(ev1.evicted_textures, 15u);
        STRATUM_EXPECT_EQ(reg.mesh_count(), 1u);
        STRATUM_EXPECT_EQ(reg.texture_count(), 1u);

        // Release ref_count and evict remaining -> live asset bytes drop to exact 0
        reg.release_texture(retain_tex_id);
        const EvictionReport ev2 = reg.evict_unused({}, {});
        STRATUM_EXPECT_EQ(ev2.evicted_meshes, 1u);
        STRATUM_EXPECT_EQ(ev2.evicted_textures, 1u);
        STRATUM_EXPECT_EQ(reg.mesh_count(), 0u);
        STRATUM_EXPECT_EQ(reg.texture_count(), 0u);
        STRATUM_EXPECT_EQ(reg.tracked_bytes(), 0ULL);

        // Early clear() while async loads are dispatched must drain safely with 0 leaks
        for (int i = 0; i < 8; ++i) {
            (void)reg.load_mesh_async(jobs, "m_" + std::to_string(i) + ".obj", tmp.path);
            (void)reg.load_texture_async(jobs, "t_" + std::to_string(i) + ".ppm", tmp.path, true);
        }
        reg.clear();
        STRATUM_EXPECT_EQ(reg.tracked_bytes(), 0ULL);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(portable_init_and_build_deploy_bundle) {
    TempDirGuard tmp("rank13_deploy");

    // 1. Portable `stratum init`: uses core::os_executable_path() (zero /proc/self/exe) + MSVC CMake rules
    const fs::path proj_dir = tmp.path / "portable_proj";
    STRATUM_EXPECT_TRUE(stratum::cli::cmd_init(proj_dir, "PortableProj").has_value());
    const std::string main_src = read_file_str(proj_dir / "src" / "main.cpp");
    const std::string cmake_src = read_file_str(proj_dir / "CMakeLists.txt");
    STRATUM_EXPECT_TRUE(main_src.find("os_executable_path") != std::string::npos);
    STRATUM_EXPECT_TRUE(main_src.find("/proc/self/exe") == std::string::npos);
    STRATUM_EXPECT_TRUE(cmake_src.find("if(MSVC)") != std::string::npos);
    STRATUM_EXPECT_TRUE(cmake_src.find("/wd4324") != std::string::npos);
    STRATUM_EXPECT_TRUE(cmake_src.find("/Zc:__cplusplus") != std::string::npos);
    STRATUM_EXPECT_TRUE(cmake_src.find("NOMINMAX") != std::string::npos);
    STRATUM_EXPECT_TRUE(cmake_src.find("POST_BUILD") != std::string::npos);

    // 1b. Regression (#129.2): Case-insensitive cross-platform native script extension classification (.so/.dll/.dylib)
    {
        using stratum::assets::AssetType;
        STRATUM_EXPECT_EQ(stratum::assets::infer_asset_type_from_path("mod.so"), AssetType::Script);
        STRATUM_EXPECT_EQ(stratum::assets::infer_asset_type_from_path("mod.dll"), AssetType::Script);
        STRATUM_EXPECT_EQ(stratum::assets::infer_asset_type_from_path("MOD.DLL"), AssetType::Script);
        STRATUM_EXPECT_EQ(stratum::assets::infer_asset_type_from_path("libmod.dylib"), AssetType::Script);
        STRATUM_EXPECT_EQ(stratum::assets::infer_asset_type_from_path("libmod.DYLIB"), AssetType::Script);
        STRATUM_EXPECT_EQ(stratum::assets::infer_asset_type_from_path("logic.stscript"), AssetType::Script);
        STRATUM_EXPECT_TRUE(stratum::core::os_is_shared_library_extension(".DLL"));
        STRATUM_EXPECT_TRUE(stratum::core::os_is_shared_library_extension(".dylib"));
        STRATUM_EXPECT_FALSE(stratum::core::os_is_shared_library_extension(".stscript"));

        const fs::path scan_dir = tmp.path / "script_ext_scan";
        std::error_code ec;
        fs::create_directories(scan_dir, ec);
        write_file(scan_dir / "gameplay.dll", "fake_dll");
        write_file(scan_dir / "LOGIC.DLL", "fake_dll_upper");
        write_file(scan_dir / "plugin.dylib", "fake_dylib");
        stratum::assets::AssetDatabase scan_db;
        STRATUM_EXPECT_TRUE(scan_db.scan(scan_dir, false).has_value());
        const auto scripts = scan_db.list_all(AssetType::Script);
        STRATUM_EXPECT_EQ(scripts.size(), 3u);
    }

    // 2. `stratum build --deploy` (default target=auto emits both run.sh + run.bat + deployment metadata)
    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";
    const fs::path dist_auto = tmp.path / "dist_auto";
    {
        auto r = invoke_cli_captured({"stratum", "build", scene_path.string(),
                                      "--out", dist_auto.string(), "--deploy"});
        STRATUM_EXPECT_EQ(r.exit_code, 0);
        STRATUM_EXPECT_TRUE(fs::exists(dist_auto / "main.stscene"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_auto / "manifest.json"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_auto / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_auto / "run.bat"));

        const std::string sh_txt = read_file_str(dist_auto / "run.sh");
        const std::string bat_txt = read_file_str(dist_auto / "run.bat");
        STRATUM_EXPECT_TRUE(sh_txt.find("SCRIPT_DIR") != std::string::npos);
        STRATUM_EXPECT_TRUE(sh_txt.find("STRATUM_BIN") != std::string::npos);
        STRATUM_EXPECT_TRUE(bat_txt.find("%~dp0") != std::string::npos);
        STRATUM_EXPECT_TRUE(bat_txt.find("stratum.exe") != std::string::npos);
#ifndef _WIN32
        std::error_code ec;
        const fs::perms p = fs::status(dist_auto / "run.sh", ec).permissions();
        STRATUM_EXPECT_TRUE((p & fs::perms::owner_exec) != fs::perms::none);
#endif
        auto mf = stratum::scene::parse_json(read_file_str(dist_auto / "manifest.json"));
        STRATUM_EXPECT_TRUE(mf.has_value());
        if (mf) {
            const auto* dep = mf->find("deployment");
            STRATUM_EXPECT_TRUE(dep && dep->is_object());
            if (dep) {
                STRATUM_EXPECT_TRUE(dep->find("enabled") && dep->find("enabled")->bool_val);
                STRATUM_EXPECT_TRUE(dep->find("relocatable") && dep->find("relocatable")->bool_val);
                STRATUM_EXPECT_TRUE(dep->find("target") && dep->find("target")->string_val == "auto");
                STRATUM_EXPECT_TRUE(dep->find("launchers") && dep->find("launchers")->array_val.size() == 2u);
            }
        }
    }

    // 3. Target-filtered deployment bundles (--target linux, --target windows, and invalid target rejection)
    {
        const fs::path dist_linux = tmp.path / "dist_linux";
        auto rl = invoke_cli_captured({"stratum", "build", scene_path.string(),
                                       "--out", dist_linux.string(), "--target", "linux"});
        STRATUM_EXPECT_EQ(rl.exit_code, 0);
        STRATUM_EXPECT_TRUE(fs::exists(dist_linux / "run.sh"));
        STRATUM_EXPECT_FALSE(fs::exists(dist_linux / "run.bat"));

        const fs::path dist_win = tmp.path / "dist_win";
        auto rw = invoke_cli_captured({"stratum", "build", scene_path.string(),
                                       "--out", dist_win.string(), "--target", "windows"});
        STRATUM_EXPECT_EQ(rw.exit_code, 0);
        STRATUM_EXPECT_FALSE(fs::exists(dist_win / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_win / "run.bat"));

        const fs::path dist_bad = tmp.path / "dist_bad";
        auto rb = invoke_cli_captured({"stratum", "build", scene_path.string(),
                                       "--out", dist_bad.string(), "--target", "amiga"});
        STRATUM_EXPECT_NE(rb.exit_code, 0);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
