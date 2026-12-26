#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/test/test_harness.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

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
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        if (out_pipe[0] >= 0) {
            ::close(out_pipe[0]);
            ::close(out_pipe[1]);
        }
        if (err_pipe[0] >= 0) {
            ::close(err_pipe[0]);
            ::close(err_pipe[1]);
        }
        return res;
    }

    const int saved_out = ::dup(STDOUT_FILENO);
    const int saved_err = ::dup(STDERR_FILENO);
    if (saved_out < 0 || saved_err < 0) {
        if (saved_out >= 0) ::close(saved_out);
        if (saved_err >= 0) ::close(saved_err);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        return res;
    }

    ::dup2(out_pipe[1], STDOUT_FILENO);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    auto drain = [](int fd, std::string* dst) {
        char buf[1024];
        for (;;) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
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
    ::dup2(saved_out, STDOUT_FILENO);
    ::dup2(saved_err, STDERR_FILENO);
    ::close(saved_out);
    ::close(saved_err);

    out_reader.join();
    err_reader.join();
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);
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
    if (fs::exists(bin_dir / "StratumConfig.cmake") &&
        fs::exists(src_dir / "include/stratum/render/renderer.hpp") &&
        fs::exists(src_dir / "include/stratum/physics/physics_world.hpp") &&
        fs::exists(bin_dir / "src/render/libstratum_render.a") &&
        fs::exists(bin_dir / "src/physics/libstratum_physics.a")) {
        const fs::path game_build = proj_dir / "build";
        const std::string cfg_cmd =
            "cmake -S \"" + proj_dir.string() + "\" -B \"" + game_build.string() +
            "\" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"" +
            bin_dir.string() + "\" >/dev/null 2>&1";
        STRATUM_EXPECT_EQ(std::system(cfg_cmd.c_str()), 0);
        const std::string bld_cmd =
            "cmake --build \"" + game_build.string() + "\" >/dev/null 2>&1";
        STRATUM_EXPECT_EQ(std::system(bld_cmd.c_str()), 0);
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

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
