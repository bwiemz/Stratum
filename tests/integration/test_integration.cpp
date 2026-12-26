#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;

    explicit TempDir(std::string_view prefix) {
        static uint64_t seq = 0;
        const std::string name = std::string(prefix) + "_" +
                                 std::to_string(static_cast<long>(::getpid())) + "_" +
                                 std::to_string(++seq);
        path = fs::temp_directory_path() / name;
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

int run_process(const std::vector<std::string>& args,
                const fs::path& cwd = {},
                std::string* captured_stdout = nullptr) {
    if (args.empty()) {
        return -1;
    }

    int out_pipe[2]{-1, -1};
    if (captured_stdout != nullptr) {
        captured_stdout->clear();
        if (::pipe(out_pipe) != 0) {
            return -1;
        }
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        std::fprintf(stderr, "fork() failed: %s\n", std::strerror(errno));
        if (out_pipe[0] >= 0) {
            ::close(out_pipe[0]);
            ::close(out_pipe[1]);
        }
        return -1;
    }

    if (pid == 0) {
        if (captured_stdout != nullptr) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::close(out_pipe[1]);
        }
        if (!cwd.empty()) {
            std::error_code ec;
            fs::current_path(cwd, ec);
            if (ec) {
                std::fprintf(stderr, "chdir('%s') failed: %s\n",
                             cwd.c_str(), ec.message().c_str());
                ::_exit(127);
            }
        }

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const std::string& s : args) {
            argv.push_back(const_cast<char*>(s.c_str()));
        }
        argv.push_back(nullptr);

        ::execvp(argv[0], argv.data());
        std::fprintf(stderr, "execvp('%s') failed: %s\n",
                     argv[0], std::strerror(errno));
        ::_exit(127);
    }

    if (captured_stdout != nullptr) {
        ::close(out_pipe[1]);
        char buf[1024];
        for (;;) {
            const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
            if (n > 0) {
                captured_stdout->append(buf, static_cast<size_t>(n));
            } else if (n == 0 || errno != EINTR) {
                break;
            }
        }
        ::close(out_pipe[0]);
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) {
            continue;
        }
        return -1;
    }

    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return -1;
}

void write_file_text(const fs::path& p, std::string_view text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string base64_encode_bytes(const std::vector<uint8_t>& data) {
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

std::string build_minimal_rigged_gltf_json() {
    std::vector<uint8_t> bin;
    auto append = [&](const void* p, size_t sz) -> size_t {
        const size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(p);
        bin.insert(bin.end(), b, b + sz);
        return off;
    };

    const float pos[9] = {-0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.5f, 0.0f};
    const float norm[9] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    const uint8_t joints[12] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0};
    const float weights[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    const uint16_t idx[3] = {0, 1, 2};
    const float ibms[32] = {
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1
    };
    const float times[2] = {0.0f, 1.0f};
    const float rots[8] = {0, 0, 0, 1, 0, 0, 0.70710678f, 0.70710678f};

    const size_t op = append(pos, sizeof(pos));
    const size_t on = append(norm, sizeof(norm));
    const size_t oj = append(joints, sizeof(joints));
    const size_t ow = append(weights, sizeof(weights));
    const size_t oi = append(idx, sizeof(idx));
    while (bin.size() % 4 != 0) bin.push_back(0);
    const size_t oibm = append(ibms, sizeof(ibms));
    const size_t ot = append(times, sizeof(times));
    const size_t orot = append(rots, sizeof(rots));

    const std::string uri = "data:application/octet-stream;base64," + base64_encode_bytes(bin);
    return std::string(R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": ")") + uri + R"(", "byteLength": )" + std::to_string(bin.size()) + R"( }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": )" + std::to_string(op) + R"(, "byteLength": 36 },
    { "buffer": 0, "byteOffset": )" + std::to_string(on) + R"(, "byteLength": 36 },
    { "buffer": 0, "byteOffset": )" + std::to_string(oj) + R"(, "byteLength": 12 },
    { "buffer": 0, "byteOffset": )" + std::to_string(ow) + R"(, "byteLength": 48 },
    { "buffer": 0, "byteOffset": )" + std::to_string(oi) + R"(, "byteLength": 6 },
    { "buffer": 0, "byteOffset": )" + std::to_string(oibm) + R"(, "byteLength": 128 },
    { "buffer": 0, "byteOffset": )" + std::to_string(ot) + R"(, "byteLength": 8 },
    { "buffer": 0, "byteOffset": )" + std::to_string(orot) + R"(, "byteLength": 32 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR" },
    { "bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4" },
    { "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC4" }
  ],
  "nodes": [
    { "name": "Root", "children": [1] },
    { "name": "Top", "translation": [0.0, 1.0, 0.0] },
    { "name": "Mesh", "mesh": 0, "skin": 0 }
  ],
  "skins": [{ "inverseBindMatrices": 5, "joints": [0, 1] }],
  "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3 }, "indices": 4 }] }],
  "animations": [{
    "name": "Wave",
    "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }],
    "samplers": [{ "input": 6, "interpolation": "LINEAR", "output": 7 }]
  }]
})";
}

std::string read_file_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void expect_valid_nonuniform_ppm(const fs::path& ppm_path, uint32_t expected_w, uint32_t expected_h) {
    STRATUM_EXPECT_TRUE(fs::exists(ppm_path));
    std::ifstream ifs(ppm_path, std::ios::binary);
    STRATUM_EXPECT_TRUE(ifs.is_open());
    if (!ifs.is_open()) {
        return;
    }

    std::string magic;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t maxval = 0;
    ifs >> magic >> width >> height >> maxval;
    char ws = 0;
    ifs.get(ws);

    STRATUM_EXPECT_EQ(magic, std::string("P6"));
    STRATUM_EXPECT_EQ(width, expected_w);
    STRATUM_EXPECT_EQ(height, expected_h);
    STRATUM_EXPECT_EQ(maxval, 255u);

    const size_t expected_bytes = static_cast<size_t>(width) * height * 3u;
    std::vector<uint8_t> pixels(expected_bytes);
    ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    STRATUM_EXPECT_EQ(static_cast<size_t>(ifs.gcount()), expected_bytes);

    std::unordered_set<uint32_t> unique_colors;
    for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
        const uint32_t rgb = (static_cast<uint32_t>(pixels[i]) << 16) |
                             (static_cast<uint32_t>(pixels[i + 1]) << 8) |
                             static_cast<uint32_t>(pixels[i + 2]);
        unique_colors.insert(rgb);
        if (unique_colors.size() > 64) {
            break;
        }
    }
    STRATUM_EXPECT_TRUE(unique_colors.size() > 32);
}

} // namespace

STRATUM_TEST(orbital_foundry_headless_renders_valid_ppm) {
    TempDir tmp("stratum_integ_foundry");
    const fs::path ppm_path = tmp.path / "orbital_foundry.ppm";

    const int rc = run_process({
        STRATUM_ORBITAL_FOUNDRY_BIN,
        "--headless",
        "--frames", "120",
        "--dump-ppm", ppm_path.string()
    });
    STRATUM_EXPECT_EQ(rc, 0);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);
}

STRATUM_TEST(stratum_run_foundry_scene_renders_valid_ppm) {
    TempDir tmp("stratum_integ_run");
    const fs::path scene_path = fs::path(STRATUM_SOURCE_DIR) / "samples/orbital_foundry/scenes/foundry.stscene";
    const fs::path ppm_path = tmp.path / "run_foundry.ppm";

    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    const int rc = run_process({
        STRATUM_CLI_BIN,
        "run",
        scene_path.string(),
        "--headless",
        "--frames", "20",
        "--dump-ppm", ppm_path.string()
    });
    STRATUM_EXPECT_EQ(rc, 0);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);
}

STRATUM_TEST(stratum_cli_init_author_build_and_run_judge_demo) {
    TempDir tmp("stratum_integ_judgedemo");
    const fs::path proj_dir = tmp.path / "JudgeDemo";
    const fs::path proj_build = tmp.path / "JudgeDemo_build";
    const fs::path scene_path = proj_dir / "scenes/main.stscene";
    const fs::path dist_dir = proj_dir / "dist";
    const fs::path ppm_path = tmp.path / "judge_demo.ppm";

    // 1. stratum init
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "init", proj_dir.string(), "--name", "JudgeDemo"
    }), 0);
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    STRATUM_EXPECT_TRUE(fs::exists(proj_dir / "CMakeLists.txt"));
    STRATUM_EXPECT_TRUE(fs::exists(proj_dir / "src/main.cpp"));

    // 2. stratum add
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "add", scene_path.string(),
        "--name", "JudgeSphere",
        "--pos", "1.5,3.0,0",
        "--mesh", "proc://sphere",
        "--albedo", "0.2,0.9,0.4",
        "--metallic", "0.3",
        "--roughness", "0.25",
        "--body", "dynamic",
        "--shape", "sphere",
        "--mass", "1.2"
    }), 0);

    // 3. stratum set
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "set", scene_path.string(),
        "JudgeSphere", "pos", "1.5,4.0,0"
    }), 0);

    // 4. stratum validate
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "validate", scene_path.string()
    }), 0);

    // 5. stratum build
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", scene_path.string(), "--out", dist_dir.string()
    }), 0);
    STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "main.stscene"));
    STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "manifest.json"));
    auto manifest_res = stratum::scene::parse_json(read_file_text(dist_dir / "manifest.json"));
    STRATUM_EXPECT_TRUE(manifest_res.has_value());

    // 6. cmake configure & build scaffolded project against StratumConfig.cmake
    STRATUM_EXPECT_EQ(run_process({
        "cmake",
        "-S", proj_dir.string(),
        "-B", proj_build.string(),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        std::string("-DCMAKE_PREFIX_PATH=") + STRATUM_BINARY_DIR
    }), 0);

    STRATUM_EXPECT_EQ(run_process({
        "cmake",
        "--build", proj_build.string(),
        "-j"
    }), 0);

    const fs::path demo_exe = proj_build / "JudgeDemo";
    STRATUM_EXPECT_TRUE(fs::exists(demo_exe));

    // 7. Execute compiled JudgeDemo headless from proj_dir and verify rendered PPM
    STRATUM_EXPECT_EQ(run_process({
        demo_exe.string(),
        "--headless",
        "--frames", "15",
        "--dump-ppm", ppm_path.string()
    }, proj_dir), 0);

    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);

    // 8. Verify CWD-independence (resolve_scene_path) & apply_impulse template
    const std::string main_cpp_txt = read_file_text(proj_dir / "src/main.cpp");
    STRATUM_EXPECT_TRUE(main_cpp_txt.find("resolve_scene_path") != std::string::npos);
    STRATUM_EXPECT_TRUE(main_cpp_txt.find("apply_impulse") != std::string::npos);

    const fs::path unrelated_cwd = tmp.path / "unrelated_cwd";
    fs::create_directories(unrelated_cwd);
    const fs::path ppm_unrelated = tmp.path / "judge_demo_unrelated.ppm";
    STRATUM_EXPECT_EQ(run_process({
        demo_exe.string(),
        "--headless",
        "--frames", "15",
        "--dump-ppm", ppm_unrelated.string()
    }, unrelated_cwd), 0);

    expect_valid_nonuniform_ppm(ppm_unrelated, 1280, 720);
}

STRATUM_TEST(stratum_bench_empty_scene_json_clean_teardown) {
    TempDir tmp("stratum_integ_bench");
    const fs::path json_path = tmp.path / "bench_empty.json";

    const int rc = run_process({
        STRATUM_CLI_BIN,
        "bench",
        "--scene", "empty",
        "--frames", "20",
        "--warmup", "5",
        "--json", json_path.string()
    });
    STRATUM_EXPECT_EQ(rc, 0);
    STRATUM_EXPECT_TRUE(fs::exists(json_path));

    const std::string raw_json = read_file_text(json_path);
    STRATUM_EXPECT_TRUE(raw_json.find("\"all_teardowns_clean\": true") != std::string::npos);

    auto parsed = stratum::scene::parse_json(raw_json);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed) {
        const auto* clean = parsed->find("all_teardowns_clean");
        STRATUM_EXPECT_TRUE(clean && clean->is_bool() && clean->bool_val);
        const auto* scenes = parsed->find("scenes");
        STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
        if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
            const auto* measured = scenes->array_val[0].find("measured_frames");
            STRATUM_EXPECT_TRUE(measured && measured->is_number() && measured->number_val == 20.0);
        }
    }
}

STRATUM_TEST(phase2_stscene_dsl_json_validation_and_bindings) {
    using namespace stratum::scene;
    {
        const char* src = R"stscene(
        scene "Phase2SchemaTest" {
          settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
          camera "MainCamera" { pos: [0, 4, 10], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 300 }
          light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
          entity "Hero" {
            pos: [0, 1, 0], rot: [0, 0, 0], scale: [1, 1, 1]
            mesh: "proc://cube"
            material: {
              albedo: [0.9, 0.85, 0.8], roughness: 0.35, metallic: 0.2, emissive: 0.5
              albedo_tex: "tex://checker", normal_tex: "tex://brick_normal",
              orm_tex: "tex://grid_orm", emissive_tex: "tex://white"
            }
            skeleton: { uri: "rig.gltf", clip: 0, speed: 1.25, playing: true, looping: true }
            audio: { uri: "audio://sine/440", volume: 0.6, pitch: 1.0, min_distance: 1.0, max_distance: 40.0, spatial: true, playing: true }
            script: { uri: "hero.stscript", kind: "vm", enabled: true }
            network: { net_id: 42, owner_client_id: 1, interest_radius: 75.0, authority: 1, replicated: true }
          }
        }
        )stscene";

        auto parsed = parse_stscene(src);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        STRATUM_EXPECT_TRUE(validate_scene(*parsed).has_value());

        // DSL roundtrip
        const std::string formatted = format_stscene(*parsed);
        auto reparsed = parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(reparsed.has_value());
        STRATUM_EXPECT_TRUE(*reparsed == *parsed);

        // JSON lossless roundtrip
        const JsonValue j = scene_to_json(*parsed);
        auto from_j = scene_from_json(j);
        STRATUM_EXPECT_TRUE(from_j.has_value());
        STRATUM_EXPECT_TRUE(*from_j == *parsed);

        // Validation catches invalid Phase 2 URIs/bounds
        {
            SceneDocument bad_tex = *parsed;
            bad_tex.entities[0].material->albedo_tex = "http://invalid.example/tex.png";
            STRATUM_EXPECT_FALSE(validate_scene(bad_tex).has_value());

            SceneDocument bad_skel = *parsed;
            bad_skel.entities[0].skeleton->uri = "";
            STRATUM_EXPECT_FALSE(validate_scene(bad_skel).has_value());

            SceneDocument bad_audio = *parsed;
            bad_audio.entities[0].audio->min_distance = 50.0f;
            bad_audio.entities[0].audio->max_distance = 10.0f;
            STRATUM_EXPECT_FALSE(validate_scene(bad_audio).has_value());

            SceneDocument bad_net = *parsed;
            bad_net.entities[0].network->interest_radius = -5.0f;
            STRATUM_EXPECT_FALSE(validate_scene(bad_net).has_value());
        }

        // instantiate_scene populates SceneResourceBinding vectors & loads textures
        stratum::ecs::World world;
        stratum::assets::AssetRegistry assets;
        auto emap = instantiate_scene(*parsed, world, assets);
        STRATUM_EXPECT_TRUE(emap.has_value());
        STRATUM_EXPECT_EQ(emap->skeleton_bindings.size(), 1u);
        STRATUM_EXPECT_EQ(emap->audio_bindings.size(), 1u);
        STRATUM_EXPECT_EQ(emap->script_bindings.size(), 1u);
        STRATUM_EXPECT_EQ(emap->skeleton_bindings[0].uri, std::string("rig.gltf"));
        STRATUM_EXPECT_EQ(emap->audio_bindings[0].uri, std::string("audio://sine/440"));
        STRATUM_EXPECT_EQ(emap->script_bindings[0].uri, std::string("hero.stscript"));
        STRATUM_EXPECT_TRUE(assets.texture_count() >= 4u);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(stratum_editor_headless_cli_renders_valid_ppm) {
    TempDir tmp("stratum_integ_editor");
    const fs::path scene_path = fs::path(STRATUM_SOURCE_DIR) / "samples/orbital_foundry/scenes/foundry.stscene";
    const fs::path ppm_path = tmp.path / "editor_headless.ppm";

    std::string stdout_str;
    const int rc = run_process({
        STRATUM_CLI_BIN,
        "editor",
        scene_path.string(),
        "--headless",
        "--frames", "10",
        "--dump-ppm", ppm_path.string()
    }, {}, &stdout_str);

    STRATUM_EXPECT_EQ(rc, 0);
    STRATUM_EXPECT_TRUE(stdout_str.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);
}

STRATUM_TEST(stratum_run_phase2_nextgen_scene_all_subsystems) {
    TempDir tmp("stratum_integ_phase2_run");
    const fs::path rig_path = tmp.path / "rig.gltf";
    const fs::path script_path = tmp.path / "mover.stscript";
    const fs::path scene_path = tmp.path / "phase2.stscene";
    const fs::path ppm_path = tmp.path / "phase2_run.ppm";

    write_file_text(rig_path, build_minimal_rigged_gltf_json());
    write_file_text(script_path, "on_update { add_pos(1.0 * dt, 0.0, 0.0) }\n");
    write_file_text(scene_path, R"stscene(
scene "Phase2RunTest" {
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCamera" { pos: [0, 3, 8], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Ground" {
    pos: [0, 0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.4, 0.45, 0.5], roughness: 0.3, metallic: 0.1, albedo_tex: "tex://checker", normal_tex: "tex://brick_normal", orm_tex: "tex://grid_orm" }
  }
  entity "SkinnedHero" {
    pos: [0, 0.2, 0], scale: [1.5, 1.5, 1.5]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.3, 0.2], roughness: 0.35, metallic: 0.2, albedo_tex: "tex://checker" }
    skeleton: { uri: "rig.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
    audio: { uri: "audio://sine/440", volume: 0.5, min_distance: 1.0, max_distance: 40.0, spatial: true, looping: true, playing: true }
    script: { uri: "mover.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    std::string stdout_str;
    const int rc = run_process({
        STRATUM_CLI_BIN,
        "run",
        scene_path.string(),
        "--headless",
        "--nextgen",
        "--frames", "5",
        "--dump-ppm", ppm_path.string()
    }, {}, &stdout_str);

    STRATUM_EXPECT_EQ(rc, 0);
    STRATUM_EXPECT_TRUE(stdout_str.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);
}

STRATUM_TEST(orbital_foundry_nextgen_headless_renders_valid_ppm) {
    TempDir tmp("stratum_integ_foundry_ng");
    const fs::path ppm_path = tmp.path / "orbital_foundry_nextgen.ppm";

    const int rc = run_process({
        STRATUM_ORBITAL_FOUNDRY_BIN,
        "--headless",
        "--nextgen",
        "--frames", "15",
        "--dump-ppm", ppm_path.string()
    });
    STRATUM_EXPECT_EQ(rc, 0);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);
}

STRATUM_TEST(stratum_bench_nextgen_meets_targets_and_clean_teardown) {
    TempDir tmp("stratum_integ_bench_ng");
    const fs::path json_path = tmp.path / "bench_nextgen.json";

    const int rc = run_process({
        STRATUM_BENCH_BIN,
        "--scene", "nextgen",
        "--frames", "20",
        "--warmup", "5",
        "--json", json_path.string()
    });
    STRATUM_EXPECT_EQ(rc, 0);
    STRATUM_EXPECT_TRUE(fs::exists(json_path));

    const std::string raw_json = read_file_text(json_path);
    auto parsed = stratum::scene::parse_json(raw_json);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed) {
        const auto* clean = parsed->find("all_teardowns_clean");
        STRATUM_EXPECT_TRUE(clean && clean->is_bool() && clean->bool_val);
        const auto* met = parsed->find("all_targets_met");
        STRATUM_EXPECT_TRUE(met && met->is_bool() && met->bool_val);
        const auto* scenes = parsed->find("scenes");
        STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
        if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
            const auto* measured = scenes->array_val[0].find("measured_frames");
            STRATUM_EXPECT_TRUE(measured && measured->is_number() && measured->number_val == 20.0);
        }
    }
}

STRATUM_TEST(regression_disabled_script_and_mesh_plus_skeleton_entity) {
    TempDir tmp("stratum_integ_reg_script");
    const fs::path rig_path = tmp.path / "rig.gltf";
    const fs::path script_path = tmp.path / "yeet.stscript";
    const fs::path scene_path = tmp.path / "disabled_script.stscene";
    const fs::path ppm_path = tmp.path / "disabled_script.ppm";

    write_file_text(rig_path, build_minimal_rigged_gltf_json());
    // If enabled: false were ignored, this script would teleport DisabledRedBox to y=999 (offscreen)
    write_file_text(script_path, "on_update { set_pos(0.0, 999.0, 0.0) }\n");
    write_file_text(scene_path, R"stscene(
scene "DisabledScriptAndMeshPlusSkeleton" {
  settings { gravity: [0, 0, 0], ambient: [0.15, 0.15, 0.18] }
  camera "MainCamera" { pos: [0, 1.5, 6], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 200 }
  light "Sun" { type: directional, dir: [-0.3, -1.0, -0.4], color: [1.0, 0.98, 0.95], intensity: 3.5 }
  entity "Ground" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.2, metallic: 0.2 }
  }
  entity "DisabledRedBox" {
    pos: [-1.2, 1.0, 1.5], scale: [1.6, 1.6, 1.6]
    mesh: "proc://sphere"
    material: { albedo: [1.0, 0.05, 0.05], roughness: 0.4, metallic: 0.0 }
    script: { uri: "yeet.stscript", kind: "vm", enabled: false }
  }
  entity "MeshPlusSkeleton" {
    pos: [1.2, 0.3, 1.0], scale: [1.2, 1.2, 1.2]
    mesh: "proc://cube"
    material: { albedo: [0.1, 0.9, 0.25], roughness: 0.4, metallic: 0.1 }
    skeleton: { uri: "rig.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
  }
}
)stscene");

    std::string stdout_str;
    const int rc = run_process({
        STRATUM_CLI_BIN,
        "run",
        scene_path.string(),
        "--headless",
        "--frames", "5",
        "--dump-ppm", ppm_path.string()
    }, {}, &stdout_str);

    STRATUM_EXPECT_EQ(rc, 0);
    STRATUM_EXPECT_TRUE(stdout_str.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);

    // Verify DisabledRedBox remained onscreen (red pixels present) and MeshPlusSkeleton rendered (green pixels present)
    std::ifstream ifs(ppm_path, std::ios::binary);
    STRATUM_EXPECT_TRUE(ifs.is_open());
    std::string magic;
    uint32_t pw = 0, ph = 0, pmax = 0;
    ifs >> magic >> pw >> ph >> pmax;
    char ws = 0;
    ifs.get(ws);
    std::vector<uint8_t> pixels(static_cast<size_t>(pw) * ph * 3u);
    ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    bool saw_red = false;
    bool saw_green = false;
    for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
        const uint8_t r = pixels[i];
        const uint8_t g = pixels[i + 1];
        const uint8_t b = pixels[i + 2];
        if (r > g + 50 && r > b + 50) saw_red = true;
        if (g > r + 40 && g > b + 40) saw_green = true;
    }
    STRATUM_EXPECT_TRUE(saw_red);
    STRATUM_EXPECT_TRUE(saw_green);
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
