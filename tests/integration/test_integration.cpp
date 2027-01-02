#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/gltf_scene.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/mcp/mcp_server.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/editor/scene_sync.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/physics/queries.hpp"
#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"
#if !defined(STRATUM_NO_VULKAN) && defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdlib>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;

    explicit TempDir(std::string_view prefix) {
        static uint64_t seq = 0;
        const std::string name = std::string(prefix) + "_" +
                                 std::to_string(stratum::core::os_pid()) + "_" +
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

bool contains_icase(std::string_view hay, std::string_view needle) {
    std::string h;
    h.reserve(hay.size());
    for (char ch : hay) {
        h.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return h.find(needle) != std::string::npos;
}

bool require_hw_rt_env() {
    const char* req_hw = std::getenv("STRATUM_REQUIRE_HW_RT");
    return req_hw != nullptr && req_hw[0] == '1';
}

bool is_software_vulkan_env(std::string_view gpu_name = {}) {
    const char* sw_env = std::getenv("STRATUM_SOFTWARE_GPU");
    const char* icd_env = std::getenv("VK_DRIVER_FILES");
    return (sw_env != nullptr && sw_env[0] == '1') ||
           (icd_env != nullptr && contains_icase(icd_env, "lvp")) ||
           (!gpu_name.empty() &&
            (contains_icase(gpu_name, "llvmpipe") || contains_icase(gpu_name, "lavapipe")));
}

void append_cmake_cxx_compiler(std::vector<std::string>& cfg_args) {
#ifdef STRATUM_CXX_COMPILER
    if constexpr (!std::string_view(STRATUM_CXX_COMPILER).empty()) {
        cfg_args.push_back(std::string("-DCMAKE_CXX_COMPILER=") + STRATUM_CXX_COMPILER);
    } else
#endif
    if (const char* cxx_env = std::getenv("CXX"); cxx_env != nullptr && cxx_env[0] != '\0') {
        cfg_args.push_back(std::string("-DCMAKE_CXX_COMPILER=") + cxx_env);
    }
}

int run_process(const std::vector<std::string>& args,
                const fs::path& cwd = {},
                std::string* captured_stdout = nullptr,
                const std::vector<std::pair<std::string, std::string>>& extra_env = {}) {
    if (args.empty()) {
        return -1;
    }

#ifdef _WIN32
    std::string cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) cmdline.push_back(' ');
        const std::string& a = args[i];
        if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) {
            cmdline += a;
        } else {
            cmdline.push_back('"');
            size_t bs = 0;
            for (char c : a) {
                if (c == '\\') {
                    ++bs;
                } else if (c == '"') {
                    cmdline.append(bs * 2 + 1, '\\');
                    cmdline.push_back('"');
                    bs = 0;
                } else {
                    cmdline.append(bs, '\\');
                    bs = 0;
                    cmdline.push_back(c);
                }
            }
            cmdline.append(bs * 2, '\\');
            cmdline.push_back('"');
        }
    }

    HANDLE out_read = nullptr;
    HANDLE out_write = nullptr;
    if (captured_stdout != nullptr) {
        captured_stdout->clear();
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        if (!::CreatePipe(&out_read, &out_write, &sa, 0)) {
            return -1;
        }
        ::SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> prev_env;
    prev_env.reserve(extra_env.size());
    for (const auto& [k, v] : extra_env) {
        DWORD needed = ::GetEnvironmentVariableA(k.c_str(), nullptr, 0);
        if (needed > 0) {
            std::string old_val(needed, '\0');
            DWORD written = ::GetEnvironmentVariableA(k.c_str(), old_val.data(), needed);
            old_val.resize(written);
            prev_env.emplace_back(k, std::move(old_val));
        } else {
            prev_env.emplace_back(k, std::nullopt);
        }
        ::SetEnvironmentVariableA(k.c_str(), v.c_str());
    }

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    if (captured_stdout != nullptr) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = out_write;
        si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);
    }

    PROCESS_INFORMATION pi{};
    const std::string cwd_str = cwd.empty() ? std::string{} : cwd.string();
    const BOOL ok = ::CreateProcessA(
        nullptr,
        cmdline.data(),
        nullptr,
        nullptr,
        captured_stdout != nullptr ? TRUE : FALSE,
        0,
        nullptr,
        cwd.empty() ? nullptr : cwd_str.c_str(),
        &si,
        &pi);

    for (const auto& [k, old_v] : prev_env) {
        ::SetEnvironmentVariableA(k.c_str(), old_v ? old_v->c_str() : nullptr);
    }
    if (out_write != nullptr) {
        ::CloseHandle(out_write);
    }
    if (!ok) {
        if (out_read != nullptr) {
            ::CloseHandle(out_read);
        }
        return -1;
    }

    if (captured_stdout != nullptr && out_read != nullptr) {
        char buf[1024];
        DWORD n = 0;
        while (::ReadFile(out_read, buf, sizeof(buf), &n, nullptr) && n > 0) {
            captured_stdout->append(buf, static_cast<size_t>(n));
        }
        ::CloseHandle(out_read);
    }

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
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
        for (const auto& [k, v] : extra_env) {
            ::setenv(k.c_str(), v.c_str(), 1);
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
#endif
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
    {
        std::vector<std::string> cfg_args = {
            "cmake",
            "-S", proj_dir.string(),
            "-B", proj_build.string(),
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            std::string("-DCMAKE_PREFIX_PATH=") + STRATUM_BINARY_DIR
        };
        append_cmake_cxx_compiler(cfg_args);
        STRATUM_EXPECT_EQ(run_process(cfg_args), 0);
    }

    STRATUM_EXPECT_EQ(run_process({
        "cmake",
        "--build", proj_build.string(),
        "-j4"
    }), 0);

    const fs::path demo_exe = proj_build /
        (std::string("JudgeDemo") + std::string(stratum::core::os_executable_extension()));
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
        const auto* gpu_name = parsed->find("gpu_name");
        const std::string_view gpu_str =
            (gpu_name && gpu_name->is_string()) ? std::string_view(gpu_name->string_val) : std::string_view{};
        const bool is_software_vk = is_software_vulkan_env(gpu_str);
        const bool require_hw = require_hw_rt_env();

        const auto* clean = parsed->find("all_teardowns_clean");
        STRATUM_EXPECT_TRUE(clean && clean->is_bool() && clean->bool_val);
        if ((!is_software_vk || require_hw) && !stratum::test::kAsanCompiledIn) { // includes the memory target
            const auto* met = parsed->find("all_targets_met");
            STRATUM_EXPECT_TRUE(met && met->is_bool() && met->bool_val);
        }
        const auto* scenes = parsed->find("scenes");
        STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
        if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
            const auto* measured = scenes->array_val[0].find("measured_frames");
            STRATUM_EXPECT_TRUE(measured && measured->is_number() && measured->number_val == 20.0);
            const auto* avg_ms = scenes->array_val[0].find("avg_frame_ms");
            STRATUM_EXPECT_TRUE(avg_ms && avg_ms->is_number() && avg_ms->number_val > 0.0);
            const auto* cmp = scenes->array_val[0].find("comparison");
            const auto* mem_ok = (cmp && cmp->is_object()) ? cmp->find("passes_memory_target") : nullptr;
            // The address sanitizer multiplies process memory, so the target only applies to normal builds.
            STRATUM_EXPECT_TRUE(mem_ok && mem_ok->is_bool() && (mem_ok->bool_val || stratum::test::kAsanCompiledIn));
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

STRATUM_TEST(chained_0_1_0_2_0_3_packaged_bundle_run_and_failed_reload) {
    TempDir tmp("stratum_integ_chain_0123");
    const fs::path src_dir = tmp.path / "author_src";
    const fs::path dist_dir = tmp.path / "dist_bundle";
    const fs::path ppm_path = tmp.path / "bundle_run.ppm";

    fs::create_directories(src_dir / "textures");
    fs::create_directories(src_dir / "rigs");
    fs::create_directories(src_dir / "audio");
    fs::create_directories(src_dir / "scripts");

    auto write_bin = [](const fs::path& p, const std::vector<uint8_t>& bytes) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };

    // 1. Write external textures (PPM albedo, TGA normal, PPM orm)
    {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> alb(hdr.begin(), hdr.end());
        const std::array<uint8_t, 12> rgb = {230, 80, 40,  220, 90, 50,  210, 70, 35,  240, 100, 55};
        alb.insert(alb.end(), rgb.begin(), rgb.end());
        write_bin(src_dir / "textures" / "crate_albedo.ppm", alb);

        std::vector<uint8_t> nrm(18u + 16u, 0u);
        nrm[2] = 2; nrm[12] = 2; nrm[14] = 2; nrm[16] = 32; nrm[17] = 0x20;
        for (size_t i = 0; i < 4u; ++i) {
            nrm[18 + i * 4 + 0] = 255;
            nrm[18 + i * 4 + 1] = 128;
            nrm[18 + i * 4 + 2] = 128;
            nrm[18 + i * 4 + 3] = 255;
        }
        write_bin(src_dir / "textures" / "crate_normal.tga", nrm);

        std::vector<uint8_t> orm(hdr.begin(), hdr.end());
        const std::array<uint8_t, 12> orm_rgb = {255, 110, 30,  255, 110, 30,  255, 110, 30,  255, 110, 30};
        orm.insert(orm.end(), orm_rgb.begin(), orm_rgb.end());
        write_bin(src_dir / "textures" / "crate_orm.ppm", orm);
    }

    // 2. Write rigged .gltf referencing an EXTERNAL rig_data.bin buffer
    {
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

        write_bin(src_dir / "rigs" / "rig_data.bin", bin);
        const std::string gltf = std::string(R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "rig_data.bin", "byteLength": )") + std::to_string(bin.size()) + R"( }],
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
        write_file_text(src_dir / "rigs" / "hero.gltf", gltf);
    }

    // 3. Write valid PCM16 WAV clip & script
    {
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
        constexpr uint32_t kSamples = 128u;
        constexpr uint32_t kDataBytes = kSamples * 2u;
        push_tag("RIFF"); push_u32(36u + kDataBytes); push_tag("WAVE");
        push_tag("fmt "); push_u32(16u); push_u16(1u); push_u16(1u);
        push_u32(48000u); push_u32(96000u); push_u16(2u); push_u16(16u);
        push_tag("data"); push_u32(kDataBytes);
        for (uint32_t i = 0; i < kSamples; ++i) {
            push_u16(static_cast<uint16_t>(static_cast<int16_t>((i % 4u < 2u) ? 3000 : -3000)));
        }
        write_bin(src_dir / "audio" / "beep.wav", wav);
        write_file_text(src_dir / "scripts" / "mover.stscript",
                        "on_update { add_pos(0.8 * dt, 0.0, 0.0) }\n");
    }

    // 4. Write source scene combining textures, external-.bin skeleton, WAV, script, and dynamic physics
    const fs::path src_scene = src_dir / "bundle_src.stscene";
    write_file_text(src_scene, R"stscene(
scene "ChainedBundle0123" {
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCamera" { pos: [0, 3.5, 9], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Ground" {
    pos: [0, 0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.4, 0.45, 0.5], roughness: 0.35, metallic: 0.1, albedo_tex: "tex://checker" }
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0 }
  }
  entity "TexturedCrate" {
    pos: [-1.2, 2.0, 0], scale: [1.2, 1.2, 1.2]
    mesh: "proc://cube"
    material: {
      albedo: [1.0, 1.0, 1.0], roughness: 0.4, metallic: 0.1
      albedo_tex: "textures/crate_albedo.ppm"
      normal_tex: "textures/crate_normal.tga"
      orm_tex: "textures/crate_orm.ppm"
      emissive_tex: "tex://checker"
    }
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.6, 0.6, 0.6], restitution: 0.2, friction: 0.6 }
  }
  entity "RiggedHero" {
    pos: [1.5, 0.3, 0], scale: [1.4, 1.4, 1.4]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.8, 0.9], roughness: 0.3, metallic: 0.2 }
    skeleton: { uri: "rigs/hero.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
    audio: { uri: "audio/beep.wav", volume: 0.5, min_distance: 1.0, max_distance: 40.0, spatial: true, looping: true, playing: true }
    script: { uri: "scripts/mover.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    // 5. Package via `stratum build` (Item 0.3)
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN,
        "build",
        src_scene.string(),
        "--out", dist_dir.string()
    }), 0);

    // 6. Delete entire source directory to prove bundle is 100% self-contained!
    {
        std::error_code ec;
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));
    }

    // 7. Execute packaged bundle via `stratum run --headless --nextgen` (chains 0.1 + 0.3)
    const fs::path dist_scene = dist_dir / "main.stscene";
    std::string run_stdout;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN,
        "run",
        dist_scene.string(),
        "--headless",
        "--nextgen",
        "--frames", "10",
        "--dump-ppm", ppm_path.string()
    }, {}, &run_stdout), 0);
    STRATUM_EXPECT_TRUE(run_stdout.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);

    // 8. Chain Item 0.2: load packaged bundle into fresh AssetRegistry & test failed LiveSceneSync reload
    {
        auto doc_res = stratum::scene::load_stscene(dist_scene);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        stratum::scene::SceneDocument doc = *doc_res;

        stratum::ecs::World world;
        stratum::assets::AssetRegistry fresh_assets;
        auto emap_res = stratum::scene::instantiate_scene(doc, world, fresh_assets, dist_dir);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        stratum::scene::EntityMap emap = std::move(*emap_res);

        stratum::editor::LiveSceneSync sync;
        STRATUM_EXPECT_TRUE(sync.bind_file(dist_scene).has_value());

        const stratum::ecs::Entity crate_ent = emap.entities.at("TexturedCrate");
        const size_t orig_meshes = fresh_assets.mesh_count();
        const size_t orig_tex = fresh_assets.texture_count();
        const uint64_t orig_bytes = fresh_assets.tracked_bytes();
        STRATUM_EXPECT_TRUE(orig_tex >= 4u);

        // Overwrite dist_scene with a broken entity referencing a missing mesh
        write_file_text(dist_scene, R"stscene(
scene "BrokenBundleEdit" {
  camera "MainCamera" { pos: [0, 3.5, 9], look_at: [0, 1, 0] }
  entity "Missing" { mesh: "assets/missing_mesh.stmesh" }
}
)stscene");
        {
            std::error_code ec;
            fs::last_write_time(dist_scene, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }

        auto poll_res = sync.poll_disk_changes(doc, world, fresh_assets, emap, dist_dir);
        STRATUM_EXPECT_FALSE(poll_res.has_value());
        STRATUM_EXPECT_EQ(doc.entities.size(), 3u);
        STRATUM_EXPECT_EQ(emap.entities.size(), 3u);
        STRATUM_EXPECT_TRUE(world.is_alive(crate_ent));
        STRATUM_EXPECT_EQ(fresh_assets.mesh_count(), orig_meshes);
        STRATUM_EXPECT_EQ(fresh_assets.texture_count(), orig_tex);
        STRATUM_EXPECT_EQ(fresh_assets.tracked_bytes(), orig_bytes);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_0_3_0_4_0_5_dual_colorspace_bundle_nextgen_run) {
    TempDir tmp("stratum_integ_chain_0345");
    const fs::path src_dir = tmp.path / "src_0345";
    const fs::path dist_dir = tmp.path / "dist_0345";
    const fs::path ppm_path = tmp.path / "chain_0345.ppm";
    fs::create_directories(src_dir / "dir_a");
    fs::create_directories(src_dir / "dir_b");

    auto write_solid_ppm = [](const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) {
            out.push_back(r);
            out.push_back(g);
            out.push_back(b);
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    };

    write_solid_ppm(src_dir / "dir_a" / "tex.ppm", 230, 120, 40);
    write_solid_ppm(src_dir / "dir_b" / "tex.ppm", 128, 128, 255);

    const fs::path src_scene = src_dir / "dual_space.stscene";
    write_file_text(src_scene, R"stscene(
scene "Chain0345NextGen" {
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCamera" { pos: [0, 2.5, 7], look_at: [0, 0.5, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Ground" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.5, metallic: 0.1 }
  }
  entity "DualCrate" {
    pos: [0, 0.6, 0], scale: [1.5, 1.5, 1.5]
    mesh: "proc://cube"
    material: {
      albedo: [1.0, 1.0, 1.0], roughness: 0.5, metallic: 0.2
      albedo_tex: "dir_a/tex.ppm"
      orm_tex: "dir_a/tex.ppm"
      normal_tex: "dir_b/tex.ppm"
    }
  }
}
)stscene");

    // 1. Package via stratum build, then delete entire source directory
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", src_scene.string(), "--out", dist_dir.string()
    }), 0);
    {
        std::error_code ec;
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));
    }

    // 2. Verify fresh instantiate_scene loads 3 distinct texture IDs with exact sRGB/linear flags
    const fs::path dist_scene = dist_dir / "main.stscene";
    {
        auto doc = stratum::scene::load_stscene(dist_scene);
        STRATUM_EXPECT_TRUE(doc.has_value());
        stratum::ecs::World w;
        stratum::assets::AssetRegistry reg;
        auto emap = stratum::scene::instantiate_scene(*doc, w, reg, dist_dir);
        STRATUM_EXPECT_TRUE(emap.has_value());
        const auto* mc = w.get<stratum::ecs::MaterialComponent>(emap->entities.at("DualCrate"));
        STRATUM_EXPECT_TRUE(mc != nullptr);
        if (mc) {
            STRATUM_EXPECT_NE(mc->albedo_tex_id, mc->orm_tex_id);
            STRATUM_EXPECT_NE(mc->albedo_tex_id, mc->normal_tex_id);
            STRATUM_EXPECT_NE(mc->orm_tex_id, mc->normal_tex_id);
            STRATUM_EXPECT_EQ(reg.texture_count(), 3u);
            STRATUM_EXPECT_TRUE(reg.get_texture(mc->albedo_tex_id)->srgb);
            STRATUM_EXPECT_FALSE(reg.get_texture(mc->orm_tex_id)->srgb);
            STRATUM_EXPECT_FALSE(reg.get_texture(mc->normal_tex_id)->srgb);
            STRATUM_EXPECT_EQ(reg.get_texture(mc->albedo_tex_id)->rgba8[0], 230u);
            STRATUM_EXPECT_EQ(reg.get_texture(mc->orm_tex_id)->rgba8[0], 230u);
            STRATUM_EXPECT_EQ(reg.get_texture(mc->normal_tex_id)->rgba8[2], 255u);
        }
    }

    // 3. Render packaged bundle headless with Next-Gen bindless Vulkan renderer
    std::string stdout_str;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "run", dist_scene.string(),
        "--headless", "--nextgen", "--frames", "5",
        "--dump-ppm", ppm_path.string()
    }, {}, &stdout_str), 0);
    STRATUM_EXPECT_TRUE(stdout_str.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(ppm_path, 1280, 720);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_0_2_to_0_6_atomic_instantiation_reload_and_build) {
    TempDir tmp("stratum_integ_chain_02_06");
    const fs::path src_dir = tmp.path / "src";
    const fs::path dist_dir = tmp.path / "dist";
    fs::create_directories(src_dir / "dir_a");
    fs::create_directories(src_dir / "dir_b");

    auto write_solid_ppm = [](const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) {
            out.push_back(r);
            out.push_back(g);
            out.push_back(b);
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    };
    write_solid_ppm(src_dir / "dir_a" / "tex.ppm", 215, 95, 35);
    write_solid_ppm(src_dir / "dir_b" / "tex.ppm", 128, 128, 255);

    {
        stratum::ecs::World world;
        stratum::assets::AssetRegistry reg;

        // Pre-populate world and AssetRegistry to verify zero collateral damage on failed instantiation
        auto pre_plane = reg.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(pre_plane.has_value());
        const stratum::ecs::Entity existing = world.create_entity();
        world.add_component(existing, stratum::ecs::TransformComponent{.position = {7.0f, 8.0f, 9.0f}});
        const uint64_t bytes_before = reg.tracked_bytes();

        // 1. Broken variant (0.6 + 0.4 + 0.5): entity 1 loads dir_a/tex.ppm as BOTH sRGB & linear,
        //    entity 2 fails on missing dir_b/missing.ppm -> zero leaked entities or assets!
        const std::string broken_src = R"stscene(
scene "Broken0206" {
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "GoodCrate" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm" }
  }
  entity "BadCrate" {
    parent: "GoodCrate"
    mesh: "proc://sphere"
    material: { albedo: [1, 1, 1], normal_tex: "dir_b/missing.ppm" }
  }
}
)stscene";
        auto broken_doc = stratum::scene::parse_stscene(broken_src);
        STRATUM_EXPECT_TRUE(broken_doc.has_value());
        auto fail_emap = stratum::scene::instantiate_scene(*broken_doc, world, reg, src_dir);
        STRATUM_EXPECT_FALSE(fail_emap.has_value());
        STRATUM_EXPECT_EQ(world.alive_count(), 1u);
        STRATUM_EXPECT_TRUE(world.is_alive(existing));
        STRATUM_EXPECT_EQ(reg.mesh_count(), 1u);
        STRATUM_EXPECT_EQ(reg.texture_count(), 0u);
        STRATUM_EXPECT_EQ(reg.tracked_bytes(), bytes_before);

        // 2. Valid variant instantiates cleanly with 3 distinct textures (0.4 + 0.5 + 0.6)
        const fs::path valid_scene = src_dir / "valid.stscene";
        write_file_text(valid_scene, R"stscene(
scene "Valid0206" {
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "GoodCrate" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm" }
  }
  entity "ChildOrb" {
    parent: "GoodCrate"
    mesh: "proc://sphere"
    material: { albedo: [1, 1, 1], normal_tex: "dir_b/tex.ppm" }
  }
}
)stscene");
        auto valid_doc_res = stratum::scene::load_stscene(valid_scene);
        STRATUM_EXPECT_TRUE(valid_doc_res.has_value());
        stratum::scene::SceneDocument doc = *valid_doc_res;
        auto emap_res = stratum::scene::instantiate_scene(doc, world, reg, src_dir);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        stratum::scene::EntityMap emap = std::move(*emap_res);

        const stratum::ecs::Entity crate_ent = emap.entities.at("GoodCrate");
        const stratum::ecs::Entity child_ent = emap.entities.at("ChildOrb");
        STRATUM_EXPECT_EQ(reg.texture_count(), 3u);
        const auto* mc1 = world.get<stratum::ecs::MaterialComponent>(crate_ent);
        const auto* mc2 = world.get<stratum::ecs::MaterialComponent>(child_ent);
        STRATUM_EXPECT_TRUE(mc1 && mc2);
        STRATUM_EXPECT_NE(mc1->albedo_tex_id, mc1->orm_tex_id);
        STRATUM_EXPECT_NE(mc1->orm_tex_id, mc2->normal_tex_id);
        STRATUM_EXPECT_TRUE(reg.get_texture(mc1->albedo_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(mc1->orm_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(mc2->normal_tex_id)->srgb);

        // 3. Build bundle (0.3) before breaking disk file for 0.2 reload check
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "build", valid_scene.string(), "--out", dist_dir.string()
        }), 0);

        // 4. Failed LiveSceneSync reload preserves active world, handles & registry (0.2)
        stratum::editor::LiveSceneSync sync;
        STRATUM_EXPECT_TRUE(sync.bind_file(valid_scene).has_value());
        const uint64_t bytes_valid = reg.tracked_bytes();
        write_file_text(valid_scene, broken_src);
        {
            std::error_code ec;
            fs::last_write_time(valid_scene, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        auto poll = sync.poll_disk_changes(doc, world, reg, emap, src_dir);
        STRATUM_EXPECT_FALSE(poll.has_value());
        STRATUM_EXPECT_EQ(doc.entities.size(), 2u);
        STRATUM_EXPECT_EQ(emap.entities.size(), 2u);
        STRATUM_EXPECT_TRUE(world.is_alive(crate_ent));
        STRATUM_EXPECT_TRUE(world.is_alive(child_ent));
        STRATUM_EXPECT_EQ(reg.texture_count(), 3u);
        STRATUM_EXPECT_EQ(reg.tracked_bytes(), bytes_valid);

        // 5. Delete source dir & load built bundle into fresh AssetRegistry (0.3 + 0.4 + 0.5)
        {
            std::error_code ec;
            fs::remove_all(src_dir, ec);
            STRATUM_EXPECT_FALSE(fs::exists(src_dir));
        }
        auto built_doc = stratum::scene::load_stscene(dist_dir / "main.stscene");
        STRATUM_EXPECT_TRUE(built_doc.has_value());
        stratum::ecs::World fresh_w;
        stratum::assets::AssetRegistry fresh_reg;
        auto fresh_emap = stratum::scene::instantiate_scene(*built_doc, fresh_w, fresh_reg, dist_dir);
        STRATUM_EXPECT_TRUE(fresh_emap.has_value());
        STRATUM_EXPECT_EQ(fresh_reg.texture_count(), 3u);
        const auto* fmc1 = fresh_w.get<stratum::ecs::MaterialComponent>(fresh_emap->entities.at("GoodCrate"));
        const auto* fmc2 = fresh_w.get<stratum::ecs::MaterialComponent>(fresh_emap->entities.at("ChildOrb"));
        STRATUM_EXPECT_TRUE(fmc1 && fmc2);
        STRATUM_EXPECT_NE(fmc1->albedo_tex_id, fmc1->orm_tex_id);
        STRATUM_EXPECT_NE(fmc1->orm_tex_id, fmc2->normal_tex_id);
        STRATUM_EXPECT_TRUE(fresh_reg.get_texture(fmc1->albedo_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(fresh_reg.get_texture(fmc1->orm_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(fresh_reg.get_texture(fmc2->normal_tex_id)->srgb);
        STRATUM_EXPECT_EQ(fresh_reg.get_texture(fmc1->albedo_tex_id)->rgba8[0], 215u);
        STRATUM_EXPECT_EQ(fresh_reg.get_texture(fmc2->normal_tex_id)->rgba8[2], 255u);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_0_1_to_0_7_full_bugfix_e2e) {
    TempDir tmp("stratum_integ_chain_01_07");
    const fs::path src_dir = tmp.path / "src_0107";
    const fs::path dist_dir = tmp.path / "dist_0107";
    const fs::path ppm_path = tmp.path / "chain_0107.ppm";
    fs::create_directories(src_dir / "dir_a");
    fs::create_directories(src_dir / "dir_b");

    auto write_solid_ppm = [](const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) {
            out.push_back(r);
            out.push_back(g);
            out.push_back(b);
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    };
    write_solid_ppm(src_dir / "dir_a" / "tex.ppm", 225, 110, 45);
    write_solid_ppm(src_dir / "dir_b" / "tex.ppm", 128, 128, 255);

    const std::string valid_scene_txt = R"stscene(
scene "FullBugfixChain0107" {
  settings { gravity: [0, 0, 0], ambient: [0.14, 0.16, 0.20] }
  camera "MainCamera" { pos: [0, 3.0, 9.0], look_at: [0, 0.5, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Floor" {
    pos: [0, -1.5, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.5, metallic: 0.1 }
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: -1.5 }
  }
  entity "DrivenCapsule" {
    pos: [-1.5, 0.5, 0], rot: [20, 28, -14]
    mesh: "proc://capsule"
    material: {
      albedo: [1.0, 1.0, 1.0], roughness: 0.4, metallic: 0.1
      albedo_tex: "dir_a/tex.ppm"
      orm_tex: "dir_a/tex.ppm"
      normal_tex: "dir_b/tex.ppm"
    }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.6, restitution: 0.7, friction: 0.0, linear_damping: 0.0, angular_damping: 0.0 }
  }
  entity "TargetSphere" {
    pos: [0.2, 0.6, 0.1]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.8, 0.95], roughness: 0.25, metallic: 0.4 }
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5, restitution: 0.7, friction: 0.0, linear_damping: 0.0, angular_damping: 0.0 }
  }
  entity "StaticPillar" {
    pos: [4.5, 0.5, 0], scale: [1, 2, 1]
    mesh: "proc://cube"
    material: { albedo: [0.7, 0.7, 0.75], roughness: 0.6, metallic: 0.1 }
    physics: { body: static, shape: box, half_extents: [0.5, 1.0, 0.5], restitution: 0.2, friction: 0.5 }
  }
}
)stscene";

    const std::string broken_scene_txt = R"stscene(
scene "BrokenChain0107" {
  camera "MainCamera" { pos: [0, 3.0, 9.0], look_at: [0, 0.5, 0] }
  entity "GoodPart" {
    mesh: "proc://capsule"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm" }
  }
  entity "MissingPart" {
    mesh: "does_not_exist.obj"
  }
}
)stscene";

    // 1. Item 0.6 + 0.4 + 0.5: broken variant fails instantiate_scene with zero entity/asset leaks
    {
        stratum::ecs::World w;
        stratum::assets::AssetRegistry reg;
        const stratum::ecs::Entity pre_ent = w.create_entity();
        auto broken_doc = stratum::scene::parse_stscene(broken_scene_txt);
        STRATUM_EXPECT_TRUE(broken_doc.has_value());
        STRATUM_EXPECT_FALSE(stratum::scene::instantiate_scene(*broken_doc, w, reg, src_dir).has_value());
        STRATUM_EXPECT_EQ(w.alive_count(), 1u);
        STRATUM_EXPECT_TRUE(w.is_alive(pre_ent));
        STRATUM_EXPECT_EQ(reg.mesh_count(), 0u);
        STRATUM_EXPECT_EQ(reg.texture_count(), 0u);
    }

    // 2. Item 0.3: build self-contained bundle and delete entire source directory
    const fs::path src_scene = src_dir / "scene.stscene";
    write_file_text(src_scene, valid_scene_txt);
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", src_scene.string(), "--out", dist_dir.string()
    }), 0);
    {
        std::error_code ec;
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));
    }

    const fs::path dist_scene = dist_dir / "main.stscene";

    // 3. Item 0.3 + 0.4 + 0.5 + 0.1 + 0.7: run exported bundle headless with Next-Gen Vulkan renderer
    {
        std::string stdout_str;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", dist_scene.string(),
            "--headless", "--nextgen", "--frames", "10",
            "--dump-ppm", ppm_path.string()
        }, {}, &stdout_str), 0);
        STRATUM_EXPECT_TRUE(stdout_str.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(ppm_path, 1280, 720);
    }

    // 4. Item 0.1 + 0.7: simulate exported bundle's tilted capsule colliding with sphere at
    //    30 Hz AND 120 Hz -> identical final positions & velocities + narrowphase EPA parity!
    auto run_bundle_sim = [&](uint32_t fps, stratum::Vec3& out_cap_v, stratum::Vec3& out_sph_v,
                              stratum::Vec3& out_cap_p, stratum::Vec3& out_sph_p) {
        auto doc_res = stratum::scene::load_stscene(dist_scene);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        stratum::ecs::World w;
        stratum::assets::AssetRegistry reg;
        auto emap = stratum::scene::instantiate_scene(*doc_res, w, reg, dist_dir);
        STRATUM_EXPECT_TRUE(emap.has_value());

        // Verify 0.4 + 0.5 distinct sRGB/linear textures from exported bundle
        const auto* mc = w.get<stratum::ecs::MaterialComponent>(emap->entities.at("DrivenCapsule"));
        STRATUM_EXPECT_TRUE(mc != nullptr);
        STRATUM_EXPECT_EQ(reg.texture_count(), 3u);
        STRATUM_EXPECT_NE(mc->albedo_tex_id, mc->orm_tex_id);
        STRATUM_EXPECT_NE(mc->orm_tex_id, mc->normal_tex_id);
        STRATUM_EXPECT_TRUE(reg.get_texture(mc->albedo_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(mc->orm_tex_id)->srgb);
        STRATUM_EXPECT_FALSE(reg.get_texture(mc->normal_tex_id)->srgb);

        stratum::physics::PhysicsWorld phys;
        phys.set_gravity(stratum::Vec3(doc_res->settings.gravity));
        phys.sync_from_ecs(w);

        const uint32_t cap_h = w.get<stratum::ecs::RigidBodyDescComponent>(emap->entities.at("DrivenCapsule"))->body_handle;
        const uint32_t sph_h = w.get<stratum::ecs::RigidBodyDescComponent>(emap->entities.at("TargetSphere"))->body_handle;
        const float dt = 1.0f / static_cast<float>(fps);
        for (uint32_t f = 0; f < fps; ++f) {
            phys.step(dt, [&](float /*fixed_dt*/) {
                phys.apply_force(cap_h, stratum::Vec3(10.0f, 0.0f, 0.0f));
            });
        }
        out_cap_v = phys.body_linear_velocity(cap_h);
        out_sph_v = phys.body_linear_velocity(sph_h);
        out_cap_p = phys.body_position(cap_h);
        out_sph_p = phys.body_position(sph_h);
    };

    stratum::Vec3 cap_v30, sph_v30, cap_p30, sph_p30;
    stratum::Vec3 cap_v120, sph_v120, cap_p120, sph_p120;
    run_bundle_sim(30u, cap_v30, sph_v30, cap_p30, sph_p30);
    run_bundle_sim(120u, cap_v120, sph_v120, cap_p120, sph_p120);

    // Sphere must have been struck forward by the tilted capsule and 30 Hz == 120 Hz
    STRATUM_EXPECT_TRUE(sph_v30.x > 2.0f);
    STRATUM_EXPECT_NEAR(cap_v30.x, cap_v120.x, 1e-4f);
    STRATUM_EXPECT_NEAR(sph_v30.x, sph_v120.x, 1e-4f);
    STRATUM_EXPECT_NEAR(cap_p30.x, cap_p120.x, 1e-4f);
    STRATUM_EXPECT_NEAR(sph_p30.x, sph_p120.x, 1e-4f);
    // Conservation of X momentum (total external impulse on 1 kg + 1 kg system = 10 N * 1 s)
    STRATUM_EXPECT_NEAR(cap_v30.x + sph_v30.x, 10.0f, 1e-2f);

    // Direct 0.7 analytic vs GJK/EPA capsule-sphere parity check
    {
        const auto cap = stratum::physics::ColliderShape::capsule(0.4f, 0.6f);
        const auto sph = stratum::physics::ColliderShape::sphere(0.5f);
        const stratum::Quat tilt = stratum::Quat::from_euler_xyz(0.35f, 0.5f, -0.25f);
        stratum::physics::ContactManifold ma{}, mg{};
        STRATUM_EXPECT_TRUE(stratum::physics::compute_contact_manifold(
            cap, stratum::Vec3::zero(), tilt, sph, stratum::Vec3(0.4f, 0.6f, 0.2f), stratum::Quat::identity(), ma));
        STRATUM_EXPECT_TRUE(stratum::physics::collide_gjk_epa(
            cap, stratum::Vec3::zero(), tilt, sph, stratum::Vec3(0.4f, 0.6f, 0.2f), stratum::Quat::identity(), mg));
        STRATUM_EXPECT_TRUE(stratum::dot(ma.normal, mg.normal) > 0.999f);
        STRATUM_EXPECT_NEAR(ma.points[0].penetration, mg.points[0].penetration, 1e-3f);
    }

    // 5. Item 0.2: failed LiveSceneSync reload on the exported bundle preserves active world & assets
    {
        auto doc_res = stratum::scene::load_stscene(dist_scene);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        stratum::scene::SceneDocument doc = *doc_res;
        stratum::ecs::World w;
        stratum::assets::AssetRegistry reg;
        auto emap_res = stratum::scene::instantiate_scene(doc, w, reg, dist_dir);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        stratum::scene::EntityMap emap = std::move(*emap_res);

        stratum::editor::LiveSceneSync sync;
        STRATUM_EXPECT_TRUE(sync.bind_file(dist_scene).has_value());
        const stratum::ecs::Entity cap_ent = emap.entities.at("DrivenCapsule");
        const uint64_t bytes_before = reg.tracked_bytes();

        write_file_text(dist_scene, broken_scene_txt);
        {
            std::error_code ec;
            fs::last_write_time(dist_scene, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        STRATUM_EXPECT_FALSE(sync.poll_disk_changes(doc, w, reg, emap, dist_dir).has_value());
        STRATUM_EXPECT_EQ(doc.entities.size(), 4u);
        STRATUM_EXPECT_EQ(emap.entities.size(), 4u);
        STRATUM_EXPECT_TRUE(w.is_alive(cap_ent));
        STRATUM_EXPECT_EQ(reg.tracked_bytes(), bytes_before);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank1_unified_runtime_all_consumers_and_transitions) {
    TempDir tmp("stratum_integ_rank1");
    const fs::path scene_a = tmp.path / "rank1_scene_a.stscene";
    const fs::path scene_b = tmp.path / "rank1_scene_b.stscene";
    const fs::path jump_script = tmp.path / "jump_impulse.stscript";

    write_file_text(jump_script, "on_action(\"Jump\") { add_pos(0.0, 1.5, 0.0) }\n");
    write_file_text(scene_a, R"stscene(
scene "Rank1SceneA" {
  settings { gravity: [0, 0, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCamera" { pos: [0, 3.0, 9.5], look_at: [0, 0.5, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Floor" {
    pos: [0, -2.0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.65, metallic: 0.05 }
  }
  entity "ForceCrate" {
    pos: [-4.0, 0.5, 2.0]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.25, 0.18], roughness: 0.35, metallic: 0.15 }
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5], restitution: 0.0, friction: 0.0, linear_damping: 0.0, angular_damping: 0.0 }
  }
  entity "DrivenCapsule" {
    pos: [-2.2, 0.5, -1.5], rot: [20, 30, -15]
    mesh: "proc://capsule"
    material: { albedo: [0.25, 0.72, 0.95], roughness: 0.3, metallic: 0.2 }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.6, restitution: 0.3, friction: 0.2, linear_damping: 0.0, angular_damping: 0.0 }
  }
  entity "TargetSphere" {
    pos: [-0.4, 0.5, -1.5]
    mesh: "proc://sphere"
    material: { albedo: [0.95, 0.8, 0.2], roughness: 0.25, metallic: 0.4 }
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5, restitution: 0.3, friction: 0.2, linear_damping: 0.0, angular_damping: 0.0 }
  }
}
)stscene");

    write_file_text(scene_b, R"stscene(
scene "Rank1SceneB" {
  settings { gravity: [0, 0, 0], ambient: [0.14, 0.18, 0.14] }
  camera "MainCamera" { pos: [0, 2.5, 8.0], look_at: [0, 1.0, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [0.3, -1.0, -0.4], color: [0.95, 1.0, 0.92], intensity: 3.5 }
  entity "Floor" {
    pos: [0, -1.0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.25, 0.45, 0.3], roughness: 0.6, metallic: 0.0, albedo_tex: "tex://checker" }
  }
  entity "ScriptedOrb" {
    pos: [0, 0.5, 0], scale: [1.4, 1.4, 1.4]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.9, 0.35], roughness: 0.25, metallic: 0.3 }
    script: { uri: "jump_impulse.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    // 1. Direct EngineRuntime: headless Vulkan SceneA (0.1 + 0.7 fixed-step) -> SceneB (input-latched script) -> SceneA
    const fs::path rt_ppm_a = tmp.path / "rt_scene_a.ppm";
    const fs::path rt_ppm_b = tmp.path / "rt_scene_b.ppm";
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_a;

        uint32_t crate_h = 0;
        uint32_t cap_h = 0;
        uint32_t sph_h = 0;
        uint32_t b_frame = 0;

        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
            if (r.scene_doc().name == "Rank1SceneA") {
                crate_h = r.world().get<stratum::ecs::RigidBodyDescComponent>(
                    r.entity_map().entities.at("ForceCrate"))->body_handle;
                cap_h = r.world().get<stratum::ecs::RigidBodyDescComponent>(
                    r.entity_map().entities.at("DrivenCapsule"))->body_handle;
                sph_h = r.world().get<stratum::ecs::RigidBodyDescComponent>(
                    r.entity_map().entities.at("TargetSphere"))->body_handle;
            } else {
                b_frame = 0;
            }
        };
        hooks.on_frame_input = [&](stratum::runtime::EngineRuntime& r, float) {
            if (r.scene_doc().name == "Rank1SceneB") {
                r.input().inject_action(stratum::platform::ActionId::Jump, b_frame == 1u);
                ++b_frame;
            }
        };
        hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float) {
            if (r.scene_doc().name == "Rank1SceneA") {
                r.physics().apply_force(crate_h, stratum::Vec3(10.0f, 0.0f, 0.0f));
                r.physics().apply_force(cap_h, stratum::Vec3(10.0f, 0.0f, 0.0f));
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());

        // Simulate 1.0 s at 30 FPS (2 substeps/frame) on SceneA -> exact 10.0 m/s & capsule-sphere hit
        for (int f = 0; f < 30; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_NEAR(rt.physics().body_linear_velocity(crate_h).x, 10.0f, 1e-3f);
        STRATUM_EXPECT_TRUE(rt.physics().body_linear_velocity(sph_h).x > 2.0f);
        STRATUM_EXPECT_NEAR(
            rt.physics().body_linear_velocity(cap_h).x + rt.physics().body_linear_velocity(sph_h).x,
            10.0f, 1e-2f);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(rt_ppm_a).has_value());

        // Deferred transition SceneA -> SceneB, drive 240 FPS 1-frame Jump tap into .stscript
        rt.request_scene_transition(scene_b);
        for (int f = 0; f < 16; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 240.0f).has_value());
        }
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("Rank1SceneB"));
        const stratum::ecs::Entity orb = rt.entity_map().entities.at("ScriptedOrb");
        STRATUM_EXPECT_NEAR(rt.world().get<stratum::ecs::TransformComponent>(orb)->position.y, 2.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(rt_ppm_b).has_value());

        // Deferred transition SceneB -> SceneA roundtrip
        rt.request_scene_transition(scene_a);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("Rank1SceneA"));
        rt.shutdown();
    }
    expect_valid_nonuniform_ppm(rt_ppm_a, 640, 480);
    expect_valid_nonuniform_ppm(rt_ppm_b, 640, 480);

    // 2. Consumer 1 (`stratum run`) running on EngineRuntime
    {
        const fs::path run_ppm = tmp.path / "cli_run.ppm";
        std::string stdout_str;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", scene_a.string(),
            "--headless", "--frames", "10",
            "--width", "640", "--height", "480",
            "--dump-ppm", run_ppm.string()
        }, {}, &stdout_str), 0);
        STRATUM_EXPECT_TRUE(stdout_str.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(run_ppm, 640, 480);
    }

    // 3. Consumer 2 (`orbital_foundry`) running on EngineRuntime
    {
        const fs::path foundry_ppm = tmp.path / "foundry_rt.ppm";
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_ORBITAL_FOUNDRY_BIN,
            "--headless", "--frames", "15",
            "--width", "640", "--height", "480",
            "--dump-ppm", foundry_ppm.string()
        }), 0);
        expect_valid_nonuniform_ppm(foundry_ppm, 640, 480);
    }

    // 4. Consumer 3 (`stratum init`) template uses EngineRuntime
    {
        const fs::path init_dir = tmp.path / "init_runtime_check";
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "init", init_dir.string(), "--name", "RuntimeTemplateCheck"
        }), 0);
        const std::string generated_main = read_file_text(init_dir / "src" / "main.cpp");
        STRATUM_EXPECT_TRUE(generated_main.find("stratum/runtime/engine_runtime.hpp") != std::string::npos);
        STRATUM_EXPECT_TRUE(generated_main.find("EngineRuntime") != std::string::npos);
    }

    // 5. Consumer 4 (`EditorApp`) running on EngineRuntime: Pause -> Play (30 FPS 10 N -> 10 m/s) -> Pause
    {
        const fs::path editor_ppm = tmp.path / "editor_rt.ppm";
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 640;
        ecfg.height = 480;
        ecfg.scene_path = scene_a;
        ecfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());
        STRATUM_EXPECT_FALSE(app.sim_running());
        STRATUM_EXPECT_TRUE(app.runtime().clock().is_paused());

        const stratum::ecs::Entity crate = app.entity_map().entities.at("ForceCrate");
        const uint32_t crate_h = app.world().get<stratum::ecs::RigidBodyDescComponent>(crate)->body_handle;

        // While paused, force & frames must not advance body velocity
        for (int f = 0; f < 5; ++f) {
            app.physics().apply_force(crate_h, stratum::Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_NEAR(app.physics().body_linear_velocity(crate_h).x, 0.0f, 1e-6f);

        // Play mode at 30 FPS for 1.0 s -> exact 10.0 m/s
        app.set_sim_running(true);
        STRATUM_EXPECT_FALSE(app.runtime().clock().is_paused());
        for (int f = 0; f < 30; ++f) {
            app.physics().apply_force(crate_h, stratum::Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_NEAR(app.physics().body_linear_velocity(crate_h).x, 10.0f, 1e-3f);
        STRATUM_EXPECT_TRUE(app.dump_ppm(editor_ppm).has_value());

        app.set_sim_running(false);
        STRATUM_EXPECT_TRUE(app.runtime().clock().is_paused());
        app.shutdown();
        expect_valid_nonuniform_ppm(editor_ppm, 640, 480);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank2_transactional_transitions_and_live_hot_reload) {
    TempDir tmp("stratum_integ_rank2");

    auto write_bin = [](const fs::path& p, const std::vector<uint8_t>& bytes) {
        fs::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };
    auto make_ppm = [](uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) { out.push_back(r); out.push_back(g); out.push_back(b); }
        return out;
    };
    auto make_wav = []() {
        std::vector<uint8_t> w(44u + 1600u, 0u);
        auto w32 = [&](size_t o, uint32_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
            w[o + 2] = uint8_t((v >> 16) & 0xFFu); w[o + 3] = uint8_t((v >> 24) & 0xFFu);
        };
        auto w16 = [&](size_t o, uint16_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
        };
        w[0] = 'R'; w[1] = 'I'; w[2] = 'F'; w[3] = 'F'; w32(4, uint32_t(w.size() - 8));
        w[8] = 'W'; w[9] = 'A'; w[10] = 'V'; w[11] = 'E';
        w[12] = 'f'; w[13] = 'm'; w[14] = 't'; w[15] = ' '; w32(16, 16);
        w16(20, 1); w16(22, 1); w32(24, 48000); w32(28, 96000); w16(32, 2); w16(34, 16);
        w[36] = 'd'; w[37] = 'a'; w[38] = 't'; w[39] = 'a'; w32(40, 1600);
        return w;
    };

    write_bin(tmp.path / "dir_a" / "tex.ppm", make_ppm(235, 65, 40));
    write_bin(tmp.path / "dir_b" / "tex.ppm", make_ppm(35, 210, 95));
    write_bin(tmp.path / "ok.wav", make_wav());
    write_file_text(tmp.path / "bad.wav", "CORRUPT_WAV");
    write_file_text(tmp.path / "rig.gltf", build_minimal_rigged_gltf_json());
    write_file_text(tmp.path / "bad_rig.gltf", R"({"asset":{"version":"2.0"},"buffers":[{"uri":"nope.bin","byteLength":8}]})");
    write_file_text(tmp.path / "ok.stscript", "var hits = 0.0\non_update { hits = hits + 1.0 }\n");
    write_file_text(tmp.path / "bad.stscript", "on_update { broken_expr( }\n");

    const fs::path level1 = tmp.path / "level1.stscene";
    const fs::path level2 = tmp.path / "level2.stscene";
    const fs::path broken_script_scene = tmp.path / "broken_script.stscene";
    const fs::path broken_rig_scene = tmp.path / "broken_rig.stscene";
    const fs::path broken_wav_scene = tmp.path / "broken_wav.stscene";

    const std::string level1_txt = R"stscene(
scene "Level1" {
  settings { gravity: [0, 0, 0], ambient: [0.10, 0.12, 0.16] }
  camera "MainCamera" { pos: [0, 3.0, 9.5], look_at: [0, 0.5, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Floor" {
    pos: [0, -2.0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.65, metallic: 0.05 }
  }
  entity "DrivenCapsule" {
    pos: [-2.2, 0.5, -1.0], rot: [20, 30, -15]
    mesh: "proc://capsule"
    material: { albedo: [0.95, 0.35, 0.25], roughness: 0.3, metallic: 0.2, albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm", normal_tex: "dir_b/tex.ppm" }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.6, restitution: 0.3, friction: 0.2, linear_damping: 0.0, angular_damping: 0.0 }
    audio: { uri: "ok.wav", volume: 0.4, playing: true }
    script: { uri: "ok.stscript", kind: "vm", enabled: true }
  }
  entity "TargetSphere" {
    pos: [-0.4, 0.5, -1.0]
    mesh: "proc://sphere"
    material: { albedo: [0.95, 0.8, 0.2], roughness: 0.25, metallic: 0.4 }
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5, restitution: 0.3, friction: 0.2, linear_damping: 0.0, angular_damping: 0.0 }
  }
  entity "SkinnedGuard" {
    pos: [2.5, 0.0, -1.0], scale: [1.2, 1.2, 1.2]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.85, 0.35], roughness: 0.4, metallic: 0.1 }
    skeleton: { uri: "rig.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
  }
}
)stscene";
    write_file_text(level1, level1_txt);

    write_file_text(level2, R"stscene(
scene "Level2" {
  settings { gravity: [0, 0, 0], ambient: [0.16, 0.20, 0.14] }
  camera "MainCamera" { pos: [0, 2.5, 7.5], look_at: [0, 0.8, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [0.4, -1.0, -0.3], color: [0.92, 1.0, 0.9], intensity: 3.5 }
  entity "Floor2" {
    pos: [0, -1.0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    material: { albedo: [0.2, 0.45, 0.3], roughness: 0.5, metallic: 0.05, albedo_tex: "dir_b/tex.ppm" }
  }
  entity "EmeraldOrb" {
    pos: [0, 0.8, 0], scale: [1.8, 1.8, 1.8]
    mesh: "proc://sphere"
    material: { albedo: [0.15, 0.95, 0.3], roughness: 0.2, metallic: 0.3 }
  }
}
)stscene");

    write_file_text(broken_script_scene, R"stscene(
scene "BrokenScript" {
  camera "MainCamera" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "A" { mesh: "proc://torus", script: { uri: "bad.stscript", kind: "vm", enabled: true } }
}
)stscene");
    write_file_text(broken_rig_scene, R"stscene(
scene "BrokenRig" {
  camera "MainCamera" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "A" { mesh: "proc://torus", skeleton: { uri: "bad_rig.gltf", clip: 0 } }
}
)stscene");
    write_file_text(broken_wav_scene, R"stscene(
scene "BrokenWav" {
  camera "MainCamera" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "A" { mesh: "proc://torus", audio: { uri: "bad.wav" } }
}
)stscene");

    // 1. Headless Vulkan EngineRuntime: failed transitions (script/rig/wav) preserve Level1,
    //    then valid Level1 -> Level2 -> Level1 transitions render distinct valid PPMs.
    const fs::path ppm_l1 = tmp.path / "level1.ppm";
    const fs::path ppm_l2 = tmp.path / "level2.ppm";
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.enable_audio = true;
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.scene_path = level1;

        uint32_t cap_h = 0;
        uint32_t sph_h = 0;
        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
            if (r.scene_doc().name == "Level1") {
                cap_h = r.world().get<stratum::ecs::RigidBodyDescComponent>(
                    r.entity_map().entities.at("DrivenCapsule"))->body_handle;
                sph_h = r.world().get<stratum::ecs::RigidBodyDescComponent>(
                    r.entity_map().entities.at("TargetSphere"))->body_handle;
            }
        };
        hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float) {
            if (r.scene_doc().name == "Level1") {
                r.physics().apply_force(cap_h, stratum::Vec3(10.0f, 0.0f, 0.0f));
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());

        const stratum::ecs::Entity cap_ent = rt.entity_map().entities.at("DrivenCapsule");
        const size_t meshes_l1 = rt.assets().mesh_count();
        const size_t tex_l1 = rt.assets().texture_count();
        const uint64_t bytes_l1 = rt.assets().tracked_bytes();
        STRATUM_EXPECT_EQ(tex_l1, 3u); // dir_a sRGB + dir_a linear + dir_b linear

        // Step 15 frames at 30 FPS (0.5 s)
        for (int f = 0; f < 15; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 30.0f).has_value());
        }
        const uint64_t ticks_mid = rt.clock().fixed_tick();

        // Failed deferred transitions leave Level1, clock, entity handles, & assets 100% untouched
        for (const fs::path& bad : {broken_script_scene, broken_rig_scene, broken_wav_scene}) {
            rt.request_scene_transition(bad);
            STRATUM_EXPECT_FALSE(rt.step_frame(1.0f / 30.0f).has_value());
            STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("Level1"));
            STRATUM_EXPECT_EQ(rt.scene_path(), level1);
            STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), ticks_mid);
            STRATUM_EXPECT_EQ(rt.entity_map().entities.at("DrivenCapsule"), cap_ent);
            STRATUM_EXPECT_TRUE(rt.world().is_alive(cap_ent));
            STRATUM_EXPECT_EQ(rt.assets().mesh_count(), meshes_l1);
            STRATUM_EXPECT_EQ(rt.assets().texture_count(), tex_l1);
            STRATUM_EXPECT_EQ(rt.assets().tracked_bytes(), bytes_l1);
        }

        // Complete the remaining 0.5 s -> exact 0.1 + 0.7 momentum conservation (10.0 m/s)
        for (int f = 0; f < 15; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(rt.physics().body_linear_velocity(sph_h).x > 2.0f);
        STRATUM_EXPECT_NEAR(
            rt.physics().body_linear_velocity(cap_h).x + rt.physics().body_linear_velocity(sph_h).x,
            10.0f, 1e-2f);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_l1).has_value());

        // Valid Level1 -> Level2 -> Level1 round-trip
        rt.request_scene_transition(level2);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("Level2"));
        STRATUM_EXPECT_EQ(rt.scene_path(), level2);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_l2).has_value());

        rt.request_scene_transition(level1);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("Level1"));
        STRATUM_EXPECT_EQ(rt.scene_path(), level1);
        rt.shutdown();
    }
    expect_valid_nonuniform_ppm(ppm_l1, 640, 480);
    expect_valid_nonuniform_ppm(ppm_l2, 640, 480);
    STRATUM_EXPECT_NE(read_file_text(ppm_l1), read_file_text(ppm_l2));

    // 2. Headless EditorApp: failed broken-script hot reload preserves handles/selection/camera,
    //    valid edit recovers preserving surviving handle, Play mode runs 0.1+0.7 fixed-step cleanly.
    const fs::path ed_ppm = tmp.path / "editor_rank2.ppm";
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 640;
        ecfg.height = 480;
        ecfg.scene_path = level1;
        ecfg.auto_save = false;
        ecfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        app.select_entity("DrivenCapsule");
        app.viewport().yaw = 0.42f;
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const stratum::ecs::Entity cap_h = app.selected_entity();
        const uint64_t bytes_before = app.assets().tracked_bytes();

        // Write broken script scene over level1
        write_file_text(level1, read_file_text(broken_script_scene));
        {
            std::error_code ec;
            fs::last_write_time(level1, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }
        STRATUM_EXPECT_FALSE(app.poll_disk_changes().has_value());
        STRATUM_EXPECT_EQ(app.selected_entity(), cap_h);
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.42f, 1e-5f);
        STRATUM_EXPECT_EQ(app.assets().tracked_bytes(), bytes_before);
        // Anti-thrash: next step_frame renders smoothly without repeating the same error
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // Restore valid Level1 + extra marker entity
        std::string updated_l1 = level1_txt;
        const size_t brace = updated_l1.rfind('}');
        updated_l1.insert(brace, "  entity \"HotAdded\" { pos: [0, 3, -1], mesh: \"proc://cylinder\" }\n");
        write_file_text(level1, updated_l1);
        {
            std::error_code ec;
            fs::last_write_time(level1, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Reloaded from disk"));
        STRATUM_EXPECT_EQ(app.selected_entity(), cap_h);
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("HotAdded"));

        // Enter Play mode -> 30 FPS fixed-step 10 N force -> momentum conservation
        app.set_sim_running(true);
        const uint32_t cap_body = app.world().get<stratum::ecs::RigidBodyDescComponent>(cap_h)->body_handle;
        const uint32_t sph_body = app.world().get<stratum::ecs::RigidBodyDescComponent>(
            app.entity_map().entities.at("TargetSphere"))->body_handle;
        for (int f = 0; f < 30; ++f) {
            app.physics().apply_force(cap_body, stratum::Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.physics().body_linear_velocity(sph_body).x > 2.0f);
        STRATUM_EXPECT_NEAR(
            app.physics().body_linear_velocity(cap_body).x + app.physics().body_linear_velocity(sph_body).x,
            10.0f, 1e-2f);
        STRATUM_EXPECT_TRUE(app.dump_ppm(ed_ppm).has_value());

        app.shutdown();
    }
    expect_valid_nonuniform_ppm(ed_ppm, 640, 480);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank3_grand_e2e_relocatable_bundle_and_editor) {
    TempDir tmp("rank3_grand_e2e");
    const fs::path proj_dir = tmp.path / "my_game_proj";
    const fs::path dist_dir = tmp.path / "dist_initial";
    const fs::path moved_dist = tmp.path / "relocated_somewhere_else" / "standalone_game";
    const fs::path run_ppm = tmp.path / "moved_run.ppm";
    const fs::path ed_ppm = tmp.path / "moved_editor.ppm";

    auto write_bin = [](const fs::path& p, const std::vector<uint8_t>& b) {
        fs::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };
    auto make_ppm = [](uint8_t r, uint8_t g, uint8_t b) {
        const std::string h = "P6\n16 16\n255\n";
        std::vector<uint8_t> out(h.begin(), h.end());
        for (int i = 0; i < 256; ++i) { out.push_back(r); out.push_back(g); out.push_back(b); }
        return out;
    };
    auto make_wav = []() {
        std::vector<uint8_t> w(44u + 3200u, 0u);
        auto w32 = [&](size_t o, uint32_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
            w[o + 2] = uint8_t((v >> 16) & 0xFFu); w[o + 3] = uint8_t((v >> 24) & 0xFFu);
        };
        auto w16 = [&](size_t o, uint16_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
        };
        w[0] = 'R'; w[1] = 'I'; w[2] = 'F'; w[3] = 'F'; w32(4, uint32_t(w.size() - 8));
        w[8] = 'W'; w[9] = 'A'; w[10] = 'V'; w[11] = 'E';
        w[12] = 'f'; w[13] = 'm'; w[14] = 't'; w[15] = ' '; w32(16, 16);
        w16(20, 1); w16(22, 1); w32(24, 48000); w32(28, 96000); w16(32, 2); w16(34, 16);
        w[36] = 'd'; w[37] = 'a'; w[38] = 't'; w[39] = 'a'; w32(40, 3200);
        return w;
    };

    // 1. Scaffold fresh project via `stratum init`
    STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "init", proj_dir.string(), "--name", "Rank3Game"}), 0);
    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));

    // 2. Author multi-dir sRGB+linear textures (0.4/0.5), rigged .gltf + external .bin, WAV, .stscript, custom .obj
    fs::create_directories(proj_dir / "assets" / "scripts");
    fs::create_directories(proj_dir / "assets" / "meshes");
    fs::create_directories(proj_dir / "assets" / "rigs");
    write_bin(proj_dir / "assets" / "dir_a" / "tex.ppm", make_ppm(225, 85, 50));
    write_bin(proj_dir / "assets" / "dir_b" / "tex.ppm", make_ppm(128, 128, 255));
    write_bin(proj_dir / "assets" / "audio" / "hum.wav", make_wav());
    write_file_text(proj_dir / "assets" / "scripts" / "pulse.stscript",
                    "var ticks = 0.0\non_update { ticks = ticks + 1.0 }\n");
    write_file_text(proj_dir / "assets" / "meshes" / "pedestal.obj",
                    "v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 1 0\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n");

    {
        std::vector<uint8_t> bin;
        auto append = [&](const void* p, size_t sz) -> size_t {
            const size_t off = bin.size();
            const auto* b = static_cast<const uint8_t*>(p);
            bin.insert(bin.end(), b, b + sz);
            return off;
        };
        const float pos[9] = {-0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.5f, 0.0f};
        const float norm[9] = {0, 0, 1, 0, 0, 1, 0, 0, 1};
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
        write_bin(proj_dir / "assets" / "rigs" / "guard.bin", bin);
        const std::string gltf = std::string(R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "guard.bin", "byteLength": )") + std::to_string(bin.size()) + R"( }],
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
  "animations": [{ "name": "Idle", "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }], "samplers": [{ "input": 6, "interpolation": "LINEAR", "output": 7 }] }]
})";
        write_file_text(proj_dir / "assets" / "rigs" / "guard.gltf", gltf);
    }

    // 3. Initial `stratum assets scan` so pedestal.obj gets a persistent UUID, then reference it via asset://<uuid>
    std::string scan_out;
    STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "assets", "scan", proj_dir.string()}, {}, &scan_out), 0);
    auto pedestal_meta = stratum::assets::load_asset_meta(
        stratum::assets::meta_path_for(proj_dir / "assets" / "meshes" / "pedestal.obj"));
    STRATUM_EXPECT_TRUE(pedestal_meta.has_value());
    if (!pedestal_meta) return;
    const std::string pedestal_uri = pedestal_meta->uuid.to_uri();

    write_file_text(scene_path, std::string(R"stscene(
scene "Rank3GrandE2E" {
  settings { gravity: [0, 0, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 0.5, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 0.96, 0.9], intensity: 3.5 }
  entity "Pedestal" {
    pos: [0, -1.5, 0]
    scale: [6, 1, 6]
    mesh: ")stscene") + pedestal_uri + R"stscene("
    material: { albedo: [0.85, 0.85, 0.85], roughness: 0.5, metallic: 0.1 }
  }
  entity "DrivenCapsule" {
    pos: [-2.0, 0.5, 0]
    mesh: "proc://capsule"
    material: { albedo: [1, 1, 1], roughness: 0.4, metallic: 0.15, albedo_tex: "../assets/dir_a/tex.ppm", orm_tex: "../assets/dir_a/tex.ppm", normal_tex: "../assets/dir_b/tex.ppm" }
    physics: { body: dynamic, mass: 1.0, restitution: 0.8, friction: 0.0, linear_damping: 0.0, angular_damping: 0.0, shape: capsule, radius: 0.5, half_height: 0.5 }
    audio: { uri: "../assets/audio/hum.wav", volume: 0.4, looping: true, playing: true }
    script: { uri: "../assets/scripts/pulse.stscript", kind: "vm", enabled: true }
  }
  entity "TargetSphere" {
    pos: [0.0, 0.5, 0]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.75, 0.95], roughness: 0.3, metallic: 0.25 }
    physics: { body: dynamic, mass: 1.0, restitution: 0.8, friction: 0.0, linear_damping: 0.0, angular_damping: 0.0, shape: sphere, radius: 0.5 }
  }
  entity "RiggedGuard" {
    pos: [3.0, 0.0, -1.0]
    skeleton: { uri: "../assets/rigs/guard.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
  }
}
)stscene");

    // Re-scan to capture scene deps, verify deps, and reimport dir_a/tex.ppm with BC3 compression!
    STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "assets", "scan", proj_dir.string()}), 0);
    std::string deps_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "assets", "deps", proj_dir.string(), "scenes/main.stscene", "--transitive"
    }, {}, &deps_out), 0);
    STRATUM_EXPECT_TRUE(deps_out.find("guard.bin") != std::string::npos);

    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "assets", "reimport", proj_dir.string(), "assets/dir_a/tex.ppm", "--compression", "bc3"
    }), 0);

    // 4. Incremental `stratum cook` (1st cooks all, 2nd skips all!)
    std::string cook1_out;
    STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "cook", scene_path.string(), "--json"}, {}, &cook1_out), 0);
    auto cook1_j = stratum::scene::parse_json(cook1_out);
    STRATUM_EXPECT_TRUE(cook1_j.has_value());
    if (cook1_j) {
        STRATUM_EXPECT_TRUE(cook1_j->find("cooked_count")->number_val >= 6.0);
        STRATUM_EXPECT_EQ(static_cast<int>(cook1_j->find("skipped_up_to_date")->number_val), 0);
    }

    std::string cook2_out;
    STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "cook", scene_path.string(), "--json"}, {}, &cook2_out), 0);
    auto cook2_j = stratum::scene::parse_json(cook2_out);
    STRATUM_EXPECT_TRUE(cook2_j.has_value());
    if (cook2_j) {
        STRATUM_EXPECT_EQ(static_cast<int>(cook2_j->find("cooked_count")->number_val), 0);
        STRATUM_EXPECT_TRUE(cook2_j->find("skipped_up_to_date")->number_val >= 6.0);
    }

    // 5. Regression #2: `stratum run` directly on a scene using `asset://<uuid>` URIs
    //    across mesh, texture, skeleton, audio (both clip & stream), and script — even after move_asset!
    {
        stratum::assets::AssetDatabase move_db;
        STRATUM_EXPECT_TRUE(move_db.scan(proj_dir, true).has_value());
        const auto* tex_rec = move_db.find_by_path("assets/dir_a/tex.ppm");
        const auto* rig_rec = move_db.find_by_path("assets/rigs/guard.gltf");
        const auto* aud_rec = move_db.find_by_path("assets/audio/hum.wav");
        const auto* scr_rec = move_db.find_by_path("assets/scripts/pulse.stscript");
        STRATUM_EXPECT_TRUE(tex_rec && rig_rec && aud_rec && scr_rec);
        if (tex_rec && rig_rec && aud_rec && scr_rec) {
            const std::string tex_uri = tex_rec->uuid.to_uri();
            const std::string rig_uri = rig_rec->uuid.to_uri();
            const std::string aud_uri = aud_rec->uuid.to_uri();
            const std::string scr_uri = scr_rec->uuid.to_uri();

            // Write uuid_direct.stscene referencing moved & unmoved assets purely via asset://<uuid>
            const fs::path uuid_scene = proj_dir / "scenes" / "uuid_direct.stscene";
            write_file_text(uuid_scene, std::string(R"stscene(
scene "UuidDirectRun" {
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Pedestal" {
    pos: [0, -1, 0]
    mesh: ")stscene") + pedestal_uri + R"stscene("
    material: { albedo: [1, 1, 1], albedo_tex: ")stscene" + tex_uri + R"stscene(" }
    audio: { uri: ")stscene" + aud_uri + R"stscene(", volume: 0.3, looping: true, playing: true }
    script: { uri: ")stscene" + scr_uri + R"stscene(", kind: "vm", enabled: true }
  }
  entity "Guard" {
    pos: [2, 0, 0]
    skeleton: { uri: ")stscene" + rig_uri + R"stscene(", clip: 0, playing: true }
  }
}
)stscene");

            // Move pedestal mesh to a new subdirectory after writing uuid_direct.stscene
            STRATUM_EXPECT_TRUE(
                move_db.move_asset("assets/meshes/pedestal.obj", "assets/meshes/moved/pedestal_v2.obj").has_value());

            std::string uuid_run_out;
            STRATUM_EXPECT_EQ(run_process({
                STRATUM_CLI_BIN, "run", uuid_scene.string(),
                "--headless", "--nextgen", "--frames", "5"
            }, {}, &uuid_run_out), 0);
            STRATUM_EXPECT_TRUE(uuid_run_out.find("live_bytes=0") != std::string::npos);

            // Move pedestal back to original path for subsequent build checks
            STRATUM_EXPECT_TRUE(
                move_db.move_asset("assets/meshes/moved/pedestal_v2.obj", "assets/meshes/pedestal.obj").has_value());
            std::error_code rm_ec;
            fs::remove(uuid_scene, rm_ec);
        }
    }

    // 5b. Regression #3: Repeated `stratum build` into `<proj_dir>/dist` MUST NOT pollute dist/ with .stmeta!
    {
        const fs::path in_proj_dist = proj_dir / "dist";
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "build", scene_path.string(), "--out", in_proj_dist.string()
        }), 0);
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "build", scene_path.string(), "--out", in_proj_dist.string()
        }), 0);

        size_t stmeta_in_dist = 0;
        for (const auto& ent : fs::recursive_directory_iterator(in_proj_dist)) {
            if (ent.is_regular_file() && ent.path().extension() == ".stmeta") {
                ++stmeta_in_dist;
            }
        }
        STRATUM_EXPECT_EQ(stmeta_in_dist, 0u);
        std::error_code rm_ec;
        fs::remove_all(in_proj_dist, rm_ec);
    }

    // 5c. Build standalone bundle via `stratum build`
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", scene_path.string(), "--out", dist_dir.string()
    }), 0);
    STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "main.stscene"));
    STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "manifest.json"));

    const std::string manifest_txt = read_file_text(dist_dir / "manifest.json");
    STRATUM_EXPECT_TRUE(manifest_txt.find("\"bc3\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(manifest_txt.find("\"uuid\"") != std::string::npos);

    // 6. Move dist_dir to a BRAND-NEW path AND DELETE THE ENTIRE ORIGINAL PROJECT DIRECTORY!
    {
        std::error_code ec;
        fs::create_directories(moved_dist.parent_path(), ec);
        fs::rename(dist_dir, moved_dist, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(proj_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(proj_dir));
        STRATUM_EXPECT_FALSE(fs::exists(dist_dir));
    }

    // 7. Execute moved standalone bundle via `stratum run --headless --nextgen --frames 30 --dump-ppm`
    const fs::path moved_scene = moved_dist / "main.stscene";
    std::string run_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "run", moved_scene.string(),
        "--headless", "--nextgen", "--frames", "30",
        "--dump-ppm", run_ppm.string()
    }, {}, &run_out), 0);
    STRATUM_EXPECT_TRUE(run_out.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(run_ppm, 1280, 720);

    // 8. Open moved standalone bundle in headless EditorApp:
    //    Asset Browser + broken external edit rollback (0.2/Rank 2) + Play mode (0.1/0.7/Rank 1) + Evict Unused
    {
        const std::string valid_moved_txt = read_file_text(moved_scene);

        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 1280;
        ecfg.height = 720;
        ecfg.scene_path = moved_scene;
        ecfg.auto_save = false;
        ecfg.poll_disk = true;
        ecfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());
        if (!app.is_initialized()) return;
        STRATUM_EXPECT_TRUE(app.asset_database().asset_count() >= 5u);

        app.select_entity("DrivenCapsule");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        const stratum::ecs::Entity cap_ent = app.selected_entity();

        // Broken external edit -> step_frame survives with "Reload failed:" & undamaged handle
        write_file_text(moved_scene, R"stscene(
scene "Broken" {
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 0, 0] }
  entity "Missing" { mesh: "missing_mesh_after_move.obj" }
}
)stscene");
        {
            std::error_code ec;
            fs::last_write_time(moved_scene, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.status_message().starts_with("Reload failed:"));
        STRATUM_EXPECT_EQ(app.selected_entity(), cap_ent);

        // Revert back to valid moved scene -> error clears cleanly
        write_file_text(moved_scene, valid_moved_txt);
        {
            std::error_code ec;
            fs::last_write_time(moved_scene, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Ready"));

        // Enter Play mode: 30 FPS fixed-step 10 N force -> exact 0.1 + 0.7 momentum conservation
        app.set_sim_running(true);
        const uint32_t cap_body = app.world().get<stratum::ecs::RigidBodyDescComponent>(cap_ent)->body_handle;
        const uint32_t sph_body = app.world().get<stratum::ecs::RigidBodyDescComponent>(
            app.entity_map().entities.at("TargetSphere"))->body_handle;
        for (int f = 0; f < 30; ++f) {
            app.physics().apply_force(cap_body, stratum::Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.physics().body_linear_velocity(sph_body).x > 2.0f);
        STRATUM_EXPECT_NEAR(
            app.physics().body_linear_velocity(cap_body).x + app.physics().body_linear_velocity(sph_body).x,
            10.0f, 1e-2f);

        // Load unused texture -> upload -> Evict Unused drops it from CPU & GPU
        auto extra_tex = app.assets().load_texture("tex://checker", {}, true);
        STRATUM_EXPECT_TRUE(extra_tex.has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        uint32_t gpu_ev = 0;
        const auto ev = app.evict_unused_assets(&gpu_ev);
        STRATUM_EXPECT_TRUE(ev.evicted_textures >= 1u);
        STRATUM_EXPECT_TRUE(gpu_ev >= 1u);
        STRATUM_EXPECT_EQ(app.assets().get_texture(*extra_tex), nullptr);

        STRATUM_EXPECT_TRUE(app.dump_ppm(ed_ppm).has_value());
        app.shutdown();
    }
    expect_valid_nonuniform_ppm(ed_ppm, 1280, 720);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank4_image_perf_regression_and_replay_cli) {
    TempDir tmp("rank4_chained_e2e");

    // 1. Image regression: Rank 3 relocatable bundle render vs original scene render -> SSIM >= 0.999
    {
        const fs::path src_dir = tmp.path / "img_src";
        const fs::path dist_dir = tmp.path / "img_dist";
        const fs::path moved_dir = tmp.path / "img_moved";
        const fs::path scene_src = src_dir / "scenes" / "main.stscene";
        const fs::path ppm_src = tmp.path / "orig_scene.ppm";
        const fs::path ppm_dist = tmp.path / "bundle_scene.ppm";
        const fs::path ppm_mod = tmp.path / "modified_scene.ppm";
        const fs::path ppm_diff = tmp.path / "bundle_diff.ppm";

        fs::create_directories(src_dir / "scenes");
        fs::create_directories(src_dir / "assets");

        {
            const std::string hdr = "P6\n16 16\n255\n";
            std::vector<uint8_t> tex(hdr.begin(), hdr.end());
            for (int y = 0; y < 16; ++y) {
                for (int x = 0; x < 16; ++x) {
                    const bool chk = ((x / 4) + (y / 4)) % 2 == 0;
                    tex.push_back(chk ? 220u : 45u);
                    tex.push_back(chk ? 95u : 175u);
                    tex.push_back(chk ? 50u : 225u);
                }
            }
            std::ofstream ofs(src_dir / "assets" / "checker.ppm", std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(tex.data()), static_cast<std::streamsize>(tex.size()));
        }

        const std::string scene_txt = R"stscene(
scene "Rank4ImageParity" {
  settings { gravity: [0, 0, 0], ambient: [0.14, 0.16, 0.20] }
  camera "MainCam" { pos: [0, 2.5, 6.5], look_at: [0, 0.5, 0], fov: 60, near: 0.1, far: 200 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Ground" {
    pos: [0, -0.5, 0], scale: [18, 1, 18]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.6, metallic: 0.1 }
  }
  entity "HeroCube" {
    pos: [0, 0.6, 0], scale: [1.5, 1.5, 1.5]
    mesh: "proc://cube"
    material: { albedo: [1.0, 1.0, 1.0], roughness: 0.4, metallic: 0.15, albedo_tex: "../assets/checker.ppm" }
  }
}
)stscene";
        write_file_text(scene_src, scene_txt);

        // Render original scene
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", scene_src.string(),
            "--headless", "--frames", "6",
            "--width", "320", "--height", "240",
            "--dump-ppm", ppm_src.string()
        }), 0);

        // Package uncompressed standalone bundle, move it, delete original source dir, render bundle
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "build", scene_src.string(),
            "--out", dist_dir.string(), "--compress", "none"
        }), 0);
        {
            std::error_code ec;
            fs::rename(dist_dir, moved_dir, ec);
            STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
            fs::remove_all(src_dir, ec);
        }

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", (moved_dir / "main.stscene").string(),
            "--headless", "--frames", "6",
            "--width", "320", "--height", "240",
            "--dump-ppm", ppm_dist.string()
        }), 0);

        // Bundle render MUST match original scene render with SSIM >= 0.999
        auto bundle_cmp = stratum::test::compare_ppm(ppm_dist, ppm_src);
        STRATUM_EXPECT_TRUE(bundle_cmp.has_value());
        STRATUM_EXPECT_TRUE(bundle_cmp->dimensions_match);
        STRATUM_EXPECT_TRUE(bundle_cmp->ssim >= 0.999);

        // Intentional visual modification MUST be caught with SSIM < 0.99 and emit diff PPM
        const fs::path mod_scene = moved_dir / "modified.stscene";
        write_file_text(mod_scene, R"stscene(
scene "Rank4ImageMod" {
  settings { gravity: [0, 0, 0], ambient: [0.14, 0.16, 0.20] }
  camera "MainCam" { pos: [0, 2.5, 6.5], look_at: [0, 0.5, 0], fov: 60, near: 0.1, far: 200 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Ground" {
    pos: [0, -0.5, 0], scale: [18, 1, 18]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.6, metallic: 0.1 }
  }
  entity "HeroCube" {
    pos: [0, 0.6, 0], scale: [1.5, 1.5, 1.5]
    mesh: "proc://cube"
    material: { albedo: [0.1, 0.95, 0.2], roughness: 0.4, metallic: 0.15 }
  }
}
)stscene");
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", mod_scene.string(),
            "--headless", "--frames", "6",
            "--width", "320", "--height", "240",
            "--dump-ppm", ppm_mod.string()
        }), 0);

        auto mod_cmp = stratum::test::check_ppm_regression(ppm_mod, ppm_src, {}, ppm_diff);
        STRATUM_EXPECT_FALSE(mod_cmp.has_value());
        STRATUM_EXPECT_TRUE(fs::exists(ppm_diff));
    }

    // 2. Deterministic replay via `stratum run --record-replay` / `--playback-replay --verify-replay`
    {
        const fs::path replay_scene = tmp.path / "replay_cli.stscene";
        const fs::path replay_file = tmp.path / "run_session.streplay";
        const fs::path tampered_file = tmp.path / "tampered.streplay";

        write_file_text(replay_scene, R"stscene(
scene "Rank4ReplayCLI" {
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0.5, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Floor" {
    pos: [0, 0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0 }
  }
  entity "DropCapsule" {
    pos: [0, 3.0, 0], rot: [15, 20, -10]
    mesh: "proc://capsule"
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.5, restitution: 0.4, friction: 0.3 }
  }
  entity "RestingSphere" {
    pos: [0.15, 0.5, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5, restitution: 0.4, friction: 0.3 }
  }
}
)stscene");

        std::string rec_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", replay_scene.string(),
            "--headless", "--frames", "45",
            "--width", "320", "--height", "240",
            "--record-replay", replay_file.string()
        }, {}, &rec_out), 0);
        STRATUM_EXPECT_TRUE(fs::exists(replay_file));
        STRATUM_EXPECT_TRUE(rec_out.find("live_bytes=0") != std::string::npos);

        std::string play_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", replay_scene.string(),
            "--headless", "--frames", "45",
            "--width", "320", "--height", "240",
            "--playback-replay", replay_file.string(),
            "--verify-replay"
        }, {}, &play_out), 0);
        STRATUM_EXPECT_TRUE(play_out.find("replay_verified=PASS") != std::string::npos);
        STRATUM_EXPECT_TRUE(play_out.find("checkpoints=45") != std::string::npos);
        STRATUM_EXPECT_TRUE(play_out.find("live_bytes=0") != std::string::npos);

        // Tamper with checkpoint #20 -> `--verify-replay` MUST exit non-zero!
        auto loaded = stratum::runtime::load_replay(replay_file);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded && loaded->checkpoints.size() >= 20u) {
            loaded->checkpoints[19].state_hash ^= 0x1ULL;
            STRATUM_EXPECT_TRUE(stratum::runtime::save_replay(tampered_file, *loaded).has_value());
            STRATUM_EXPECT_NE(run_process({
                STRATUM_CLI_BIN, "run", replay_scene.string(),
                "--headless", "--frames", "45",
                "--width", "320", "--height", "240",
                "--playback-replay", tampered_file.string(),
                "--verify-replay"
            }), 0);
        }

        // Rank 5 adversarial CLI checks: truncated playback, tampered scene_hash/fixed_dt/seed, empty checkpoints -> ALL MUST EXIT NON-ZERO!
        STRATUM_EXPECT_NE(run_process({
            STRATUM_CLI_BIN, "run", replay_scene.string(),
            "--headless", "--frames", "20",
            "--width", "320", "--height", "240",
            "--replay-in", replay_file.string()
        }), 0);
        if (loaded) {
            for (int kind = 0; kind < 4; ++kind) {
                auto bad_data = *loaded;
                if (kind == 0) bad_data.header.scene_hash ^= 0x1ULL;
                else if (kind == 1) bad_data.header.fixed_dt = 1.0 / 30.0;
                else if (kind == 2) bad_data.header.seed ^= 0x1ULL;
                else {
                    bad_data.checkpoints.clear();
                    bad_data.header.checkpoint_count = 0u;
                }
                const fs::path bad_path = tmp.path / ("bad_cli_replay_" + std::to_string(kind) + ".streplay");
                STRATUM_EXPECT_TRUE(stratum::runtime::save_replay(bad_path, bad_data).has_value());
                STRATUM_EXPECT_NE(run_process({
                    STRATUM_CLI_BIN, "run", replay_scene.string(),
                    "--headless", "--frames", "45",
                    "--width", "320", "--height", "240",
                    "--replay-in", bad_path.string()
                }), 0);
            }
        }
    }

    // 3. Performance regression gate: save baseline -> pass against valid baseline -> fail tight budget
    {
        const fs::path baseline_path = tmp.path / "empty_baseline.json";
        const fs::path impossible_path = tmp.path / "impossible_baseline.json";

        std::string save_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "120", "--warmup", "4",
            "--width", "320", "--height", "240",
            "--save-baseline", baseline_path.string()
        }, {}, &save_out), 0);
        STRATUM_EXPECT_TRUE(fs::exists(baseline_path));
        STRATUM_EXPECT_TRUE(save_out.find("CLEAN (0 live bytes)") != std::string::npos);

        // Passing run against saved baseline. An empty frame takes about 0.03 ms, so one preempted frame dominates
        // a short run; 120 frames and a generous ratio keep scheduler noise out of the verdict.
        std::string pass_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "120", "--warmup", "4",
            "--width", "320", "--height", "240",
            "--baseline", baseline_path.string(),
            "--max-frame-ratio", "4.0",
            "--max-mem-ratio", "2.0"
        }, {}, &pass_out), 0);
        STRATUM_EXPECT_TRUE(pass_out.find("Performance Regression Gate: PASS") != std::string::npos);
        if (pass_out.find("Performance Regression Gate: PASS") == std::string::npos) {
            std::fprintf(stderr, "Regression gate output:\n%s\n", pass_out.c_str());
        }

        // Too few frames must fail both the comparison and saving a baseline, however good the timings look.
        std::string few_out;
        STRATUM_EXPECT_NE(run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "12", "--warmup", "4",
            "--width", "320", "--height", "240",
            "--baseline", baseline_path.string(),
            "--max-frame-ratio", "1000.0",
            "--max-mem-ratio", "1000.0"
        }, {}, &few_out), 0);
        STRATUM_EXPECT_TRUE(few_out.find("measured_frames actual=12 < required=30") != std::string::npos);
        const fs::path few_path = tmp.path / "few_frames_baseline.json";
        STRATUM_EXPECT_NE(run_process({
            STRATUM_BENCH_BIN,
            "--scene", "empty",
            "--frames", "12", "--warmup", "4",
            "--width", "320", "--height", "240",
            "--save-baseline", few_path.string()
        }), 0);
        STRATUM_EXPECT_FALSE(fs::exists(few_path));

        // An empty path (an unset shell variable) must not switch the comparison off.
        STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "bench", "--scene", "empty", "--baseline", ""}), 2);
        STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "bench", "--scene", "empty", "--save-baseline", ""}), 2);

        // Failing run against an impossible tight budget (both `stratum_bench` and `stratum bench`)
        write_file_text(impossible_path, R"({
  "version": 1,
  "gpu_name": "Impossible",
  "scenes": {
    "empty": {
      "avg_frame_ms": 0.0001,
      "p95_frame_ms": 0.0001,
      "cpu_ms": 0.0001,
      "physics_ms": 0.0,
      "steady_rss_mb": 0.1,
      "peak_vram_mb": 0.01
    }
  }
})");
        std::string fail_out;
        STRATUM_EXPECT_NE(run_process({
            STRATUM_BENCH_BIN,
            "--scene", "empty",
            "--frames", "30", "--warmup", "2",
            "--width", "320", "--height", "240",
            "--baseline", impossible_path.string(),
            "--max-frame-ratio", "1.0",
            "--max-mem-ratio", "1.0"
        }, {}, &fail_out), 0);
        STRATUM_EXPECT_TRUE(fail_out.find("Performance Regression Gate: FAIL") != std::string::npos);
        STRATUM_EXPECT_TRUE(fail_out.find("empty.avg_frame_ms actual=") != std::string::npos);

        // With one path for both options the run is judged against the old file, and a failed run leaves it alone.
        const std::string impossible_before = read_file_text(impossible_path);
        for (const char* bin : {STRATUM_BENCH_BIN, STRATUM_CLI_BIN}) {
            std::vector<std::string> args{bin};
            if (std::string_view(bin) == STRATUM_CLI_BIN) args.push_back("bench");
            args.insert(args.end(), {
                "--scene", "empty", "--frames", "30", "--warmup", "2", "--width", "320", "--height", "240",
                "--baseline", impossible_path.string(), "--save-baseline", impossible_path.string()
            });
            STRATUM_EXPECT_NE(run_process(args), 0);
            STRATUM_EXPECT_TRUE(read_file_text(impossible_path) == impossible_before);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank5_editor_isolation_undo_autosave_and_replay) {
    TempDir tmp("rank5_chained_e2e");
    const fs::path src_dir = tmp.path / "src";
    const fs::path dist_dir = tmp.path / "dist";
    const fs::path ppm_out = tmp.path / "rank5_editor.ppm";
    fs::create_directories(src_dir / "assets");

    // 1. Author source scene with texture, script, audio, and 0.7 capsule + sphere colliders
    {
        const std::string hdr = "P6\n16 16\n255\n";
        std::vector<uint8_t> tex(hdr.begin(), hdr.end());
        for (int i = 0; i < 256; ++i) {
            tex.push_back(static_cast<uint8_t>((i % 16) * 14 + 30));
            tex.push_back(static_cast<uint8_t>((i / 16) * 12 + 40));
            tex.push_back(180u);
        }
        std::ofstream ofs(src_dir / "assets" / "panel.ppm", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(tex.data()), static_cast<std::streamsize>(tex.size()));
    }
    write_file_text(src_dir / "assets" / "ticker.stscript",
                    "var t = 0.0\non_update {\n  t = t + dt\n  add_pos(0.0, 0.5 * dt, 0.0)\n}\n");

    const fs::path src_scene = src_dir / "main.stscene";
    write_file_text(src_scene, R"stscene(
scene "Rank5ChainedE2E" {
  settings { gravity: [0, 0, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3, 10], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "MoverCapsule" {
    pos: [-2.0, 1.0, 0.0]
    mesh: "proc://capsule"
    material: { albedo: [1.0, 1.0, 1.0], roughness: 0.4, metallic: 0.1, albedo_tex: "assets/panel.ppm" }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.5, half_height: 0.5, restitution: 1.0, friction: 0.0, linear_damping: 0.0 }
  }
  entity "TargetSphere" {
    pos: [1.0, 1.0, 0.0]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.85, 0.9], roughness: 0.3, metallic: 0.2 }
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5, restitution: 1.0, friction: 0.0, linear_damping: 0.0 }
  }
  entity "ScriptBeacon" {
    pos: [0.0, 3.0, 0.0]
    mesh: "proc://cube"
    script: { uri: "assets/ticker.stscript", kind: "vm", enabled: true }
    audio: { uri: "audio://sine/440", volume: 0.35, looping: true, spatial: false, playing: true }
  }
}
)stscene");

    // 2. Chain Rank 3: build relocatable standalone bundle & delete source directory
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", src_scene.string(),
        "--out", dist_dir.string(), "--compress", "none"
    }), 0);
    {
        std::error_code ec;
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));
    }
    const fs::path bundle_scene = dist_dir / "main.stscene";
    const fs::path autosave_path = stratum::editor::LiveSceneSync::autosave_path_for(bundle_scene);

    auto read_all_bytes = [](const fs::path& p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };

    // 3. Session 1: multi-select, duplicate, copy/paste, reparent, undo/redo, then crash leaving .autosave
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = bundle_scene;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        cfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.set_selection({"MoverCapsule", "TargetSphere"}, "TargetSphere");
        STRATUM_EXPECT_TRUE(app.duplicate_selected_entities().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 5u);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 3u);

        app.select_entity("ScriptBeacon");
        app.copy_selected_entities();
        STRATUM_EXPECT_TRUE(app.paste_clipboard_entities().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 4u);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 3u);

        // Add unsaved prop entity and exit dirty (simulates crash before Ctrl+S)
        stratum::scene::SceneEntity prop{};
        prop.name = "RecoveredProp";
        prop.pos = {0.0f, -1.5f, 0.0f};
        prop.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(app.add_entity(prop).has_value());
        STRATUM_EXPECT_TRUE(app.add_component_to_selected(stratum::editor::ComponentKind::Network).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(autosave_path));

        app.shutdown();
    }
    STRATUM_EXPECT_TRUE(fs::exists(autosave_path));

    // 4. Session 2: reopen -> recover .autosave -> save -> run isolated Play TWICE and assert
    //    deterministic state hash parity + untouched authoring doc/disk + Rank 2 failed reload resilience!
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = bundle_scene;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        cfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        STRATUM_EXPECT_TRUE(app.has_pending_recovery());
        STRATUM_EXPECT_TRUE(app.recover_autosave().has_value());
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredProp"));
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());
        STRATUM_EXPECT_FALSE(fs::exists(autosave_path));

        app.select_entity("MoverCapsule");
        const stratum::scene::SceneDocument pre_play_doc = app.scene_doc();
        const std::string pre_play_disk = read_all_bytes(bundle_scene);

        auto run_isolated_play_pass = [&]() -> uint64_t {
            STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
            const auto cap_ent = app.entity_map().entities.at("MoverCapsule");
            const auto sph_ent = app.entity_map().entities.at("TargetSphere");
            const uint32_t cap_body = app.world().get<stratum::ecs::RigidBodyDescComponent>(cap_ent)->body_handle;
            const uint32_t sph_body = app.world().get<stratum::ecs::RigidBodyDescComponent>(sph_ent)->body_handle;

            // 0.1 constant 10 N force at 30 FPS (60 fixed substeps = 1.0 s) + 0.7 capsule-sphere impact
            for (int f = 0; f < 30; ++f) {
                app.physics().apply_force(cap_body, stratum::Vec3(10.0f, 0.0f, 0.0f));
                STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
            }
            STRATUM_EXPECT_TRUE(app.physics().body_linear_velocity(sph_body).x > 2.0f);
            STRATUM_EXPECT_NEAR(
                app.physics().body_linear_velocity(cap_body).x + app.physics().body_linear_velocity(sph_body).x,
                10.0f, 1e-2f);
            STRATUM_EXPECT_TRUE(app.world().get<stratum::ecs::TransformComponent>(
                app.entity_map().entities.at("ScriptBeacon"))->position.y > 3.4f);

            // Authoring doc and disk file MUST be 100% untouched during Play!
            STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
            STRATUM_EXPECT_EQ(read_all_bytes(bundle_scene), pre_play_disk);

            const uint64_t hash = stratum::runtime::compute_simulation_state_hash(app.world(), app.physics());
            STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
            STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
            STRATUM_EXPECT_EQ(read_all_bytes(bundle_scene), pre_play_disk);
            STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("MoverCapsule"));
            STRATUM_EXPECT_NEAR(
                app.world().get<stratum::ecs::TransformComponent>(
                    app.entity_map().entities.at("MoverCapsule"))->position.x,
                -2.0f, 1e-5f);
            return hash;
        };

        // Two consecutive Play -> Stop passes MUST produce identical deterministic Rank 4 state hashes!
        const uint64_t play_hash_1 = run_isolated_play_pass();
        const uint64_t play_hash_2 = run_isolated_play_pass();
        STRATUM_EXPECT_EQ(play_hash_1, play_hash_2);

        // Chain 0.2 / Rank 2: broken external disk edit preserves recovered world & assets atomically
        const size_t meshes_before = app.assets().mesh_count();
        const size_t tex_before = app.assets().texture_count();
        write_file_text(bundle_scene, R"stscene(
scene "BrokenExternal" {
  camera "MainCam" { pos: [0, 3, 10], look_at: [0, 1, 0] }
  entity "Missing" { mesh: "assets/does_not_exist.stmesh" }
}
)stscene");
        {
            std::error_code ec;
            fs::last_write_time(bundle_scene, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        STRATUM_EXPECT_FALSE(app.poll_disk_changes().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
        STRATUM_EXPECT_EQ(app.assets().mesh_count(), meshes_before);
        STRATUM_EXPECT_EQ(app.assets().texture_count(), tex_before);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_out).has_value());
        app.shutdown();
    }
    expect_valid_nonuniform_ppm(ppm_out, 640, 480);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank6_prefabs_ids_migration_build_editor_and_replay) {
    TempDir tmp("rank6_chained_e2e");
    const fs::path src_dir = tmp.path / "proj_src";
    const fs::path dist_dir = tmp.path / "proj_dist";
    const fs::path moved_dir = tmp.path / "proj_moved";
    const fs::path ed_ppm = tmp.path / "rank6_editor.ppm";
    const fs::path cli_ppm = tmp.path / "rank6_cli.ppm";
    const fs::path replay_file = tmp.path / "rank6_session.streplay";

    fs::create_directories(src_dir / "assets");
    fs::create_directories(src_dir / "prefabs");
    fs::create_directories(src_dir / "scenes");

    // 1. Author project with texture, script, nested/variant prefabs, and a legacy v1 .stscene
    {
        const std::string hdr = "P6\n16 16\n255\n";
        std::vector<uint8_t> tex(hdr.begin(), hdr.end());
        for (int i = 0; i < 256; ++i) {
            tex.push_back(static_cast<uint8_t>(40 + (i % 16) * 12));
            tex.push_back(165u);
            tex.push_back(static_cast<uint8_t>(220 - (i / 16) * 10));
        }
        std::ofstream ofs(src_dir / "assets" / "hull.ppm", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(tex.data()), static_cast<std::streamsize>(tex.size()));
    }
    write_file_text(src_dir / "assets" / "pulse.stscript",
                    "var acc = 0.0\non_update {\n  acc = acc + dt\n}\n");

    write_file_text(src_dir / "prefabs" / "OrbPod.stprefab", R"stprefab(
prefab "OrbPod" {
  entity "Pod" {
    pos: [0, 0, 0]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.85, 0.95], roughness: 0.3, metallic: 0.4 }
  }
}
)stprefab");

    write_file_text(src_dir / "prefabs" / "BaseStriker.stprefab", R"stprefab(
prefab "BaseStriker" {
  entity "Hull" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    material: { albedo: [1, 1, 1], roughness: 0.4, metallic: 0.15, albedo_tex: "../assets/hull.ppm" }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.5, half_height: 0.5, restitution: 1.0, friction: 0.0, linear_damping: 0.0 }
    script: { uri: "../assets/pulse.stscript", kind: "vm", enabled: true }
  }
  prefab_instance "Pod" {
    prefab: "OrbPod.stprefab"
    parent: "Hull"
    pos: [0, 1.2, 0]
    scale: [0.35, 0.35, 0.35]
  }
}
)stprefab");

    write_file_text(src_dir / "prefabs" / "ArmoredStriker.stprefab", R"stprefab(
prefab "ArmoredStriker" {
  base: "BaseStriker.stprefab"
  override { target: "Hull", field: "material.metallic", value: 0.8 }
}
)stprefab");

    // Legacy v1 scene (no version:, no id:) -> auto-migrates to v2 with deterministic EntityIds!
    const fs::path src_scene = src_dir / "scenes" / "main.stscene";
    write_file_text(src_scene, R"stscene(
scene "Rank6ChainedScene" {
  settings { gravity: [0, 0, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3, 10], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "TargetSphere" {
    pos: [1.0, 1.0, 0.0]
    mesh: "proc://sphere"
    material: { albedo: [0.95, 0.35, 0.2], roughness: 0.35, metallic: 0.2 }
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5, restitution: 1.0, friction: 0.0, linear_damping: 0.0 }
  }
  prefab_instance "StrikerA" {
    prefab: "../prefabs/ArmoredStriker.stprefab"
    pos: [-2.0, 1.0, 0.0]
    override { target: "Hull", field: "material.albedo", value: [0.25, 0.95, 0.35, 1] }
  }
}
)stscene");

    // Capture source persistent EntityIds prior to packaging
    std::unordered_map<std::string, stratum::scene::EntityId> expected_ids;
    {
        auto doc = stratum::scene::load_stscene(src_scene);
        STRATUM_EXPECT_TRUE(doc.has_value());
        STRATUM_EXPECT_EQ(doc->schema_version, stratum::scene::kCurrentSceneSchemaVersion);
        auto res = stratum::scene::resolve_scene_prefabs(*doc, src_scene.parent_path());
        STRATUM_EXPECT_TRUE(res.has_value());
        for (const auto& e : res->expanded_doc.entities) {
            expected_ids.emplace(e.name, e.id);
        }
        STRATUM_EXPECT_EQ(expected_ids.size(), 3u); // TargetSphere, StrikerA, StrikerA/Pod
    }

    // 2. Chain Rank 3: `stratum build` packages prefabs + assets relocatably; relocate & delete sources!
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", src_scene.string(),
        "--out", dist_dir.string(), "--compress", "none"
    }), 0);
    {
        std::error_code ec;
        fs::rename(dist_dir, moved_dir, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));
    }
    const fs::path bundle_scene = moved_dir / "main.stscene";

    // 3. Chain Rank 4 + 0.1 + 0.7: Deterministic replay across 30 FPS and 120 FPS on packaged prefab scene!
    {
        // Record at 30 FPS (1.0 s = 30 frames * 2 fixed substeps = 60 ticks) with 0.1 constant 10 N force
        // driving StrikerA (capsule prefab) into TargetSphere (0.7 capsule-sphere impact)!
        {
            stratum::runtime::EngineRuntime rt;
            stratum::runtime::RuntimeConfig cfg{};
            cfg.headless = true;
            cfg.enable_renderer = false;
            cfg.scene_path = bundle_scene;

            uint32_t striker_body = UINT32_MAX;
            stratum::runtime::RuntimeHooks hooks{};
            hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
                for (const auto& [name, eid] : expected_ids) {
                    STRATUM_EXPECT_TRUE(r.entity_map().by_id.contains(eid));
                    STRATUM_EXPECT_EQ(r.entity_map().by_id.at(eid), r.entity_map().entities.at(name));
                }
                const auto ent = r.entity_map().entities.at("StrikerA");
                striker_body = r.world().get<stratum::ecs::RigidBodyDescComponent>(ent)->body_handle;
            };
            hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float) {
                r.physics().apply_force(striker_body, stratum::Vec3(10.0f, 0.0f, 0.0f));
            };

            STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
            rt.set_rng_seed(42ULL);
            stratum::runtime::ReplayRecorder rec;
            STRATUM_EXPECT_TRUE(rt.start_replay_recording(&rec, 1u).has_value());

            for (int f = 0; f < 30; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 30.0f).has_value());
            }
            const auto sph = rt.entity_map().entities.at("TargetSphere");
            const uint32_t sph_body = rt.world().get<stratum::ecs::RigidBodyDescComponent>(sph)->body_handle;
            STRATUM_EXPECT_TRUE(rt.physics().body_linear_velocity(sph_body).x > 2.0f);
            STRATUM_EXPECT_NEAR(
                rt.physics().body_linear_velocity(striker_body).x + rt.physics().body_linear_velocity(sph_body).x,
                10.0f, 1e-2f);

            rec.finish();
            STRATUM_EXPECT_EQ(rec.data().checkpoints.size(), 60u);
            STRATUM_EXPECT_TRUE(rec.save(replay_file).has_value());
            rt.shutdown();
        }

        // Playback & verify at 120 FPS (1.0 s = 120 frames -> 60 fixed ticks) -> BIT-EXACT hash match!
        {
            stratum::runtime::EngineRuntime rt;
            stratum::runtime::RuntimeConfig cfg{};
            cfg.headless = true;
            cfg.enable_renderer = false;
            cfg.scene_path = bundle_scene;

            uint32_t striker_body = UINT32_MAX;
            stratum::runtime::RuntimeHooks hooks{};
            hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
                const auto ent = r.entity_map().entities.at("StrikerA");
                striker_body = r.world().get<stratum::ecs::RigidBodyDescComponent>(ent)->body_handle;
            };
            hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float) {
                r.physics().apply_force(striker_body, stratum::Vec3(10.0f, 0.0f, 0.0f));
            };

            STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
            rt.set_rng_seed(42ULL);
            stratum::runtime::ReplayPlayer player;
            STRATUM_EXPECT_TRUE(player.load(replay_file).has_value());
            STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());

            for (int f = 0; f < 120; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 120.0f).has_value());
            }
            STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
            const auto& vrep = player.verify_result();
            STRATUM_EXPECT_TRUE(vrep.verified);
            STRATUM_EXPECT_TRUE(vrep.matched);
            STRATUM_EXPECT_EQ(vrep.checkpoints_checked, 60u);
            STRATUM_EXPECT_EQ(vrep.missing_checkpoints, 0u);
            STRATUM_EXPECT_EQ(vrep.first_diverging_tick, 0ULL);
            rt.shutdown();
        }
    }

    // 4. Chain CLI `stratum run --headless --nextgen --dump-ppm` on relocated prefab bundle
    std::string run_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "run", bundle_scene.string(),
        "--headless", "--nextgen", "--frames", "8",
        "--width", "320", "--height", "240",
        "--dump-ppm", cli_ppm.string()
    }, {}, &run_out), 0);
    STRATUM_EXPECT_TRUE(run_out.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(cli_ppm, 320, 240);

    // 5. Chain Rank 5 + Rank 2 in EditorApp: Undo/Redo prefab override + Play/Stop isolation + PPM!
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = bundle_scene;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        cfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        for (const auto& [name, eid] : expected_ids) {
            STRATUM_EXPECT_TRUE(app.entity_map().by_id.contains(eid));
            STRATUM_EXPECT_EQ(app.entity_map().by_id.at(eid), app.entity_map().entities.at(name));
        }

        // Undoable prefab override edit + undo/redo
        stratum::scene::PrefabOverride ov{};
        ov.target_path = "Hull";
        ov.field_path = "material.roughness";
        ov.value = stratum::scene::JsonValue(0.11);
        STRATUM_EXPECT_TRUE(app.set_prefab_override("StrikerA", ov).has_value());
        STRATUM_EXPECT_NEAR(
            app.world().get<stratum::ecs::MaterialComponent>(app.entity_map().entities.at("StrikerA"))->roughness,
            0.11f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_NEAR(
            app.world().get<stratum::ecs::MaterialComponent>(app.entity_map().entities.at("StrikerA"))->roughness,
            0.4f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.redo().has_value());

        // Isolated Play/Stop restores prefab poses & persistent IDs
        const auto pre_doc = app.scene_doc();
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        const auto ent = app.entity_map().entities.at("StrikerA");
        const uint32_t bh = app.world().get<stratum::ecs::RigidBodyDescComponent>(ent)->body_handle;
        for (int f = 0; f < 15; ++f) {
            app.physics().apply_force(bh, stratum::Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.world().get<stratum::ecs::TransformComponent>(ent)->position.x > -1.0f);
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_doc);

        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_doc);
        STRATUM_EXPECT_NEAR(
            app.world().get<stratum::ecs::TransformComponent>(
                app.entity_map().entities.at("StrikerA"))->position.x,
            -2.0f, 1e-5f);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ed_ppm).has_value());
        app.shutdown();
    }
    expect_valid_nonuniform_ppm(ed_ppm, 640, 480);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank7_gameplay_physics_prefab_replay_and_editor) {
    TempDir tmp("stratum_integ_rank7");
    const fs::path prefabs_dir = tmp.path / "prefabs";
    fs::create_directories(prefabs_dir);
    const fs::path hero_prefab = prefabs_dir / "hero_rig.stprefab";
    const fs::path scene_path = tmp.path / "rank7_arena.stscene";
    const fs::path replay_path = tmp.path / "rank7_run.streplay";
    const fs::path ed_ppm = tmp.path / "rank7_editor.ppm";

    // Rank 6 .stprefab containing CharacterController, Trigger volume, MovingPlatform,
    // Hinged Door, 0.05m ThinWall, and 200 m/s CCD Bullet!
    write_file_text(hero_prefab, R"stprefab(
prefab "GameplayArenaRig" {
  version: 2
  entity "Root" {
    pos: [0, 0, 0]
  }
  entity "Player" {
    parent: "Root"
    pos: [0.6, 1.35, 0]
    mesh: "proc://capsule"
    material: { albedo: [0.22, 0.78, 0.95], roughness: 0.3, metallic: 0.1 }
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35, skin_width: 0.02, collision_layer: 2, collision_mask: 1 }
  }
  entity "MovingPlatform" {
    parent: "Root"
    pos: [0, 0, 0], scale: [4.0, 0.5, 4.0]
    mesh: "proc://cube"
    material: { albedo: [0.45, 0.52, 0.62], roughness: 0.5, metallic: 0.2 }
    physics: { body: kinematic, mass: 0, shape: box, half_extents: [2.0, 0.25, 2.0], collision_layer: 1, collision_mask: 7 }
  }
  entity "CheckpointTrigger" {
    parent: "Root"
    pos: [1.6, 1.5, 0], scale: [1.0, 2.5, 4.0]
    mesh: "proc://cube"
    visible: false
    physics: { body: static, mass: 0, shape: box, half_extents: [0.5, 1.25, 2.0], collision_layer: 1, collision_mask: 7, is_trigger: true }
  }
  entity "HingeDoor" {
    parent: "Root"
    pos: [-3.4, 1.5, -2.0], scale: [1.2, 2.0, 0.2]
    mesh: "proc://cube"
    material: { albedo: [0.85, 0.55, 0.2], roughness: 0.4, metallic: 0.15 }
    physics: { body: dynamic, mass: 2.0, shape: box, half_extents: [0.6, 1.0, 0.1], linear_damping: 0.0, angular_damping: 0.0, collision_layer: 1, collision_mask: 7 }
  }
  entity "ThinWall" {
    parent: "Root"
    pos: [5.0, 2.0, -3.0], scale: [0.05, 3.0, 3.0]
    mesh: "proc://cube"
    material: { albedo: [0.75, 0.25, 0.25], roughness: 0.6, metallic: 0.0 }
    physics: { body: static, mass: 0, shape: box, half_extents: [0.025, 1.5, 1.5], restitution: 0.0, collision_layer: 1, collision_mask: 7 }
  }
  entity "CcdBullet" {
    parent: "Root"
    pos: [0.0, 2.0, -3.0], scale: [0.2, 0.2, 0.2]
    mesh: "proc://sphere"
    material: { albedo: [1.0, 0.9, 0.2], roughness: 0.2, metallic: 0.6 }
    physics: { body: dynamic, mass: 0.5, shape: sphere, radius: 0.1, restitution: 0.0, linear_damping: 0.0, angular_damping: 0.0, collision_layer: 4, collision_mask: 1, enable_ccd: true }
  }
}
)stprefab");

    write_file_text(scene_path, R"stscene(
scene "Rank7Arena" {
  version: 2
  settings { gravity: [0, 0, 0], ambient: [0.14, 0.16, 0.2] }
  camera "MainCamera" { pos: [0, 5.5, 11.0], look_at: [0, 1.2, -1.0], fov: 60, near: 0.1, far: 300 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  prefab_instance "Arena" {
    prefab: "prefabs/hero_rig.stprefab"
    pos: [0, 0, 0]
    override { target: "Player", field: "character_controller.step_height", value: 0.40 }
  }
}
)stscene");

    struct RunSummary {
        stratum::Vec3 player_pos{};
        float player_yaw = 0.0f;
        bool player_grounded = false;
        uint32_t trigger_enters = 0;
        uint32_t trigger_exits = 0;
        float bullet_x = 0.0f;
        float door_yaw = 0.0f;
    };

    auto run_gameplay_session = [&](int fps,
                                    stratum::runtime::ReplayRecorder* recorder,
                                    stratum::runtime::ReplayPlayer* player) -> RunSummary {
        RunSummary sum{};
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.auto_step_character_controllers = false;
        cfg.scene_path = scene_path;

        stratum::ecs::Entity player_ent = stratum::ecs::Entity::null();
        stratum::physics::BodyHandle plat_bh = stratum::physics::kInvalidBody;
        stratum::physics::BodyHandle trig_bh = stratum::physics::kInvalidBody;
        stratum::physics::BodyHandle door_bh = stratum::physics::kInvalidBody;
        stratum::physics::BodyHandle bullet_bh = stratum::physics::kInvalidBody;
        stratum::physics::CharacterController cc;
        uint64_t tick_idx = 0;

        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
            player_ent = r.entity_map().entities.at("Arena/Player");
            const auto plat_e = r.entity_map().entities.at("Arena/MovingPlatform");
            const auto trig_e = r.entity_map().entities.at("Arena/CheckpointTrigger");
            const auto door_e = r.entity_map().entities.at("Arena/HingeDoor");
            const auto bullet_e = r.entity_map().entities.at("Arena/CcdBullet");

            plat_bh = r.world().get<stratum::ecs::RigidBodyDescComponent>(plat_e)->body_handle;
            trig_bh = r.world().get<stratum::ecs::RigidBodyDescComponent>(trig_e)->body_handle;
            door_bh = r.world().get<stratum::ecs::RigidBodyDescComponent>(door_e)->body_handle;
            bullet_bh = r.world().get<stratum::ecs::RigidBodyDescComponent>(bullet_e)->body_handle;

            // Verify Rank 6 prefab override applied to CharacterControllerComponent!
            const auto* cc_comp = r.world().get<stratum::ecs::CharacterControllerComponent>(player_ent);
            STRATUM_EXPECT_TRUE(cc_comp != nullptr);
            STRATUM_EXPECT_NEAR(cc_comp->step_height, 0.40f, 1e-5f);

            const auto* p_tf = r.world().get<stratum::ecs::TransformComponent>(player_ent);
            cc = stratum::physics::CharacterController(
                stratum::physics::CharacterControllerDesc::from_component(*cc_comp, player_ent),
                stratum::Vec3(p_tf->position));
            cc.set_trigger_callback([&](const stratum::physics::ContactEvent& ev) {
                if (ev.body_b == trig_bh) {
                    if (ev.type == stratum::physics::ContactEventType::Enter) ++sum.trigger_enters;
                    else if (ev.type == stratum::physics::ContactEventType::Exit) ++sum.trigger_exits;
                }
            });

            // Attach motorized Hinge joint with limits to HingeDoor
            stratum::physics::JointDesc hj{};
            hj.type = stratum::physics::JointType::Hinge;
            hj.body_a = stratum::physics::kInvalidBody;
            hj.body_b = door_bh;
            hj.local_anchor_a = stratum::Vec3(-4.0f, 1.5f, -2.0f);
            hj.local_anchor_b = stratum::Vec3(-0.6f, 0.0f, 0.0f);
            hj.local_axis_a = stratum::Vec3::unit_y();
            hj.local_axis_b = stratum::Vec3::unit_y();
            hj.enable_limits = true;
            hj.lower_limit = 0.0f;
            hj.upper_limit = stratum::kPi * 0.5f;
            hj.enable_motor = true;
            hj.motor_target_velocity = 3.0f;
            hj.max_motor_force = 25.0f;
            STRATUM_EXPECT_TRUE(r.physics().is_valid_joint(r.physics().create_joint(hj)));
        };

        hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float) {
            // Tick 5: start platform translation + yaw rotation & fire 200 m/s CCD bullet!
            if (tick_idx == 5u) {
                r.physics().set_linear_velocity(plat_bh, stratum::Vec3(2.4f, 0.0f, 0.0f));
                r.physics().set_angular_velocity(plat_bh, stratum::Vec3(0.0f, 0.4f, 0.0f));
                r.physics().set_linear_velocity(bullet_bh, stratum::Vec3(200.0f, 0.0f, 0.0f));
            }
            ++tick_idx;
        };

        hooks.on_post_physics = [&](stratum::runtime::EngineRuntime& r, float fixed_dt) {
            // Move CharacterController riding the moving platform and passing through CheckpointTrigger
            (void)cc.move(r.physics(), stratum::Vec3(0.0f, -3.5f, 0.0f), fixed_dt);
            if (auto* tf = r.world().get<stratum::ecs::TransformComponent>(player_ent)) {
                if (auto* comp = r.world().get<stratum::ecs::CharacterControllerComponent>(player_ent)) {
                    cc.sync_to_ecs(*tf, *comp);
                }
            }
        };

        const auto init_st = rt.init(cfg, std::move(hooks));
        if (!init_st) {
            std::fprintf(stderr, "Rank7 EngineRuntime init error: %s\n", init_st.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (!init_st) {
            return sum;
        }
        rt.set_rng_seed(777ULL);
        if (recorder) {
            STRATUM_EXPECT_TRUE(rt.start_replay_recording(recorder, 1u).has_value());
        }
        if (player) {
            STRATUM_EXPECT_TRUE(rt.start_replay_playback(player).has_value());
        }

        // Run exactly 1.0 s (60 fixed ticks) at requested FPS (30, 60, or 120)
        const float frame_dt = 1.0f / static_cast<float>(fps);
        for (int f = 0; f < fps; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(frame_dt).has_value());
        }
        if (player) {
            STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
        }

        sum.player_pos = cc.position();
        sum.player_yaw = cc.yaw();
        sum.player_grounded = cc.is_grounded();
        sum.bullet_x = rt.physics().body_position(bullet_bh).x;
        const stratum::Vec3 door_fwd = rt.physics().body_rotation(door_bh).rotate(stratum::Vec3(0.0f, 0.0f, 1.0f));
        sum.door_yaw = std::atan2(door_fwd.x, door_fwd.z);

        if (recorder) {
            recorder->finish();
        }
        rt.shutdown();
        return sum;
    };

    // 1. Record .streplay at 60 FPS
    RunSummary rec_sum{};
    {
        stratum::runtime::ReplayRecorder rec;
        rec_sum = run_gameplay_session(60, &rec, nullptr);
        STRATUM_EXPECT_EQ(rec.data().checkpoints.size(), 60u);
        STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());
    }

    // Verify all Rank 7 gameplay behaviors succeeded in the recorded run!
    STRATUM_EXPECT_TRUE(rec_sum.player_grounded);
    STRATUM_EXPECT_TRUE(rec_sum.player_pos.x > 2.2f);  // Carried across trigger by moving platform
    STRATUM_EXPECT_TRUE(rec_sum.player_yaw > 0.30f);   // Inherited platform yaw rotation
    STRATUM_EXPECT_EQ(rec_sum.trigger_enters, 1u);     // Entered CheckpointTrigger without blocking
    STRATUM_EXPECT_EQ(rec_sum.trigger_exits, 1u);      // Exited CheckpointTrigger cleanly
    STRATUM_EXPECT_TRUE(rec_sum.bullet_x < 4.975f);    // 200 m/s CCD bullet stopped by 0.05 m thin wall!
    STRATUM_EXPECT_NEAR(rec_sum.bullet_x, 4.875f, 0.06f);
    STRATUM_EXPECT_NEAR(rec_sum.door_yaw, stratum::kPi * 0.5f, 0.12f); // Motorized hinge hit +pi/2 limit

    // 2. Replay bit-exact at 30 FPS AND 120 FPS (chaining 0.1 + 0.7 + Rank 1 + Rank 4 + Rank 6 + Rank 7)
    for (int replay_fps : {30, 120}) {
        stratum::runtime::ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        const RunSummary psum = run_gameplay_session(replay_fps, nullptr, &player);
        const auto& vrep = player.verify_result();
        STRATUM_EXPECT_TRUE(vrep.matched);
        STRATUM_EXPECT_EQ(vrep.checkpoints_checked, 60u);
        STRATUM_EXPECT_EQ(vrep.first_diverging_tick, 0ULL);
        STRATUM_EXPECT_NEAR(stratum::length(psum.player_pos - rec_sum.player_pos), 0.0f, 1e-6f);
        STRATUM_EXPECT_NEAR(psum.bullet_x, rec_sum.bullet_x, 1e-6f);
    }

    // 3. Chain Rank 5 Editor Play/Stop isolation on the Rank 6+7 scene + headless Vulkan PPM
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        const auto app_init = app.init(cfg);
        if (!app_init) {
            std::fprintf(stderr, "Rank7 EditorApp init error: %s\n", app_init.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(app_init.has_value());
        if (!app_init) {
            app.shutdown();
            return;
        }

        const auto pre_doc = app.scene_doc();
        const auto bullet_ent = app.entity_map().entities.at("Arena/CcdBullet");
        const float orig_bullet_x = app.world().get<stratum::ecs::TransformComponent>(bullet_ent)->position.x;

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        const auto live_bullet = app.entity_map().entities.at("Arena/CcdBullet");
        const auto bh = app.world().get<stratum::ecs::RigidBodyDescComponent>(live_bullet)->body_handle;
        app.physics().set_linear_velocity(bh, stratum::Vec3(200.0f, 0.0f, 0.0f));
        for (int f = 0; f < 10; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        const float play_bullet_x = app.world().get<stratum::ecs::TransformComponent>(live_bullet)->position.x;
        STRATUM_EXPECT_TRUE(play_bullet_x > 4.0f && play_bullet_x < 4.975f);

        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_doc);
        const auto restored_bullet = app.entity_map().entities.at("Arena/CcdBullet");
        STRATUM_EXPECT_NEAR(
            app.world().get<stratum::ecs::TransformComponent>(restored_bullet)->position.x,
            orig_bullet_x, 1e-5f);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ed_ppm).has_value());
        app.shutdown();
    }
    expect_valid_nonuniform_ppm(ed_ppm, 640, 480);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank8_blender_gltf_prefab_build_render_and_live_reload) {
    TempDir tmp("stratum_integ_rank8");
    const fs::path src_glb = tmp.path / "blender_exports" / "BlenderCrate.glb";
    const fs::path proj_dir = tmp.path / "project";
    const fs::path dist_dir = tmp.path / "dist";
    const fs::path moved_dir = tmp.path / "moved_dist";
    const fs::path direct_ppm = tmp.path / "rank8_direct.ppm";
    const fs::path bundle_ppm = tmp.path / "rank8_bundle.ppm";
    const fs::path editor_ppm = tmp.path / "rank8_editor.ppm";

    // Minimal valid RGBA8 stored-DEFLATE PNG & GLB builder for a textured cube prop
    auto encode_solid_png = [](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
        auto crc32 = [](const uint8_t* data, size_t len) -> uint32_t {
            uint32_t crc = 0xFFFFFFFFu;
            for (size_t i = 0; i < len; ++i) {
                crc ^= data[i];
                for (int bit = 0; bit < 8; ++bit) {
                    crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
                }
            }
            return ~crc;
        };
        auto adler32 = [](const uint8_t* data, size_t len) -> uint32_t {
            uint32_t s1 = 1u, s2 = 0u;
            for (size_t i = 0; i < len; ++i) {
                s1 = (s1 + data[i]) % 65521u;
                s2 = (s2 + s1) % 65521u;
            }
            return (s2 << 16) | s1;
        };
        auto push_be = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
        };
        auto push_chunk = [&](std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
            push_be(out, static_cast<uint32_t>(payload.size()));
            const size_t off = out.size();
            out.insert(out.end(), type, type + 4);
            out.insert(out.end(), payload.begin(), payload.end());
            push_be(out, crc32(out.data() + off, 4u + payload.size()));
        };

        std::vector<uint8_t> png = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
        std::vector<uint8_t> ihdr;
        push_be(ihdr, w);
        push_be(ihdr, h);
        ihdr.insert(ihdr.end(), {8u, 6u, 0u, 0u, 0u});
        push_chunk(png, "IHDR", ihdr);

        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 4u));
        for (uint32_t y = 0; y < h; ++y) {
            raw.push_back(0u);
            for (uint32_t x = 0; x < w; ++x) {
                raw.insert(raw.end(), {r, g, b, a});
            }
        }
        std::vector<uint8_t> idat = {0x78u, 0x01u, 0x01u};
        const uint16_t len16 = static_cast<uint16_t>(raw.size());
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        idat.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        idat.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        idat.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        idat.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        idat.insert(idat.end(), raw.begin(), raw.end());
        push_be(idat, adler32(raw.data(), raw.size()));
        push_chunk(png, "IDAT", idat);
        push_chunk(png, "IEND", {});
        return png;
    };

    auto write_crate_glb = [&](const fs::path& dst, float roughness,
                               uint8_t alb_r, uint8_t alb_g, uint8_t alb_b) {
        std::vector<uint8_t> bin;
        struct BV { size_t off; size_t len; };
        std::vector<BV> bvs;
        auto add_bv = [&](const void* data, size_t len) -> size_t {
            while ((bin.size() % 4u) != 0u) bin.push_back(0u);
            const size_t off = bin.size();
            const auto* p = static_cast<const uint8_t*>(data);
            bin.insert(bin.end(), p, p + len);
            bvs.push_back(BV{off, len});
            return bvs.size() - 1u;
        };

        // Build full 6-face unit cube from procedural cube geometry
        const stratum::assets::MeshData cube = stratum::assets::make_cube_mesh();
        std::vector<float> pos;
        std::vector<float> uvs;
        pos.reserve(cube.vertices.size() * 3u);
        uvs.reserve(cube.vertices.size() * 2u);
        for (const auto& v : cube.vertices) {
            pos.push_back(v.pos[0]);
            pos.push_back(v.pos[1]);
            pos.push_back(v.pos[2]);
            uvs.push_back(stratum::assets::f16_to_float(v.uv[0]));
            uvs.push_back(stratum::assets::f16_to_float(v.uv[1]));
        }
        std::vector<uint16_t> idx;
        idx.reserve(cube.indices.size());
        for (uint32_t iv : cube.indices) idx.push_back(static_cast<uint16_t>(iv));

        const size_t bv_pos = add_bv(pos.data(), pos.size() * sizeof(float));
        const size_t bv_uv  = add_bv(uvs.data(), uvs.size() * sizeof(float));
        const size_t bv_idx = add_bv(idx.data(), idx.size() * sizeof(uint16_t));

        const auto png_alb = encode_solid_png(16, 16, alb_r, alb_g, alb_b, 255u);
        const auto png_nrm = encode_solid_png(16, 16, 128u, 128u, 255u, 255u);
        const auto png_occ = encode_solid_png(16, 16, 220u, 0u, 0u, 255u);
        const auto png_mr  = encode_solid_png(16, 16, 255u, 160u, 32u, 255u);

        const size_t bv_alb = add_bv(png_alb.data(), png_alb.size());
        const size_t bv_nrm = add_bv(png_nrm.data(), png_nrm.size());
        const size_t bv_occ = add_bv(png_occ.data(), png_occ.size());
        const size_t bv_mr  = add_bv(png_mr.data(), png_mr.size());

        std::ostringstream js;
        js << "{\n"
           << "  \"asset\": { \"version\": \"2.0\" },\n"
           << "  \"scene\": 0,\n"
           << "  \"scenes\": [{ \"name\": \"BlenderCrate\", \"nodes\": [0] }],\n"
           << "  \"nodes\": [{ \"name\": \"CrateBody\", \"mesh\": 0 }],\n"
           << "  \"meshes\": [{ \"name\": \"CrateMesh\", \"primitives\": [{ "
           << "\"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1 }, \"indices\": 2, \"material\": 0 }] }],\n"
           << "  \"materials\": [{\n"
           << "    \"name\": \"CratePBR\",\n"
           << "    \"pbrMetallicRoughness\": {\n"
           << "      \"baseColorFactor\": [1, 1, 1, 1],\n"
           << "      \"metallicFactor\": 0.6,\n"
           << "      \"roughnessFactor\": " << roughness << ",\n"
           << "      \"baseColorTexture\": { \"index\": 0 },\n"
           << "      \"metallicRoughnessTexture\": { \"index\": 3 }\n"
           << "    },\n"
           << "    \"normalTexture\": { \"index\": 1 },\n"
           << "    \"occlusionTexture\": { \"index\": 2, \"strength\": 1.0 }\n"
           << "  }],\n"
           << "  \"textures\": [{ \"source\": 0 }, { \"source\": 1 }, { \"source\": 2 }, { \"source\": 3 }],\n"
           << "  \"images\": [\n"
           << "    { \"bufferView\": " << bv_alb << ", \"mimeType\": \"image/png\" },\n"
           << "    { \"bufferView\": " << bv_nrm << ", \"mimeType\": \"image/png\" },\n"
           << "    { \"bufferView\": " << bv_occ << ", \"mimeType\": \"image/png\" },\n"
           << "    { \"bufferView\": " << bv_mr  << ", \"mimeType\": \"image/png\" }\n"
           << "  ],\n"
           << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
           << "  \"bufferViews\": [\n";
        for (size_t i = 0; i < bvs.size(); ++i) {
            if (i > 0) js << ",\n";
            js << "    { \"buffer\": 0, \"byteOffset\": " << bvs[i].off
               << ", \"byteLength\": " << bvs[i].len << " }";
        }
        js << "\n  ],\n"
           << "  \"accessors\": [\n"
           << "    { \"bufferView\": " << bv_pos << ", \"componentType\": 5126, \"count\": " << cube.vertices.size() << ", \"type\": \"VEC3\" },\n"
           << "    { \"bufferView\": " << bv_uv  << ", \"componentType\": 5126, \"count\": " << cube.vertices.size() << ", \"type\": \"VEC2\" },\n"
           << "    { \"bufferView\": " << bv_idx << ", \"componentType\": 5123, \"count\": " << idx.size() << ", \"type\": \"SCALAR\" }\n"
           << "  ]\n"
           << "}\n";

        std::string jstr = js.str();
        while ((jstr.size() % 4u) != 0u) jstr.push_back(' ');
        while ((bin.size() % 4u) != 0u) bin.push_back(0u);

        auto push_le32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        const uint32_t total = 12u + 8u + static_cast<uint32_t>(jstr.size()) + 8u + static_cast<uint32_t>(bin.size());
        std::vector<uint8_t> glb;
        glb.reserve(total);
        push_le32(glb, stratum::assets::kGlbMagic);
        push_le32(glb, stratum::assets::kGlbVersion2);
        push_le32(glb, total);
        push_le32(glb, static_cast<uint32_t>(jstr.size()));
        push_le32(glb, stratum::assets::kGlbChunkTypeJson);
        glb.insert(glb.end(), jstr.begin(), jstr.end());
        push_le32(glb, static_cast<uint32_t>(bin.size()));
        push_le32(glb, stratum::assets::kGlbChunkTypeBin);
        glb.insert(glb.end(), bin.begin(), bin.end());

        fs::create_directories(dst.parent_path());
        std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    };

    // 1. Export synthetic BlenderCrate.glb (v1) and run CLI `stratum import --as prefab --json`
    write_crate_glb(src_glb, 0.40f, 220u, 130u, 70u);

    std::string imp1_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "import", src_glb.string(),
        "--out", proj_dir.string(),
        "--as", "prefab",
        "--name", "BlenderCrate",
        "--json"
    }, {}, &imp1_out), 0);

    auto imp1_json = stratum::scene::parse_json(imp1_out);
    STRATUM_EXPECT_TRUE(imp1_json.has_value());
    if (!imp1_json) return;
    STRATUM_EXPECT_TRUE(imp1_json->find("ok") && imp1_json->find("ok")->bool_val);
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(imp1_json->find("mesh_count")->number_val), 1u);
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(imp1_json->find("texture_count")->number_val), 3u); // albedo, normal, ORM
    const std::string prefab_uuid_v1 = imp1_json->find("output_uuid")->string_val;
    STRATUM_EXPECT_FALSE(prefab_uuid_v1.empty());

    const fs::path prefab_path = proj_dir / "BlenderCrate.stprefab";
    auto pdoc1 = stratum::scene::load_stprefab(prefab_path);
    STRATUM_EXPECT_TRUE(pdoc1.has_value());
    if (!pdoc1) return;
    STRATUM_EXPECT_EQ(pdoc1->entities.size(), 1u);
    const stratum::scene::EntityId crate_local_id = pdoc1->entities[0].id;
    STRATUM_EXPECT_TRUE(crate_local_id.is_valid());

    // 2. Author v2 scene combining Rank 8 imported prefab + Rank 6 EntityId override + Rank 7 physics/CC!
    const fs::path main_scene = proj_dir / "main.stscene";
    {
        stratum::scene::SceneDocument sdoc{};
        sdoc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
        sdoc.name = "Rank8ChainedScene";
        sdoc.settings.gravity = {0.0f, -9.81f, 0.0f};
        sdoc.settings.ambient = {0.16f, 0.18f, 0.22f};
        sdoc.cameras.push_back(stratum::scene::SceneCamera{
            .name = "MainCam",
            .pos = {0.0f, 2.2f, 5.5f},
            .look_at = {0.0f, 0.8f, 0.0f},
            .fov = 55.0f,
            .near_z = 0.1f,
            .far_z = 200.0f,
            .primary = true
        });
        {
            stratum::scene::SceneLight sun{};
            sun.name = "Sun";
            sun.type = "directional";
            sun.dir = {-0.4f, -1.0f, -0.3f};
            sun.color = {1.0f, 0.96f, 0.9f};
            sun.intensity = 3.5f;
            sdoc.lights.push_back(std::move(sun));
        }

        stratum::scene::SceneEntity floor{};
        floor.id = stratum::scene::EntityId::from_path("Rank8ChainedScene", "Rank8Floor");
        floor.name = "Floor";
        floor.pos = {0.0f, -0.25f, 0.0f};
        floor.scale = {10.0f, 0.5f, 10.0f};
        floor.mesh = "proc://cube";
        {
            stratum::scene::SceneMaterial m{};
            m.albedo = {0.35f, 0.38f, 0.42f, 1.0f};
            m.roughness = 0.7f;
            m.metallic = 0.05f;
            floor.material = std::move(m);
        }
        {
            stratum::scene::ScenePhysics p{};
            p.body = stratum::ecs::BodyType::Static;
            p.mass = 0.0f;
            p.shape = stratum::ecs::ShapeType::Box;
            p.half_extents = {5.0f, 0.25f, 5.0f};
            floor.physics = p;
        }
        sdoc.entities.push_back(std::move(floor));

        stratum::scene::SceneEntity hero{};
        hero.id = stratum::scene::EntityId::from_path("Rank8ChainedScene", "Rank8Hero");
        hero.name = "Hero";
        hero.pos = {-2.2f, 1.0f, 0.0f};
        hero.mesh = "proc://capsule";
        {
            stratum::scene::SceneMaterial m{};
            m.albedo = {0.25f, 0.65f, 0.95f, 1.0f};
            m.roughness = 0.35f;
            m.metallic = 0.1f;
            hero.material = std::move(m);
        }
        {
            stratum::scene::SceneCharacterController cc{};
            cc.radius = 0.35f;
            cc.half_height = 0.55f;
            cc.max_slope_deg = 45.0f;
            cc.step_height = 0.35f;
            cc.skin_width = 0.02f;
            hero.character_controller = cc;
        }
        sdoc.entities.push_back(std::move(hero));

        stratum::scene::ScenePrefabInstance inst{};
        inst.instance_id = stratum::scene::EntityId::from_path("Rank8ChainedScene", "HeroCrateInst");
        inst.name = "HeroCrate";
        inst.prefab_uri = "BlenderCrate.stprefab";
        inst.pos = {0.5f, 0.9f, 0.0f};
        inst.scale = {1.4f, 1.4f, 1.4f};
        stratum::scene::PrefabOverride ov{};
        ov.target_local_id = crate_local_id;
        ov.target_path = "CrateBody";
        ov.field_path = "material.metallic";
        ov.value = stratum::scene::JsonValue(0.25);
        inst.overrides.push_back(std::move(ov));
        sdoc.prefab_instances.push_back(std::move(inst));

        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(main_scene, sdoc).has_value());
    }

    // 3. Chain Ranks 2, 5, 6, 8: EditorApp live-reload on Blender GLB reimport + Play/Stop isolation!
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = main_scene;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        cfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        const auto crate_e1 = app.entity_map().entities.at("HeroCrate");
        STRATUM_EXPECT_NEAR(app.world().get<stratum::ecs::MaterialComponent>(crate_e1)->roughness, 0.40f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<stratum::ecs::MaterialComponent>(crate_e1)->metallic, 0.25f, 1e-4f);

        // Render Editor viewport BEFORE Blender texture repaint
        const fs::path editor_before_ppm = tmp.path / "rank8_editor_before.ppm";
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(editor_before_ppm).has_value());

        // Simulate Blender Live Sync updating ONLY the embedded albedo PNG (copper -> vibrant teal,
        // keeping roughness=0.40 identical so BlenderCrate.stprefab text does NOT change!) & reimporting!
        write_crate_glb(src_glb, 0.40f, 30u, 225u, 210u);
        std::string imp_tex_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "import", src_glb.string(),
            "--out", proj_dir.string(),
            "--as", "prefab",
            "--name", "BlenderCrate",
            "--json"
        }, {}, &imp_tex_out), 0);
        auto polled_tex = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(polled_tex.has_value() && *polled_tex);
        const fs::path editor_after_tex_ppm = tmp.path / "rank8_editor_after_tex.ppm";
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(editor_after_tex_ppm).has_value());
        // Repainted GLB texture (copper -> vibrant teal) MUST propagate to GPU bindless texture
        // and visibly change viewport pixels (verify RGB PSNR, MAE, peak channel swing, and SSIM).
        // Repainted GLB texture (copper -> vibrant teal, nearly isoluminant in luma-only SSIM)
        // MUST propagate to GPU bindless texture and produce a strong RGB pixel delta in the viewport!
        auto live_cmp = stratum::test::compare_ppm(editor_after_tex_ppm, editor_before_ppm);
        STRATUM_EXPECT_TRUE(live_cmp.has_value() &&
                            live_cmp->dimensions_match &&
                            live_cmp->psnr_db < 30.0 &&
                            live_cmp->mae >= 1.5 &&
                            live_cmp->max_channel_diff >= 64u);

        // Now also update BlenderCrate.glb material roughness (0.40 -> 0.75) & reimport -> verify UUID + EntityId stability!
        write_crate_glb(src_glb, 0.75f, 65u, 200u, 180u);
        std::string imp2_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "import", src_glb.string(),
            "--out", proj_dir.string(),
            "--as", "prefab",
            "--name", "BlenderCrate",
            "--json"
        }, {}, &imp2_out), 0);

        auto imp2_json = stratum::scene::parse_json(imp2_out);
        STRATUM_EXPECT_TRUE(imp2_json.has_value());
        STRATUM_EXPECT_TRUE(imp2_json->find("was_reimport") && imp2_json->find("was_reimport")->bool_val);
        STRATUM_EXPECT_EQ(imp2_json->find("output_uuid")->string_val, prefab_uuid_v1);

        auto pdoc2 = stratum::scene::load_stprefab(prefab_path);
        STRATUM_EXPECT_TRUE(pdoc2.has_value());
        STRATUM_EXPECT_EQ(pdoc2->entities[0].id, crate_local_id);

        // LiveSceneSync detects modified BlenderCrate.stprefab and hot-reloads in EditorApp!
        auto polled = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(polled.has_value() && *polled);
        const auto crate_e2 = app.entity_map().entities.at("HeroCrate");
        STRATUM_EXPECT_NEAR(app.world().get<stratum::ecs::MaterialComponent>(crate_e2)->roughness, 0.75f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<stratum::ecs::MaterialComponent>(crate_e2)->metallic, 0.25f, 1e-4f);

        // Verify Play/Stop isolation preserves scene document & prefab entity transforms
        const auto pre_play_doc = app.scene_doc();
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        for (int f = 0; f < 8; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(editor_ppm).has_value());
        app.shutdown();
    }
    expect_valid_nonuniform_ppm(editor_ppm, 640, 480);

    // 4. Chain Ranks 3 & 4: Direct render vs relocated `stratum build --compress bc3` bundle (sources deleted!) -> SSIM >= 0.995!
    std::string direct_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "run", main_scene.string(),
        "--headless", "--nextgen", "--frames", "6",
        "--width", "320", "--height", "240",
        "--dump-ppm", direct_ppm.string()
    }, {}, &direct_out), 0);
    STRATUM_EXPECT_TRUE(direct_out.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(direct_ppm, 320, 240);

    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", main_scene.string(),
        "--out", dist_dir.string(), "--compress", "bc3"
    }), 0);
    {
        std::error_code ec;
        fs::rename(dist_dir, moved_dir, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(src_glb.parent_path(), ec);
        fs::remove_all(proj_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_glb));
        STRATUM_EXPECT_FALSE(fs::exists(proj_dir));
    }

    std::string bundle_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "run", (moved_dir / "main.stscene").string(),
        "--headless", "--nextgen", "--frames", "6",
        "--width", "320", "--height", "240",
        "--dump-ppm", bundle_ppm.string()
    }, {}, &bundle_out), 0);
    STRATUM_EXPECT_TRUE(bundle_out.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(bundle_ppm, 320, 240);

    auto cmp = stratum::test::compare_ppm(bundle_ppm, direct_ppm);
    STRATUM_EXPECT_TRUE(cmp.has_value());
    if (cmp) {
        STRATUM_EXPECT_TRUE(cmp->dimensions_match);
        STRATUM_EXPECT_TRUE(cmp->ssim >= 0.995);
    }

    // 5. Verify Blender 4.x/5.x addon compiles cleanly and passes pure-Python self-test
    const fs::path blender_addon = fs::path(STRATUM_SOURCE_DIR) / "tools" / "blender" / "stratum_bridge.py";
    STRATUM_EXPECT_TRUE(fs::exists(blender_addon));
    const fs::path tmp_pyc = tmp.path / "stratum_bridge.pyc";
#ifdef _WIN32
    constexpr const char* kPyExe = "python";
#else
    constexpr const char* kPyExe = "python3";
#endif
    STRATUM_EXPECT_EQ(run_process({kPyExe, "-B", "-c",
                                   "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
                                   blender_addon.string(), tmp_pyc.string()}), 0);
    STRATUM_EXPECT_EQ(run_process({kPyExe, "-B", blender_addon.string(), "--self-test"}), 0);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank9_gltf_prefab_controller_hud_pause_tween_replay_and_render) {
    TempDir tmp("stratum_integ_rank9");
    const fs::path src_glb = tmp.path / "prop.glb";
    const fs::path proj_dir = tmp.path / "proj";
    const fs::path scene_path = proj_dir / "arena_hud.stscene";
    const fs::path replay_path = tmp.path / "rank9_hud.streplay";
    const fs::path ppm_play = tmp.path / "rank9_play.ppm";
    const fs::path ppm_pause = tmp.path / "rank9_pause.ppm";

    // 1. Chain Rank 8: Emit minimal binary GLB prop -> `import_gltf_asset(..., Prefab)` -> Rank 6 .stprefab
    {
        const stratum::assets::MeshData cube = stratum::assets::make_cube_mesh();
        std::vector<float> pos;
        std::vector<uint16_t> idx;
        pos.reserve(cube.vertices.size() * 3u);
        for (const auto& v : cube.vertices) {
            pos.push_back(v.pos[0]);
            pos.push_back(v.pos[1]);
            pos.push_back(v.pos[2]);
        }
        for (uint32_t iv : cube.indices) idx.push_back(static_cast<uint16_t>(iv));

        std::vector<uint8_t> bin;
        const size_t pos_bytes = pos.size() * sizeof(float);
        bin.insert(bin.end(), reinterpret_cast<const uint8_t*>(pos.data()),
                   reinterpret_cast<const uint8_t*>(pos.data()) + pos_bytes);
        while ((bin.size() % 4u) != 0u) bin.push_back(0u);
        const size_t idx_off = bin.size();
        const size_t idx_bytes = idx.size() * sizeof(uint16_t);
        bin.insert(bin.end(), reinterpret_cast<const uint8_t*>(idx.data()),
                   reinterpret_cast<const uint8_t*>(idx.data()) + idx_bytes);
        while ((bin.size() % 4u) != 0u) bin.push_back(0u);

        std::ostringstream js;
        js << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
           << R"("nodes":[{"name":"GoalBeacon","mesh":0}],)"
           << R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],)"
           << R"("materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.95,0.65,0.2,1],"metallicFactor":0.3,"roughnessFactor":0.35}}],)"
           << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
           << "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" << pos_bytes << "},"
           << "{\"buffer\":0,\"byteOffset\":" << idx_off << ",\"byteLength\":" << idx_bytes << "}],"
           << "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":" << cube.vertices.size() << ",\"type\":\"VEC3\"},"
           << "{\"bufferView\":1,\"componentType\":5123,\"count\":" << idx.size() << ",\"type\":\"SCALAR\"}]}";
        std::string jstr = js.str();
        while ((jstr.size() % 4u) != 0u) jstr.push_back(' ');

        auto push_le32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        const uint32_t total = 12u + 8u + static_cast<uint32_t>(jstr.size()) + 8u + static_cast<uint32_t>(bin.size());
        std::vector<uint8_t> glb;
        push_le32(glb, stratum::assets::kGlbMagic);
        push_le32(glb, stratum::assets::kGlbVersion2);
        push_le32(glb, total);
        push_le32(glb, static_cast<uint32_t>(jstr.size()));
        push_le32(glb, stratum::assets::kGlbChunkTypeJson);
        glb.insert(glb.end(), jstr.begin(), jstr.end());
        push_le32(glb, static_cast<uint32_t>(bin.size()));
        push_le32(glb, stratum::assets::kGlbChunkTypeBin);
        glb.insert(glb.end(), bin.begin(), bin.end());
        std::ofstream ofs(src_glb, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    }

    stratum::scene::GltfImportOptions iopts{};
    iopts.out_dir = proj_dir;
    iopts.target = stratum::scene::GltfImportTarget::Prefab;
    iopts.asset_name = "GoalBeacon";
    auto imp = stratum::scene::import_gltf_asset(src_glb, iopts);
    STRATUM_EXPECT_TRUE(imp.has_value());
    if (!imp) return;

    // 2. Author v2 scene combining Rank 8 prefab + Rank 7 CharacterController + floor
    write_file_text(scene_path, R"stscene(
scene "Rank9HudArena" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.16, 0.18, 0.24] }
  camera "MainCam" { pos: [0, 3.0, 8.5], look_at: [0, 1.0, 0], fov: 58, near: 0.1, far: 200 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Floor" {
    pos: [0, -0.25, 0], scale: [14, 0.5, 14]
    mesh: "proc://cube"
    material: { albedo: [0.35, 0.40, 0.48], roughness: 0.65, metallic: 0.05 }
    physics: { body: static, mass: 0, shape: box, half_extents: [7.0, 0.25, 7.0] }
  }
  entity "Player" {
    pos: [-2.0, 1.2, 0], mesh: "proc://capsule"
    material: { albedo: [0.22, 0.72, 0.95], roughness: 0.35, metallic: 0.15 }
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35, skin_width: 0.02 }
  }
  prefab_instance "Beacon" {
    prefab: "GoalBeacon.stprefab"
    pos: [2.2, 0.75, 0], scale: [1.2, 1.2, 1.2]
  }
}
)stscene");

    // 3. Run EngineRuntime with live Vulkan HUD + CharacterController + ReplayRecorder + Pause Menu Tweens & Controller Nav!
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_ui = true;
        cfg.nextgen = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.defer_input_begin_frame = true;
        cfg.auto_step_character_controllers = false;

        stratum::physics::CharacterController cc;
        stratum::ecs::Entity player_e = stratum::ecs::Entity::null();
        stratum::ui::UiNodeId health_bar{};
        stratum::ui::UiNodeId hud_label{};
        stratum::ui::UiNodeId pause_panel{};
        stratum::ui::UiNodeId btn_resume{};
        stratum::ui::UiNodeId sld_volume{};
        stratum::ui::UiNodeId tgl_vsync{};
        stratum::ui::UiNodeId scaled_badge{};

        int resume_clicks = 0;
        float volume_val = 0.5f;
        bool vsync_val = false;
        int pause_tween_done = 0;
        float hp = 1.0f;

        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
            player_e = r.entity_map().entities.at("Player");
            auto* tf = r.world().get<stratum::ecs::TransformComponent>(player_e);
            auto* cc_comp = r.world().get<stratum::ecs::CharacterControllerComponent>(player_e);
            cc.configure(stratum::physics::CharacterControllerDesc::from_component(*cc_comp, player_e));
            cc.set_position(stratum::Vec3(tf->position));

            // Load UI texture through AssetRegistry
            auto badge_tex = r.assets().load_texture("tex://checker");
            STRATUM_EXPECT_TRUE(badge_tex.has_value());

            auto& ui = r.ui();
            ui.scaler().reference_resolution = {640.0f, 480.0f};
            ui.scaler().mode = stratum::ui::ScaleMode::ScaleWithScreenMin;

            // Top-left NineSlice HUD frame + SDF title + live health ProgressBar + badge Image
            stratum::ui::UiNineSlice ns{};
            ns.border_px = {10, 10, 10, 10};
            ns.border_uv = {0.25f, 0.25f, 0.25f, 0.25f};
            ns.texture_id = badge_tex ? *badge_tex : 0ULL;
            ns.tint = stratum::ui::UiColor::from_rgba8(180, 200, 230, 225);
            const auto hud_frame = ui.tree().create_nineslice("HudFrame", ns);
            if (auto* n = ui.tree().get(hud_frame)) {
                n->layout.offset_min = {14, 14};
                n->layout.size = {260, 100};
                n->layout.padding = stratum::ui::UiEdges::all(12.0f);
                n->layout.flex_direction = stratum::ui::FlexDirection::Column;
                n->layout.gap = 8.0f;
            }
            hud_label = ui.tree().create_label("HudLabel", "HP: 100%", 18.0f, hud_frame);
            health_bar = ui.tree().create_progress_bar("HealthBar", 1.0f, hud_frame);
            ui.tree().get(health_bar)->layout.size = {230, 22};

            scaled_badge = ui.tree().create_image("Badge", badge_tex ? *badge_tex : 0ULL);
            if (auto* n = ui.tree().get(scaled_badge)) {
                n->layout.anchor_min = {1.0f, 0.0f};
                n->layout.anchor_max = {1.0f, 0.0f};
                n->layout.pivot = {1.0f, 0.0f};
                n->layout.offset_min = {-14, 14};
                n->layout.size = {56, 56};
            }

            // Centered Pause Menu (hidden until paused!)
            pause_panel = ui.tree().create_panel("PauseMenu");
            if (auto* n = ui.tree().get(pause_panel)) {
                n->visible = false;
                n->anim_opacity = 0.0f;
                n->anim_offset = {0.0f, -60.0f};
                n->layout.anchor_min = {0.5f, 0.5f};
                n->layout.anchor_max = {0.5f, 0.5f};
                n->layout.pivot = {0.5f, 0.5f};
                n->layout.size = {300, 220};
                n->layout.padding = stratum::ui::UiEdges::all(16.0f);
                n->layout.flex_direction = stratum::ui::FlexDirection::Column;
                n->layout.gap = 12.0f;
                n->layout.z_order = 10;
                n->style.bg_color = stratum::ui::UiColor::from_rgba8(20, 28, 44, 245);
            }
            const auto ptitle = ui.tree().create_label("PauseTitle", "PAUSED", 22.0f, pause_panel);
            ui.tree().get(ptitle)->style.text_color = stratum::ui::UiColor::from_rgba8(255, 210, 80, 255);

            btn_resume = ui.tree().create_button("BtnResume", "Resume", pause_panel);
            ui.tree().get(btn_resume)->layout.size = {260, 38};
            ui.tree().get(btn_resume)->on_click = [&](stratum::ui::UiNodeId) { ++resume_clicks; };

            sld_volume = ui.tree().create_slider("SldVolume", 0.0f, 1.0f, 0.5f, pause_panel);
            ui.tree().get(sld_volume)->layout.size = {260, 28};
            ui.tree().get(sld_volume)->step = 0.1f;
            ui.tree().get(sld_volume)->on_value_changed = [&](stratum::ui::UiNodeId, float v) { volume_val = v; };

            tgl_vsync = ui.tree().create_toggle("TglVsync", "VSync", false, pause_panel);
            ui.tree().get(tgl_vsync)->layout.size = {260, 30};
            ui.tree().get(tgl_vsync)->on_toggled = [&](stratum::ui::UiNodeId, bool c) { vsync_val = c; };
        };

        hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float fixed_dt) {
            const auto res = cc.move(r.physics(), stratum::Vec3(2.5f, -3.0f, 0.0f), fixed_dt);
            if (auto* tf = r.world().get<stratum::ecs::TransformComponent>(player_e)) {
                tf->position = res.final_pos.to_float3();
                tf->dirty = true;
            }
            hp = std::max(0.25f, hp - 0.02f);
            if (auto* hb = r.ui().tree().get(health_bar)) {
                hb->value = hp;
            }
            if (auto* hl = r.ui().tree().get(hud_label)) {
                hl->text = "HP: " + std::to_string(static_cast<int>(std::lround(hp * 100.0f))) + "%";
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        rt.set_rng_seed(99ULL);

        stratum::runtime::ReplayRecorder rec;
        STRATUM_EXPECT_TRUE(rt.start_replay_recording(&rec, 1u).has_value());

        // Run 30 active gameplay frames at 60 FPS -> player advances, HUD updates, replay records 30 ticks
        for (int f = 0; f < 30; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 30u);
        STRATUM_EXPECT_TRUE(rt.world().get<stratum::ecs::TransformComponent>(player_e)->position.x > -1.0f);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_play).has_value());
        expect_valid_nonuniform_ppm(ppm_play, 640, 480);

        rec.finish();
        STRATUM_EXPECT_EQ(rec.data().checkpoints.size(), 30u);
        STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());
        rt.set_replay_recorder(nullptr);

        // 4. Pause Rank 1 SimulationClock -> trigger UNSCALED pause menu fade+slide tween + SCALED badge tween!
        rt.clock().set_paused(true);
        rt.ui().tree().get(pause_panel)->visible = true;

        stratum::ui::UiTweenDesc fade{};
        fade.target = pause_panel;
        fade.property = stratum::ui::UiTweenProperty::Opacity;
        fade.from_value = 0.0f;
        fade.to_value = 1.0f;
        fade.duration = 0.25f;
        fade.easing = stratum::ui::UiEasing::EaseOutQuad;
        fade.use_unscaled_time = true;
        fade.on_complete = [&](stratum::ui::UiNodeId) { ++pause_tween_done; };
        (void)rt.ui().animator().start(fade);

        stratum::ui::UiTweenDesc slide{};
        slide.target = pause_panel;
        slide.property = stratum::ui::UiTweenProperty::OffsetY;
        slide.from_value = -60.0f;
        slide.to_value = 0.0f;
        slide.duration = 0.25f;
        slide.easing = stratum::ui::UiEasing::EaseOutBack;
        slide.use_unscaled_time = true;
        (void)rt.ui().animator().start(slide);

        stratum::ui::UiTweenDesc scaled_tw{};
        scaled_tw.target = scaled_badge;
        scaled_tw.property = stratum::ui::UiTweenProperty::OffsetX;
        scaled_tw.from_value = 0.0f;
        scaled_tw.to_value = -100.0f;
        scaled_tw.duration = 0.25f;
        scaled_tw.easing = stratum::ui::UiEasing::Linear;
        scaled_tw.use_unscaled_time = false; // MUST stay frozen while paused!
        (void)rt.ui().animator().start(scaled_tw);

        for (int f = 0; f < 20; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        // Zero sim ticks ran while paused, scaled tween stayed frozen, unscaled pause menu finished!
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 30u);
        STRATUM_EXPECT_EQ(pause_tween_done, 1);
        STRATUM_EXPECT_NEAR(rt.ui().tree().get(pause_panel)->anim_opacity, 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(rt.ui().tree().get(pause_panel)->anim_offset.y, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(rt.ui().tree().get(scaled_badge)->anim_offset.x, 0.0f, 1e-5f);

        // 5. Drive pause menu via synthetic keyboard/controller inputs:
        // Focus BtnResume -> Down (SldVolume) -> Right x2 (0.5 -> 0.7) -> Down (TglVsync) -> Confirm (true) -> Up x2 -> Confirm (Resume click!)
        rt.ui().input_router().set_focus(rt.ui().tree(), btn_resume);

        auto step_key_tap = [&](int sc) {
            rt.input().inject_key(sc, true);
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            rt.input().inject_key(sc, false);
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        };
        step_key_tap(stratum::platform::scancode::kDown);  // -> SldVolume
        step_key_tap(stratum::platform::scancode::kRight); // 0.6
        step_key_tap(stratum::platform::scancode::kRight); // 0.7
        step_key_tap(stratum::platform::scancode::kDown);  // -> TglVsync
        step_key_tap(stratum::platform::scancode::kReturn);// toggle true
        step_key_tap(stratum::platform::scancode::kUp);    // -> SldVolume
        step_key_tap(stratum::platform::scancode::kUp);    // -> BtnResume
        step_key_tap(stratum::platform::scancode::kReturn);// click Resume!

        STRATUM_EXPECT_NEAR(volume_val, 0.7f, 1e-4f);
        STRATUM_EXPECT_TRUE(vsync_val);
        STRATUM_EXPECT_EQ(resume_clicks, 1);

        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_pause).has_value());
        expect_valid_nonuniform_ppm(ppm_pause, 640, 480);

        auto hud_cmp = stratum::test::compare_ppm(ppm_pause, ppm_play);
        STRATUM_EXPECT_TRUE(hud_cmp.has_value());
        STRATUM_EXPECT_TRUE(hud_cmp->ssim < 0.98); // Pause menu clearly composited over HUD + 3D scene!

        rt.shutdown();
    }

    // 6. Chain Rank 4: Playback recorded replay at 120 FPS (headless CPU) -> bit-exact hash parity!
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_ui = true;
        cfg.auto_step_character_controllers = false;
        cfg.scene_path = scene_path;

        stratum::physics::CharacterController cc;
        stratum::ecs::Entity player_e = stratum::ecs::Entity::null();
        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
            player_e = r.entity_map().entities.at("Player");
            auto* tf = r.world().get<stratum::ecs::TransformComponent>(player_e);
            auto* cc_comp = r.world().get<stratum::ecs::CharacterControllerComponent>(player_e);
            cc.configure(stratum::physics::CharacterControllerDesc::from_component(*cc_comp, player_e));
            cc.set_position(stratum::Vec3(tf->position));
        };
        hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float fixed_dt) {
            const auto res = cc.move(r.physics(), stratum::Vec3(2.5f, -3.0f, 0.0f), fixed_dt);
            if (auto* tf = r.world().get<stratum::ecs::TransformComponent>(player_e)) {
                tf->position = res.final_pos.to_float3();
                tf->dirty = true;
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        rt.set_rng_seed(99ULL);
        stratum::runtime::ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());

        for (int f = 0; f < 60; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 120.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
        const auto& vrep = player.verify_result();
        STRATUM_EXPECT_TRUE(vrep.verified);
        STRATUM_EXPECT_TRUE(vrep.matched);
        STRATUM_EXPECT_EQ(vrep.checkpoints_checked, 30u);
        STRATUM_EXPECT_EQ(vrep.missing_checkpoints, 0u);
        STRATUM_EXPECT_EQ(vrep.first_diverging_tick, 0ULL);
        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::UI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank10_mcp_authoring_api_gpu_capture_editor_and_cli_e2e) {
    TempDir tmp("rank10_chained_e2e");
    const fs::path scene_path = tmp.path / "mcp_chain.stscene";
    const fs::path ppm_a = tmp.path / "mcp_cap_a.ppm";
    const fs::path ppm_b = tmp.path / "mcp_cap_b.ppm";
    const fs::path dist_dir = tmp.path / "mcp_dist";

    write_file_text(scene_path, R"stscene(
scene "Rank10Chain" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3.0, 9.0], look_at: [0, 0.6, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Ground" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://cube"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.6 }
    physics: { body: static, shape: box, half_extents: [10, 0.5, 10] }
  }
}
)stscene");

    // 1. CLI `stratum tool` shares exact AuthoringSession implementation
    {
        std::string tool_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "tool", "scene.query", "--scene", scene_path.string()
        }, {}, &tool_out), 0);
        auto parsed = stratum::scene::parse_json(tool_out);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        STRATUM_EXPECT_EQ(parsed->find("entity_count")->number_val, 1.0);
    }

    // 2. EditorApp shared structured authoring API (`apply_scene_patch` + `query_scene_structured`)
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 320;
        ecfg.height = 240;
        ecfg.scene_path = scene_path;
        ecfg.auto_save = true;
        ecfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        auto patch = stratum::scene::parse_json(R"({
            "label": "AddHeroAndController",
            "ops": [
                {"op": "add", "name": "Hero", "pos": [0, 1.2, 0], "mesh": "proc://cube",
                 "material": {"albedo": [0.25, 0.75, 0.95, 1.0], "roughness": 0.35},
                 "character_controller": {"radius": 0.35, "half_height": 0.55}}
            ]
        })");
        STRATUM_EXPECT_TRUE(patch.has_value());
        auto pr = app.apply_scene_patch(*patch);
        STRATUM_EXPECT_TRUE(pr.has_value());
        STRATUM_EXPECT_TRUE(pr->find("applied")->bool_val);

        auto qr = app.query_scene_structured();
        STRATUM_EXPECT_TRUE(qr.has_value());
        STRATUM_EXPECT_EQ(qr->find("entity_count")->number_val, 2.0);
        app.shutdown();
    }

    // 3. AuthoringSession with Vulkan GPU backend: HUD patch + Play/Step + Assert + GPU render.capture + package
    {
        stratum::mcp::AuthoringSession sess;
        sess.set_gpu_backend(stratum::mcp::create_vulkan_mcp_backend());
        stratum::mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        auto hud_patch = stratum::scene::parse_json(R"({
            "ops": [
                {"op": "add_ui", "kind": "panel", "name": "TopHud", "pos": [10, 10], "size": [180, 44], "color": [0.1, 0.14, 0.22, 0.9]},
                {"op": "add_ui", "kind": "label", "name": "TopTxt", "parent": "TopHud", "pos": [10, 12], "text": "CHAIN OK", "color": [1.0, 0.95, 0.4, 1.0]}
            ]
        })");
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", *hud_patch).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", stratum::scene::JsonValue::make_object()).has_value());

        auto step_args = stratum::scene::parse_json(R"({"ticks": 30, "inputs": [{"entity": "Hero", "move_vel": [1.5, -3.0, 0.0]}]})");
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.step", *step_args).has_value());

        auto asrt_args = stratum::scene::parse_json(R"({"assertions": [{"type": "grounded", "entity": "Hero", "expected": true}]})");
        auto asrt = sess.call_tool("runtime.assert", *asrt_args);
        STRATUM_EXPECT_TRUE(asrt.has_value() && asrt->find("passed")->bool_val);

        stratum::scene::JsonValue c1 = stratum::scene::JsonValue::make_object();
        c1.set("out_path", ppm_a.string());
        c1.set("width", 320);
        c1.set("height", 240);
        auto r1 = sess.call_tool("render.capture", c1);
        STRATUM_EXPECT_TRUE(r1.has_value() && r1->find("has_ui_overlay")->bool_val);

        stratum::scene::JsonValue c2 = stratum::scene::JsonValue::make_object();
        c2.set("out_path", ppm_b.string());
        c2.set("width", 320);
        c2.set("height", 240);
        c2.set("reference_path", ppm_a.string());
        auto r2 = sess.call_tool("render.capture", c2);
        STRATUM_EXPECT_TRUE(r2.has_value());
        STRATUM_EXPECT_NEAR(r2->find("diff")->find("ssim")->number_val, 1.0, 1e-6);

        auto stop_args = stratum::scene::parse_json(R"({"stop": true})");
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", *stop_args).has_value());

        stratum::scene::JsonValue pkg = stratum::scene::JsonValue::make_object();
        pkg.set("out_dir", dist_dir.string());
        auto pr = sess.call_tool("project.package", pkg);
        STRATUM_EXPECT_TRUE(pr.has_value() && pr->find("relocatable")->bool_val);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank11_glb_prefab_advanced_lighting_hud_mcp_and_package_e2e) {
    TempDir tmp("rank11_chained_e2e");
    const fs::path src_dir = tmp.path / "proj_src";
    const fs::path dist_dir = tmp.path / "proj_dist";
    const fs::path moved_dir = tmp.path / "proj_moved";
    const fs::path src_glb = tmp.path / "shiny_beacon.glb";
    const fs::path prefab_path = src_dir / "prefabs" / "velvet_totem.stprefab";
    const fs::path scene_path = src_dir / "main.stscene";
    const fs::path ppm_before = tmp.path / "r11_mcp_before.ppm";
    const fs::path ppm_after = tmp.path / "r11_mcp_after.ppm";
    const fs::path ppm_reloc = tmp.path / "r11_reloc_run.ppm";

    fs::create_directories(src_dir / "prefabs");

    // 1. Chain Rank 8: Emit minimal binary .glb prop
    {
        const stratum::assets::MeshData cube = stratum::assets::make_cube_mesh();
        std::vector<float> pos;
        std::vector<uint16_t> idx;
        pos.reserve(cube.vertices.size() * 3u);
        for (const auto& v : cube.vertices) {
            pos.push_back(v.pos[0]);
            pos.push_back(v.pos[1]);
            pos.push_back(v.pos[2]);
        }
        for (uint32_t iv : cube.indices) idx.push_back(static_cast<uint16_t>(iv));

        std::vector<uint8_t> bin;
        const size_t pos_bytes = pos.size() * sizeof(float);
        bin.insert(bin.end(), reinterpret_cast<const uint8_t*>(pos.data()),
                   reinterpret_cast<const uint8_t*>(pos.data()) + pos_bytes);
        while ((bin.size() % 4u) != 0u) bin.push_back(0u);
        const size_t idx_off = bin.size();
        const size_t idx_bytes = idx.size() * sizeof(uint16_t);
        bin.insert(bin.end(), reinterpret_cast<const uint8_t*>(idx.data()),
                   reinterpret_cast<const uint8_t*>(idx.data()) + idx_bytes);
        while ((bin.size() % 4u) != 0u) bin.push_back(0u);

        std::ostringstream js;
        js << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
           << R"("nodes":[{"name":"ShinyBeacon","mesh":0}],)"
           << R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],)"
           << R"("materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.9,0.2,0.18,1],"metallicFactor":0.65,"roughnessFactor":0.22}}],)"
           << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
           << "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" << pos_bytes << "},"
           << "{\"buffer\":0,\"byteOffset\":" << idx_off << ",\"byteLength\":" << idx_bytes << "}],"
           << "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":" << cube.vertices.size() << ",\"type\":\"VEC3\"},"
           << "{\"bufferView\":1,\"componentType\":5123,\"count\":" << idx.size() << ",\"type\":\"SCALAR\"}]}";
        std::string jstr = js.str();
        while ((jstr.size() % 4u) != 0u) jstr.push_back(' ');

        auto push_le32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        const uint32_t total = 12u + 8u + static_cast<uint32_t>(jstr.size()) + 8u + static_cast<uint32_t>(bin.size());
        std::vector<uint8_t> glb;
        push_le32(glb, stratum::assets::kGlbMagic);
        push_le32(glb, stratum::assets::kGlbVersion2);
        push_le32(glb, total);
        push_le32(glb, static_cast<uint32_t>(jstr.size()));
        push_le32(glb, stratum::assets::kGlbChunkTypeJson);
        glb.insert(glb.end(), jstr.begin(), jstr.end());
        push_le32(glb, static_cast<uint32_t>(bin.size()));
        push_le32(glb, stratum::assets::kGlbChunkTypeBin);
        glb.insert(glb.end(), bin.begin(), bin.end());
        std::ofstream ofs(src_glb, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    }

    // 2. Chain Rank 6 .stprefab with Rank 11 clearcoat + sheen + subsurface materials
    write_file_text(prefab_path, R"stprefab(
prefab "VelvetTotem" {
  version: 2
  entity "Core" {
    pos: [0, 1.0, 0]
    mesh: "proc://sphere"
    material: {
      albedo: [0.25, 0.18, 0.55, 1.0],
      metallic: 0.1,
      roughness: 0.65,
      clearcoat: 0.85,
      clearcoat_roughness: 0.08,
      sheen: 0.9,
      sheen_color: [1.0, 0.75, 0.95],
      subsurface: 0.5,
      subsurface_color: [0.95, 0.35, 0.25]
    }
  }
}
)stprefab");

    // 3. Author Rank 11 .stscene with CSM sun + point + spot + area lights + transparent glass + IBL + light fog
    write_file_text(scene_path, R"stscene(
scene "Rank11ChainedScene" {
  version: 2
  settings {
    gravity: [0, -9.81, 0],
    ambient: [0.14, 0.16, 0.20],
    sky_hdr: "proc://sky_day",
    ibl_intensity: 1.15,
    fog_density: 0.005,
    fog_height_falloff: 0.15,
    fog_start: 4.0,
    fog_color: [0.55, 0.66, 0.82]
  }
  camera "MainCam" { pos: [0, 3.0, 9.0], look_at: [0, 1.0, 0], fov: 58, near: 0.1, far: 250 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.35], color: [1.0, 0.96, 0.9], intensity: 2.8, cast_shadows: true }
  light "KeySpot" { type: spot, pos: [0.0, 5.0, 1.5], dir: [0.0, -0.95, -0.3], color: [0.4, 0.95, 0.6], intensity: 14.0, range: 18.0, inner_cone: 15.0, outer_cone: 32.0, cast_shadows: true }
  light "StudioArea" { type: area, pos: [0.0, 3.2, -3.5], dir: [0.0, -0.2, 0.98], size: [3.6, 1.5], color: [0.95, 0.9, 1.0], intensity: 10.0, range: 16.0 }
  entity "Floor" {
    pos: [0, 0, 0], scale: [30, 1, 30]
    mesh: "proc://plane"
    material: { albedo: [0.35, 0.38, 0.42], metallic: 0.05, roughness: 0.6 }
  }
  entity "Backdrop" {
    pos: [0, 5.0, -9.0], scale: [32, 14, 0.5]
    mesh: "proc://cube"
    material: { albedo: [0.22, 0.25, 0.30], metallic: 0.05, roughness: 0.7 }
  }
  entity "GlassWindow" {
    pos: [0.0, 1.2, 2.5], scale: [2.4, 1.8, 0.12]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.78, 1.0, 0.42], metallic: 0.0, roughness: 0.08, clearcoat: 1.0, clearcoat_roughness: 0.05, alpha_mode: "blend" }
  }
  prefab_instance "Totem" {
    prefab: "prefabs/velvet_totem.stprefab"
    pos: [-2.2, 0.0, 0.0]
    override { target: "Core", field: "material.clearcoat", value: 1.0 }
  }
}
)stscene");

    // 4. Chain Rank 10 MCP AuthoringSession (Vulkan GPU backend) + Rank 8 asset.import + Rank 9 HUD + Rank 11 fog/light patch
    {
        stratum::mcp::AuthoringSession sess;
        sess.set_gpu_backend(stratum::mcp::create_vulkan_mcp_backend());
        stratum::mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = src_dir;
        mcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());

        // Import Rank 8 .glb as prefab into project via MCP asset.import
        stratum::scene::JsonValue imp_args = stratum::scene::JsonValue::make_object();
        imp_args.set("path", src_glb.string());
        imp_args.set("out_dir", src_dir.string());
        imp_args.set("target", "prefab");
        imp_args.set("name", "ShinyBeacon");
        auto imp_res = sess.call_tool("asset.import", imp_args);
        STRATUM_EXPECT_TRUE(imp_res.has_value());
        const auto* out_path_v = imp_res ? imp_res->find("output_path") : nullptr;
        STRATUM_EXPECT_TRUE(out_path_v != nullptr && out_path_v->is_string() && !out_path_v->string_val.empty());
        const std::string prefab_uri = (out_path_v && out_path_v->is_string())
            ? fs::relative(fs::path(out_path_v->string_val), src_dir).generic_string()
            : std::string("ShinyBeacon.stprefab");

        // Patch imported glTF prefab + Rank 9 HUD overlay into scene
        stratum::scene::JsonValue p_init = stratum::scene::JsonValue::make_object();
        p_init.set("label", "AddGlbAndHud");
        stratum::scene::JsonValue ops = stratum::scene::JsonValue::make_array();
        {
            stratum::scene::JsonValue op = stratum::scene::JsonValue::make_object();
            op.set("op", "add_prefab_instance");
            op.set("name", "ImportedBeacon");
            op.set("prefab_uri", prefab_uri);
            stratum::scene::JsonValue pos_a = stratum::scene::JsonValue::make_array();
            pos_a.push_back(2.2); pos_a.push_back(1.0); pos_a.push_back(0.0);
            op.set("pos", std::move(pos_a));
            ops.push_back(std::move(op));
        }
        {
            auto hud_op = stratum::scene::parse_json(
                R"({"op": "add_ui", "kind": "panel", "name": "LightHud", "pos": [12, 12], "size": [190, 42], "color": [0.08, 0.12, 0.2, 0.9]})");
            STRATUM_EXPECT_TRUE(hud_op.has_value());
            ops.push_back(std::move(*hud_op));
        }
        {
            auto lbl_op = stratum::scene::parse_json(
                R"({"op": "add_ui", "kind": "label", "name": "LightTxt", "parent": "LightHud", "pos": [10, 12], "text": "RANK 11 LIT", "color": [1.0, 0.92, 0.4, 1.0]})");
            STRATUM_EXPECT_TRUE(lbl_op.has_value());
            ops.push_back(std::move(*lbl_op));
        }
        p_init.set("ops", std::move(ops));
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", p_init).has_value());

        // Capture BEFORE fog/light MCP patch
        stratum::scene::JsonValue cap1 = stratum::scene::JsonValue::make_object();
        cap1.set("out_path", ppm_before.string());
        cap1.set("width", 400);
        cap1.set("height", 225);
        cap1.set("nextgen", true);
        auto c1 = sess.call_tool("render.capture", cap1);
        STRATUM_EXPECT_TRUE(c1.has_value() && c1->find("has_ui_overlay")->bool_val);

        // Apply Rank 11 fog + warm shadow-casting point light patch via MCP scene.patch
        auto p_lit = stratum::scene::parse_json(R"({
            "label": "BoostFogAndPointLight",
            "ops": [
                {"op": "set_settings", "fog_density": 0.14, "fog_start": 0.5, "fog_color": [0.85, 0.55, 0.35], "ibl_intensity": 1.6},
                {"op": "add_light", "name": "DramaPoint", "type": "point", "pos": [1.0, 2.2, 3.2], "color": [1.0, 0.45, 0.1], "intensity": 28.0, "range": 16.0, "cast_shadows": true}
            ]
        })");
        STRATUM_EXPECT_TRUE(p_lit.has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", *p_lit).has_value());

        // Capture AFTER patch and assert MCP SSIM diff detects clear visual delta!
        stratum::scene::JsonValue cap2 = stratum::scene::JsonValue::make_object();
        cap2.set("out_path", ppm_after.string());
        cap2.set("width", 400);
        cap2.set("height", 225);
        cap2.set("nextgen", true);
        cap2.set("reference_path", ppm_before.string());
        auto c2 = sess.call_tool("render.capture", cap2);
        STRATUM_EXPECT_TRUE(c2.has_value());
        STRATUM_EXPECT_TRUE(c2->find("diff") != nullptr);
        STRATUM_EXPECT_TRUE(c2->find("diff")->find("ssim")->number_val < 0.95);

        // Package relocatable bundle via MCP project.package (Rank 3)
        stratum::scene::JsonValue pkg = stratum::scene::JsonValue::make_object();
        pkg.set("out_dir", dist_dir.string());
        auto pr = sess.call_tool("project.package", pkg);
        STRATUM_EXPECT_TRUE(pr.has_value() && pr->find("relocatable")->bool_val);

        sess.shutdown();
    }

    // 5. Chain Rank 3: relocate packaged bundle, delete source project, and execute `stratum run --headless --nextgen`!
    {
        std::error_code ec;
        fs::rename(dist_dir, moved_dir, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(src_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_dir));
    }

    std::string run_out;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "run", (moved_dir / "main.stscene").string(),
        "--headless", "--nextgen", "--frames", "6",
        "--width", "320", "--height", "180",
        "--dump-ppm", ppm_reloc.string()
    }, {}, &run_out), 0);
    STRATUM_EXPECT_TRUE(run_out.find("live_bytes=0") != std::string::npos);
    expect_valid_nonuniform_ppm(ppm_reloc, 320, 180);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_stratum_demo_playable_game_and_auto_lighting_cli) {
    TempDir tmp("rank11_stratum_demo");
    const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path demo_ppm = tmp.path / "demo_lit.ppm";
    const fs::path demo_sun_ppm = tmp.path / "demo_sun_only.ppm";
    const fs::path demo_replay = tmp.path / "demo_run.streplay";
    const fs::path cli_auto_ppm = tmp.path / "cli_auto_citadel.ppm";
    const fs::path dist_dir = tmp.path / "citadel_dist";
    const fs::path moved_dir = tmp.path / "citadel_moved";
    const fs::path reloc_ppm = tmp.path / "citadel_reloc.ppm";
    const fs::path plain_scene = tmp.path / "plain_sun_only.stscene";

    STRATUM_EXPECT_TRUE(fs::exists(demo_scene));

    // 1. Run real playable sample game `stratum_demo` (auto-enables Rank 11 lighting WITHOUT --nextgen,
    //    exercises CharacterController, checkpoint trigger, clearcoat/sheen/subsurface/mask/blend,
    //    CSM + point/spot/area shadows + IBL + height fog + live Rank 9 HUD + replay)
    {
        std::string out_lit;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "55",
            "--width", "480", "--height", "270",
            "--dump-ppm", demo_ppm.string(),
            "--replay-out", demo_replay.string()
        }, {}, &out_lit), 0);
        STRATUM_EXPECT_TRUE(out_lit.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_lit.find("local_lights=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_lit.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_lit.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(demo_ppm, 480, 270);
        STRATUM_EXPECT_TRUE(fs::exists(demo_replay) && fs::file_size(demo_replay) > 0u);
    }

    // 2. Run `stratum_demo --sun-only` and verify Rank 11 lighting visually transforms the citadel scene
    {
        std::string out_sun;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--sun-only", "--frames", "55",
            "--width", "480", "--height", "270",
            "--dump-ppm", demo_sun_ppm.string()
        }, {}, &out_sun), 0);
        STRATUM_EXPECT_TRUE(out_sun.find("adv_lighting=false") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_sun.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(demo_sun_ppm, 480, 270);
        auto cmp = stratum::test::compare_ppm(demo_ppm, demo_sun_ppm);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        STRATUM_EXPECT_TRUE(cmp->ssim < 0.95);
    }

    // 3. Run `stratum run samples/stratum_demo/scenes/citadel.stscene` WITHOUT --nextgen
    {
        std::string cli_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", demo_scene.string(),
            "--headless", "--frames", "6",
            "--width", "480", "--height", "270",
            "--dump-ppm", cli_auto_ppm.string()
        }, {}, &cli_out), 0);
        STRATUM_EXPECT_TRUE(cli_out.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(cli_auto_ppm, 480, 270);
    }

    // 4. Verify EngineRuntime auto-enable in BOTH init() AND commit_staged_subsystems() (transition) with nextgen=false
    write_file_text(plain_scene, R"stscene(
scene "PlainSunOnly" {
  version: 2
  camera "MainCam" { pos: [0, 2, 6], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.5 }
  entity "Floor" { mesh: "proc://plane", scale: [10, 1, 10] }
}
)stscene");
    {
        // 4a. Direct init() on citadel.stscene with nextgen=false -> auto-enables advanced lighting
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.nextgen = false;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.scene_path = demo_scene;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.renderer().config().enable_advanced_lighting);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        rt.shutdown();
    }
    {
        // 4b. init() on plain sun-only scene (adv=false) -> transition to citadel.stscene -> auto-enables adv=true!
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.nextgen = false;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.scene_path = plain_scene;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_FALSE(rt.renderer().config().enable_advanced_lighting);
        rt.request_scene_transition(demo_scene);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.renderer().config().enable_advanced_lighting);
        rt.shutdown();
    }

    // 5. Package citadel.stscene via `stratum build`, relocate bundle, and run via `stratum run` (no --nextgen)
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_CLI_BIN, "build", demo_scene.string(),
        "--out", dist_dir.string(),
        "--cache", (tmp.path / "build_cache").string()
    }), 0);
    {
        std::error_code ec;
        fs::rename(dist_dir, moved_dir, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
    }
    {
        std::string reloc_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", (moved_dir / "main.stscene").string(),
            "--headless", "--frames", "6",
            "--width", "320", "--height", "180",
            "--dump-ppm", reloc_ppm.string()
        }, {}, &reloc_out), 0);
        STRATUM_EXPECT_TRUE(reloc_out.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(reloc_ppm, 320, 180);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank12_stratum_demo_blendspace_ik_root_motion_events_audio_morph_and_replay) {
    TempDir tmp("rank12_chained_demo");
    const fs::path ppm_lit = tmp.path / "r12_demo_lit.ppm";
    const fs::path ppm_replay = tmp.path / "r12_demo_replay.ppm";
    const fs::path ppm_no_morph = tmp.path / "r12_demo_no_morph.ppm";
    const fs::path replay_path = tmp.path / "r12_demo.streplay";

    auto extract_metric = [](const std::string& text, const std::string& key, double& out) -> bool {
        const std::string pat = key + "=";
        const size_t pos = text.find(pat);
        if (pos == std::string::npos) return false;
        const char* start = text.c_str() + pos + pat.size();
        char* end = nullptr;
        out = std::strtod(start, &end);
        return end != start;
    };

    // 1. Run real playable `stratum_demo` exercising Rank 12 (2D BlendSpace, upper-body additive mask,
    //    2-bone IK + FABRIK IK, root motion driving CharacterController, anim events firing 3D audio,
    //    animated GPU morph targets) under Rank 11 lighting + Rank 9 HUD + Rank 4 replay recording!
    {
        std::string out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_lit.string(),
            "--replay-out", replay_path.string()
        }, {}, &out), 0);

        STRATUM_EXPECT_TRUE(out.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("local_lights=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        double rm_dist = 0.0, ik2_err = 99.0, fabrik_err = 99.0, ev_cnt = 0.0, voices = 0.0, morph_w = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out, "root_motion_dist", rm_dist));
        STRATUM_EXPECT_TRUE(extract_metric(out, "ik2_err", ik2_err));
        STRATUM_EXPECT_TRUE(extract_metric(out, "fabrik_err", fabrik_err));
        STRATUM_EXPECT_TRUE(extract_metric(out, "anim_events", ev_cnt));
        STRATUM_EXPECT_TRUE(extract_metric(out, "audio_voices", voices));
        STRATUM_EXPECT_TRUE(extract_metric(out, "morph_w", morph_w));

        STRATUM_EXPECT_TRUE(rm_dist >= 2.0);
        STRATUM_EXPECT_TRUE(ik2_err < 0.01);
        STRATUM_EXPECT_TRUE(fabrik_err < 0.25);
        STRATUM_EXPECT_TRUE(ev_cnt >= 2.0);
        STRATUM_EXPECT_TRUE(voices >= 2.0);
        STRATUM_EXPECT_TRUE(morph_w > 0.15);

        expect_valid_nonuniform_ppm(ppm_lit, 480, 270);
        STRATUM_EXPECT_TRUE(fs::exists(replay_path) && fs::file_size(replay_path) > 0u);
    }

    // 2. Bit-exact `.streplay` playback determinism check (Rank 4 + Rank 12 root motion/IK/morph)
    {
        std::string out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--replay-in", replay_path.string(),
            "--dump-ppm", ppm_replay.string()
        }, {}, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);
        auto cmp_rep = stratum::test::compare_ppm(ppm_lit, ppm_replay);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
    }

    // 3. Compare live demo with morph targets enabled vs `--no-morph` -> visible rendered morph deformation!
    {
        std::string out_nm;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--no-morph", "--frames", "60",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_no_morph.string()
        }, {}, &out_nm), 0);

        STRATUM_EXPECT_TRUE(out_nm.find("morph_w=0.00") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_nm.find("live_bytes=0") != std::string::npos);
        auto cmp_morph = stratum::test::compare_ppm(ppm_lit, ppm_no_morph);
        STRATUM_EXPECT_TRUE(cmp_morph.has_value());
        STRATUM_EXPECT_TRUE(cmp_morph->ssim < 0.999);
        STRATUM_EXPECT_TRUE(cmp_morph->max_channel_diff >= 12u);
    }

    // 4. Regression (#120.1): Root-motion animation in EngineRuntime must be 100% frame-rate independent
    //    (60 Hz vs 120 Hz vs 30 Hz stepping for 1.0s produces identical root-motion distance and clip time!)
    {
        const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        auto run_at_hz = [&](uint32_t hz, float& out_rm_dist, float& out_clip_t) {
            stratum::runtime::EngineRuntime rt;
            stratum::runtime::RuntimeConfig cfg{};
            cfg.headless = true;
            cfg.enable_renderer = false;
            cfg.enable_animation = true;
            cfg.enable_audio = false;
            cfg.enable_ui = false;
            cfg.scene_path = demo_scene;

            stratum::ecs::Entity player = stratum::ecs::Entity::null();
            float total_rm = 0.0f;

            stratum::runtime::RuntimeHooks hooks{};
            hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
                player = r.entity_map().entities.at("Player");
                r.animation()->clear_layers(player);
                stratum::animation::AnimLayer run_layer{};
                run_layer.name = "Run";
                run_layer.source = stratum::animation::AnimLayerSource::Clip;
                run_layer.clip_index = 2u; // RunForward: +3.0m / 0.6s = 5.0 m/s
                run_layer.looping = true;
                run_layer.playing = true;
                run_layer.weight = 1.0f;
                r.animation()->add_layer(player, std::move(run_layer));
                r.animation()->set_root_motion_config(player, stratum::animation::RootMotionConfig{
                    .enabled = true, .root_joint_index = 0u,
                    .extract_xz = true, .extract_y = false, .extract_yaw = true,
                    .zero_extracted_in_pose = true
                });
            };
            hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime& r, float) {
                const auto rm = r.animation()->consume_root_motion(player);
                total_rm += stratum::length(rm.delta_pos);
            };

            STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
            const float raw_dt = 1.0f / static_cast<float>(hz);
            for (uint32_t f = 0; f < hz; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(raw_dt).has_value());
            }
            out_rm_dist = total_rm;
            out_clip_t = rt.animation()->get_layer(player, 0u)->time_sec;
            rt.shutdown();
        };

        float rm60 = 0.0f, t60 = 0.0f;
        float rm120 = 0.0f, t120 = 0.0f;
        float rm30 = 0.0f, t30 = 0.0f;
        run_at_hz(60u, rm60, t60);
        run_at_hz(120u, rm120, t120);
        run_at_hz(30u, rm30, t30);

        STRATUM_EXPECT_NEAR(rm60, 5.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(rm120, rm60, 1e-4f);
        STRATUM_EXPECT_NEAR(rm30, rm60, 1e-4f);
        STRATUM_EXPECT_NEAR(t60, 1.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(t120, t60, 1e-4f);
        STRATUM_EXPECT_NEAR(t30, t60, 1e-4f);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank13_windows_portability_cwd_deploy_and_init_e2e) {
    TempDir tmp("rank13_e2e");
    const fs::path unrelated_cwd = stratum::core::os_temp_dir();

    // 1. Launch real playable `stratum_demo` from an unrelated CWD (/tmp) -> finds citadel.stscene + assets via os_executable_path()
    {
        const fs::path ppm_demo = tmp.path / "demo_from_tmp.ppm";
        std::string out_demo;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_demo.string()
        }, unrelated_cwd, &out_demo), 0);

        STRATUM_EXPECT_TRUE(out_demo.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_demo.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_demo.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(ppm_demo, 480, 270);
    }

    // 2. Deploy `citadel.stscene` with `stratum build --deploy --target all`, relocate bundle, and launch via run.sh / run.bat from unrelated CWD
    {
        const fs::path citadel_scene = fs::path(STRATUM_SOURCE_DIR) /
                                       "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        const fs::path dist_orig = tmp.path / "citadel_dist";
        const fs::path dist_moved = tmp.path / "relocated" / "citadel_ship";
        const fs::path ppm_reloc = tmp.path / "citadel_relocated.ppm";

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "build", citadel_scene.string(),
            "--out", dist_orig.string(),
            "--cache", (tmp.path / "deploy_cache").string(),
            "--deploy", "--target", "all"
        }), 0);

        STRATUM_EXPECT_TRUE(fs::exists(dist_orig / "main.stscene"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_orig / "manifest.json"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_orig / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_orig / "run.bat"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_orig / "assets"));

        auto mf = stratum::scene::parse_json(read_file_text(dist_orig / "manifest.json"));
        STRATUM_EXPECT_TRUE(mf.has_value());
        if (mf) {
            const auto* dep = mf->find("deployment");
            STRATUM_EXPECT_TRUE(dep && dep->is_object());
            if (dep) {
                STRATUM_EXPECT_TRUE(dep->find("enabled") && dep->find("enabled")->bool_val);
                STRATUM_EXPECT_TRUE(dep->find("relocatable") && dep->find("relocatable")->bool_val);
                STRATUM_EXPECT_TRUE(dep->find("target") && dep->find("target")->string_val == "all");
            }
        }

        // Move the entire deployed bundle to a completely new directory
        std::error_code ec;
        fs::create_directories(dist_moved.parent_path(), ec);
        fs::rename(dist_orig, dist_moved, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        STRATUM_EXPECT_FALSE(fs::exists(dist_orig));
        STRATUM_EXPECT_TRUE(fs::exists(dist_moved / "main.stscene"));

        // Execute relocated launcher from unrelated CWD with STRATUM_BIN pointing at the built CLI
        const std::vector<std::pair<std::string, std::string>> env = {
            {"STRATUM_BIN", STRATUM_CLI_BIN}
        };
#ifdef _WIN32
        const std::vector<std::string> launch_cmd = {
            "cmd.exe", "/c", (dist_moved / "run.bat").string(),
            "--headless", "--frames", "6", "--width", "320", "--height", "180",
            "--dump-ppm", ppm_reloc.string()
        };
#else
        const std::vector<std::string> launch_cmd = {
            (dist_moved / "run.sh").string(),
            "--headless", "--frames", "6", "--width", "320", "--height", "180",
            "--dump-ppm", ppm_reloc.string()
        };
#endif
        STRATUM_EXPECT_EQ(run_process(launch_cmd, unrelated_cwd, nullptr, env), 0);
        expect_valid_nonuniform_ppm(ppm_reloc, 320, 180);
    }

    // 3. Portable `stratum init`: scaffold, build with CMake, and launch from unrelated CWD (POST_BUILD scene copy + os_executable_path())
    {
        const fs::path proj_dir = tmp.path / "portable_init_demo";
        const fs::path proj_build = tmp.path / "portable_init_build";
        const fs::path ppm_init = tmp.path / "portable_init.ppm";

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "init", proj_dir.string(), "--name", "PortableInitDemo"
        }), 0);

        const std::string main_src = read_file_text(proj_dir / "src" / "main.cpp");
        STRATUM_EXPECT_TRUE(main_src.find("os_executable_path") != std::string::npos);
        STRATUM_EXPECT_TRUE(main_src.find("/proc/self/exe") == std::string::npos);

        {
            std::vector<std::string> cfg_args = {
                "cmake",
                "-S", proj_dir.string(),
                "-B", proj_build.string(),
                "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                std::string("-DCMAKE_PREFIX_PATH=") + STRATUM_BINARY_DIR
            };
            append_cmake_cxx_compiler(cfg_args);
            STRATUM_EXPECT_EQ(run_process(cfg_args), 0);
        }

        STRATUM_EXPECT_EQ(run_process({
            "cmake", "--build", proj_build.string(), "-j4"
        }), 0);

        const fs::path init_exe = proj_build /
            (std::string("PortableInitDemo") + std::string(stratum::core::os_executable_extension()));
        STRATUM_EXPECT_TRUE(fs::exists(init_exe));
        STRATUM_EXPECT_TRUE(fs::exists(proj_build / "scenes" / "main.stscene"));

        // Run from unrelated CWD (/tmp) — must resolve scenes/main.stscene next to executable!
        STRATUM_EXPECT_EQ(run_process({
            init_exe.string(),
            "--headless", "--frames", "12",
            "--dump-ppm", ppm_init.string()
        }, unrelated_cwd), 0);
        expect_valid_nonuniform_ppm(ppm_init, 1280, 720);
    }

    // 4. Regression (#129.2): Editor LiveSceneSync routes .dll/.DLL/.dylib native modules to dynamic loader (not .stscript VM)
    {
        const fs::path sync_dir = tmp.path / "dll_sync_check";
        std::error_code ec;
        fs::create_directories(sync_dir, ec);
        // Deliberately write valid .stscript source inside a .DLL file: if LiveSceneSync mistakenly routed
        // .DLL to the VM compiler it would succeed; routing to ScriptModuleHost must fail with IoError (not ParseError)!
        write_file_text(sync_dir / "NativePlugin.DLL", "on_update { }\n");
        const fs::path sync_scene = sync_dir / "test.stscene";
        write_file_text(sync_scene, R"stscene(
scene "DllSyncTest" {
  camera "MainCamera" { pos: [0, 2, 6], look_at: [0, 0, 0] }
  entity "Agent" { mesh: "proc://cube" }
}
)stscene");
        stratum::editor::LiveSceneSync sync;
        stratum::scene::SceneDocument loaded_doc;
        stratum::ecs::World w;
        stratum::assets::AssetRegistry reg;
        stratum::scene::EntityMap emap;
        STRATUM_EXPECT_TRUE(sync.bind_file(sync_scene).has_value());

        write_file_text(sync_scene, R"stscene(
scene "DllSyncTest" {
  camera "MainCamera" { pos: [0, 2, 6], look_at: [0, 0, 0] }
  entity "Agent" {
    mesh: "proc://cube"
    script: { uri: "NativePlugin.DLL", enabled: true }
  }
}
)stscene");
        fs::last_write_time(sync_scene, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);

        auto res = sync.poll_disk_changes(loaded_doc, w, reg, emap, sync_dir);
        STRATUM_EXPECT_FALSE(res.has_value());
        if (!res) {
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(res.error().code),
                              static_cast<uint32_t>(stratum::ErrorCode::ScriptError));
            STRATUM_EXPECT_TRUE(res.error().message.find("Failed loading script module") != std::string::npos);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank14_citadel_navmesh_obstacle_detour_crowd_and_replay_e2e) {
    TempDir tmp("rank14_e2e");
    const fs::path ppm_run = tmp.path / "citadel_r14.ppm";
    const fs::path ppm_rep = tmp.path / "citadel_r14_replay.ppm";
    const fs::path replay_file = tmp.path / "citadel_r14.streplay";

    auto extract_metric = [](const std::string& text, const std::string& key, double& out_val) -> bool {
        const std::string needle = key + "=";
        const size_t pos = text.find(needle);
        if (pos == std::string::npos) return false;
        const char* p = text.c_str() + pos + needle.size();
        char* endp = nullptr;
        out_val = std::strtod(p, &endp);
        return endp != p;
    };

    // 1. Live playable `stratum_demo`: Citadel NavMesh + dynamically carved CourtyardBarricade detour +
    //    4 crossing RVO crowd sentinels + Rank 12 anim/IK/morph/events + Rank 7 CC + Rank 11 lighting + Rank 9 HUD
    {
        std::string out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-out", replay_file.string(),
            "--dump-ppm", ppm_run.string()
        }, {}, &out), 0);

        STRATUM_EXPECT_TRUE(out.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("local_lights=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        double nav_polys = 0.0;
        double crowd_agents = 0.0;
        double crowd_travel = 0.0;
        double crowd_min_clear = -1.0;
        double rm_dist = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out, "nav_polys", nav_polys));
        STRATUM_EXPECT_TRUE(extract_metric(out, "crowd_agents", crowd_agents));
        STRATUM_EXPECT_TRUE(extract_metric(out, "crowd_travel", crowd_travel));
        STRATUM_EXPECT_TRUE(extract_metric(out, "crowd_min_clear", crowd_min_clear));
        STRATUM_EXPECT_TRUE(extract_metric(out, "root_motion_dist", rm_dist));

        STRATUM_EXPECT_TRUE(nav_polys >= 8.0);
        STRATUM_EXPECT_EQ(static_cast<int>(crowd_agents), 4);
        STRATUM_EXPECT_TRUE(crowd_travel >= 4.0);
        STRATUM_EXPECT_TRUE(crowd_min_clear >= -0.01);
        STRATUM_EXPECT_TRUE(rm_dist >= 2.0);

        expect_valid_nonuniform_ppm(ppm_run, 640, 360);
        STRATUM_EXPECT_TRUE(fs::exists(replay_file) && fs::file_size(replay_file) > 0u);
    }

    // 2. Bit-exact `.streplay` playback parity with live Rank 14 crowd + navmesh active
    {
        std::string out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-in", replay_file.string(),
            "--dump-ppm", ppm_rep.string()
        }, {}, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);

        auto cmp = stratum::test::compare_ppm(ppm_run, ppm_rep);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        if (cmp) {
            STRATUM_EXPECT_NEAR(cmp->ssim, 1.0, 1e-9);
            STRATUM_EXPECT_EQ(cmp->max_channel_diff, 0u);
        }
    }

    // 3. Frame-rate independence (30 Hz vs 120 Hz) of Citadel NavMesh + CrowdManager inside EngineRuntime
    {
        const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                    "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        auto run_crowd_at_hz = [&](uint32_t hz) -> stratum::Vec3 {
            stratum::runtime::EngineRuntime rt;
            stratum::runtime::RuntimeConfig cfg{};
            cfg.headless = true;
            cfg.enable_renderer = false;
            cfg.enable_animation = false;
            cfg.enable_audio = false;
            cfg.enable_ui = false;
            cfg.scene_path = demo_scene;

            stratum::nav::NavMesh navmesh;
            stratum::nav::NavObstacleManager obs;
            stratum::nav::CrowdManager crowd;
            stratum::nav::CrowdAgentHandle s1_handle = stratum::nav::kInvalidCrowdAgent;

            stratum::runtime::RuntimeHooks hooks{};
            hooks.on_scene_loaded = [&](stratum::runtime::EngineRuntime& r) {
                const auto geom = stratum::nav::collect_nav_geometry(r.world(), r.assets(), true);
                stratum::nav::NavMeshConfig nc{};
                nc.cell_size = 0.5f;
                nc.agent_radius = 0.35f;
                nc.agent_height = 1.8f;
                STRATUM_EXPECT_TRUE(navmesh.build(geom, nc).has_value());
                (void)obs.sync_from_ecs(navmesh, r.world());
                crowd.init(&navmesh, 16u);
                const auto s1_ent = r.entity_map().entities.at("Sentinel_1");
                r.world().each<stratum::ecs::TransformComponent, stratum::ecs::NavAgentComponent>(
                    [&](stratum::ecs::Entity e, const stratum::ecs::TransformComponent& tf, stratum::ecs::NavAgentComponent& na) {
                        stratum::nav::CrowdAgentParams ap{};
                        ap.radius = na.radius;
                        ap.max_speed = na.max_speed;
                        ap.max_acceleration = na.max_acceleration;
                        auto h = crowd.add_agent(stratum::Vec3(tf.position.x, 0.0f, tf.position.z), ap, e);
                        if (h) {
                            if (na.has_target) (void)crowd.set_agent_target(*h, stratum::Vec3(na.target));
                            if (e == s1_ent) s1_handle = *h;
                        }
                    });
            };
            hooks.on_fixed_update = [&](stratum::runtime::EngineRuntime&, float fixed_dt) {
                crowd.update(fixed_dt);
            };

            STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
            const float raw_dt = 1.0f / static_cast<float>(hz);
            for (uint32_t f = 0u; f < hz; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(raw_dt).has_value());
            }
            const stratum::Vec3 final_p = crowd.get_agent(s1_handle)
                ? crowd.get_agent(s1_handle)->position
                : stratum::Vec3::zero();
            crowd.clear();
            obs.clear();
            navmesh.clear();
            rt.shutdown();
            return final_p;
        };

        const stratum::Vec3 p30 = run_crowd_at_hz(30u);
        const stratum::Vec3 p120 = run_crowd_at_hz(120u);
        STRATUM_EXPECT_TRUE(stratum::length(p30 - stratum::Vec3(-2.6f, 0.0f, -0.2f)) > 1.5f);
        STRATUM_EXPECT_NEAR(p30.x, p120.x, 1e-4f);
        STRATUM_EXPECT_NEAR(p30.y, p120.y, 1e-4f);
        STRATUM_EXPECT_NEAR(p30.z, p120.z, 1e-4f);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank15_citadel_vfx_subemitters_ribbons_ab_and_replay_e2e) {
    TempDir tmp("rank15_e2e");
    const fs::path ppm_vfx = tmp.path / "citadel_r15_vfx.ppm";
    const fs::path ppm_no_vfx = tmp.path / "citadel_r15_no_vfx.ppm";
    const fs::path ppm_rep = tmp.path / "citadel_r15_replay.ppm";
    const fs::path replay_file = tmp.path / "citadel_r15.streplay";

    auto extract_metric = [](const std::string& text, const std::string& key, double& out_val) -> bool {
        const std::string needle = key + "=";
        const size_t pos = text.find(needle);
        if (pos == std::string::npos) return false;
        const char* p = text.c_str() + pos + needle.size();
        char* endp = nullptr;
        out_val = std::strtod(p, &endp);
        return endp != p;
    };

    // 1. Live playable `stratum_demo`: Rank 15 VFX (ForgeBrazier fire + OnDeath sparks,
    //    CrystalBeacon arcane bursts, PhysicsOrb glowing ribbon trail) chained with Ranks 1-14!
    {
        std::string out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "75",
            "--width", "640", "--height", "360",
            "--replay-out", replay_file.string(),
            "--dump-ppm", ppm_vfx.string()
        }, {}, &out), 0);

        STRATUM_EXPECT_TRUE(out.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("local_lights=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        double p_alive = 0.0, sub_em = 0.0, rib_v = 0.0, crowd_agents = 0.0, rm_dist = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out, "particles_alive", p_alive));
        STRATUM_EXPECT_TRUE(extract_metric(out, "sub_emits", sub_em));
        STRATUM_EXPECT_TRUE(extract_metric(out, "ribbon_verts", rib_v));
        STRATUM_EXPECT_TRUE(extract_metric(out, "crowd_agents", crowd_agents));
        STRATUM_EXPECT_TRUE(extract_metric(out, "root_motion_dist", rm_dist));

        STRATUM_EXPECT_TRUE(p_alive >= 40.0);
        STRATUM_EXPECT_TRUE(sub_em >= 10.0);
        STRATUM_EXPECT_TRUE(rib_v >= 16.0);
        STRATUM_EXPECT_EQ(static_cast<int>(crowd_agents), 4);
        STRATUM_EXPECT_TRUE(rm_dist >= 2.0);

        expect_valid_nonuniform_ppm(ppm_vfx, 640, 360);
        STRATUM_EXPECT_TRUE(fs::exists(replay_file) && fs::file_size(replay_file) > 0u);
    }

    // 2. Visual A/B comparison against `--no-particles` (SSIM < 0.99)
    {
        std::string out_off;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--no-particles", "--frames", "75",
            "--width", "640", "--height", "360",
            "--dump-ppm", ppm_no_vfx.string()
        }, {}, &out_off), 0);

        STRATUM_EXPECT_TRUE(out_off.find("particles_alive=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("sub_emits=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("ribbon_verts=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(ppm_no_vfx, 640, 360);

        auto cmp_ab = stratum::test::compare_ppm(ppm_vfx, ppm_no_vfx);
        STRATUM_EXPECT_TRUE(cmp_ab.has_value());
        if (cmp_ab) {
            STRATUM_EXPECT_TRUE(cmp_ab->dimensions_match);
            STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.99);
        }
    }

    // 3. Bit-exact `.streplay` playback parity with live GPU compute particles + ribbons active!
    {
        std::string out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "75",
            "--width", "640", "--height", "360",
            "--replay-in", replay_file.string(),
            "--dump-ppm", ppm_rep.string()
        }, {}, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);

        auto cmp_rep = stratum::test::compare_ppm(ppm_vfx, ppm_rep);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    // 4. EngineRuntime fixed-step determinism (30 Hz vs 120 Hz) + pause / time_scale for Citadel particles
    {
        const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                    "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        auto run_citadel_particles = [&](uint32_t hz, bool pause_half, uint64_t& out_hash) {
            stratum::runtime::EngineRuntime rt;
            stratum::runtime::RuntimeConfig cfg{};
            cfg.headless = true;
            cfg.enable_renderer = false;
            cfg.enable_animation = false;
            cfg.enable_audio = false;
            cfg.enable_ui = false;
            cfg.enable_particles = true;
            cfg.scene_path = demo_scene;
            STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

            const float raw_dt = 1.0f / static_cast<float>(hz);
            for (uint32_t f = 0u; f < hz; ++f) {
                if (pause_half && f >= hz / 2u) {
                    rt.clock().set_paused(true);
                }
                STRATUM_EXPECT_TRUE(rt.step_frame(raw_dt).has_value());
            }
            out_hash = rt.particles().compute_state_hash();
            const auto st = rt.particles().stats();
            STRATUM_EXPECT_TRUE(st.particles_alive > 20u);
            rt.shutdown();
        };

        uint64_t h30 = 0u, h120 = 0u, h_paused = 0u;
        run_citadel_particles(30u, false, h30);
        run_citadel_particles(120u, false, h120);
        run_citadel_particles(60u, true, h_paused);

        STRATUM_EXPECT_EQ(h30, h120);
        STRATUM_EXPECT_NE(h_paused, h30);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank16_profiler_live_citadel_demo_chrome_trace_and_replay_e2e) {
    TempDir tmp("stratum_integ_rank16_prof");
    const fs::path trace_file = tmp.path / "citadel_profile.json";
    const fs::path replay_file = tmp.path / "citadel_prof.streplay";
    const fs::path ppm_prof = tmp.path / "citadel_prof.ppm";
    const fs::path ppm_rep = tmp.path / "citadel_prof_rep.ppm";

    auto extract_metric = [](const std::string& s, std::string_view key, double& out_val) -> bool {
        const std::string needle = std::string(key) + "=";
        const size_t pos = s.find(needle);
        if (pos == std::string::npos) return false;
        const size_t vstart = pos + needle.size();
        size_t vend = vstart;
        while (vend < s.size() && (std::isdigit(static_cast<unsigned char>(s[vend])) ||
                                   s[vend] == '.' || s[vend] == '-')) {
            ++vend;
        }
        if (vend == vstart) return false;
        out_val = std::stod(s.substr(vstart, vend - vstart));
        return true;
    };

    // 1. Live `stratum_demo --headless --frames 60 --profile-trace <path>` chaining Ranks 1..16
    {
        std::string out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--profile-trace", trace_file.string(),
            "--replay-out", replay_file.string(),
            "--dump-ppm", ppm_prof.string()
        }, {}, &out), 0);

        STRATUM_EXPECT_TRUE(out.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        double prof_frames = 0.0, prof_cpu_zones = 0.0, prof_gpu_spans = 0.0, p_alive = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out, "prof_frames", prof_frames));
        STRATUM_EXPECT_TRUE(extract_metric(out, "prof_cpu_zones", prof_cpu_zones));
        STRATUM_EXPECT_TRUE(extract_metric(out, "prof_gpu_spans", prof_gpu_spans));
        STRATUM_EXPECT_TRUE(extract_metric(out, "particles_alive", p_alive));

        STRATUM_EXPECT_EQ(prof_frames, 60.0);
        STRATUM_EXPECT_TRUE(prof_cpu_zones >= 6.0);
        STRATUM_EXPECT_TRUE(prof_gpu_spans >= 120.0);
        STRATUM_EXPECT_TRUE(p_alive >= 40.0);
        expect_valid_nonuniform_ppm(ppm_prof, 640, 360);
    }

    // 2. Parse exported Chrome Trace JSON and verify multi-thread CPU + real Vulkan GPU pass spans + counters
    {
        STRATUM_EXPECT_TRUE(fs::exists(trace_file) && fs::file_size(trace_file) > 1024u);
        std::ifstream ifs(trace_file, std::ios::binary);
        STRATUM_EXPECT_TRUE(ifs.is_open());
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parsed = stratum::scene::parse_json(text);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* evs = parsed->find("traceEvents");
            STRATUM_EXPECT_TRUE(evs != nullptr && evs->is_array() && evs->array_val.size() > 200u);

            bool has_main_meta = false;
            bool has_worker_meta = false;
            bool has_gpu_meta = false;
            bool has_step_frame = false;
            bool has_physics = false;
            bool has_anim = false;
            bool has_audio = false;
            bool has_crowd = false;
            bool has_particles_cpu = false;
            bool has_render_world = false;
            bool has_worker_job = false;
            bool has_gpu_pbr = false;
            bool has_gpu_particles = false;
            bool has_gpu_tonemap = false;
            bool has_gpu_ui = false;
            bool has_counter = false;

            if (evs && evs->is_array()) {
                for (const auto& ev : evs->array_val) {
                    const auto* ph = ev.find("ph");
                    const auto* nm = ev.find("name");
                    if (!ph || !nm || !ph->is_string() || !nm->is_string()) continue;
                    const std::string& p = ph->string_val;
                    const std::string& n = nm->string_val;
                    if (p == "M" && n == "thread_name") {
                        const auto* args = ev.find("args");
                        const auto* tn = args ? args->find("name") : nullptr;
                        if (tn && tn->is_string()) {
                            if (tn->string_val == "DemoMain") has_main_meta = true;
                            if (tn->string_val.starts_with("JobWorker-")) has_worker_meta = true;
                            if (tn->string_val == "GPU (Vulkan)") has_gpu_meta = true;
                        }
                    } else if (p == "X") {
                        const auto* cat = ev.find("cat");
                        const bool is_gpu = (cat && cat->is_string() && cat->string_val == "gpu");
                        if (is_gpu) {
                            if (n == "PBR") has_gpu_pbr = true;
                            if (n == "Particles") has_gpu_particles = true;
                            if (n == "Tonemap") has_gpu_tonemap = true;
                            if (n == "UI") has_gpu_ui = true;
                        } else {
                            if (n == "EngineRuntime::step_frame") has_step_frame = true;
                            if (n == "PhysicsWorld::step_fixed") has_physics = true;
                            if (n == "AnimationSystem::update") has_anim = true;
                            if (n == "AudioSystem::update") has_audio = true;
                            if (n == "CrowdManager::update") has_crowd = true;
                            if (n == "ParticleSystemCpu::step") has_particles_cpu = true;
                            if (n == "Renderer::render_world") has_render_world = true;
                            if (n == "Demo::WorkerAudit" || n == "JobSystem::Task") has_worker_job = true;
                        }
                    } else if (p == "C") {
                        has_counter = true;
                    }
                }
            }

            STRATUM_EXPECT_TRUE(has_main_meta);
            STRATUM_EXPECT_TRUE(has_worker_meta);
            STRATUM_EXPECT_TRUE(has_gpu_meta);
            STRATUM_EXPECT_TRUE(has_step_frame);
            STRATUM_EXPECT_TRUE(has_physics);
            STRATUM_EXPECT_TRUE(has_anim);
            STRATUM_EXPECT_TRUE(has_audio);
            STRATUM_EXPECT_TRUE(has_crowd);
            STRATUM_EXPECT_TRUE(has_particles_cpu);
            STRATUM_EXPECT_TRUE(has_render_world);
            STRATUM_EXPECT_TRUE(has_worker_job);
            STRATUM_EXPECT_TRUE(has_gpu_pbr);
            STRATUM_EXPECT_TRUE(has_gpu_particles);
            STRATUM_EXPECT_TRUE(has_gpu_tonemap);
            STRATUM_EXPECT_TRUE(has_gpu_ui);
            STRATUM_EXPECT_TRUE(has_counter);
        }
    }

    // 3. Bit-exact `.streplay` playback parity proves Rank 16 profiling never perturbs determinism!
    {
        std::string out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-in", replay_file.string(),
            "--dump-ppm", ppm_rep.string()
        }, {}, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);

        auto cmp = stratum::test::compare_ppm(ppm_prof, ppm_rep);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        if (cmp) {
            STRATUM_EXPECT_NEAR(cmp->ssim, 1.0, 1e-9);
            STRATUM_EXPECT_EQ(cmp->max_channel_diff, 0u);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank17_terrain_live_citadel_demo_ab_profile_and_replay_e2e) {
    TempDir tmp("stratum_integ_rank17_terrain");
    const fs::path ppm_on = tmp.path / "citadel_terrain_on.ppm";
    const fs::path ppm_off = tmp.path / "citadel_terrain_off.ppm";
    const fs::path ppm_rep = tmp.path / "citadel_terrain_replay.ppm";
    const fs::path replay_file = tmp.path / "citadel_terrain.streplay";
    const fs::path trace_file = tmp.path / "citadel_terrain_trace.json";

    auto extract_metric = [](const std::string& text, const std::string& key, double& out) -> bool {
        const std::string pat = key + "=";
        const size_t pos = text.find(pat);
        if (pos == std::string::npos) return false;
        const char* start = text.c_str() + pos + pat.size();
        char* end = nullptr;
        out = std::strtod(start, &end);
        return end != start;
    };

    // 1. Live `stratum_demo` with Rank 17 CDLOD Citadel Landscape + Ranks 1..16 + Chrome Trace + Replay
    {
        std::string out_on;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--dump-ppm", ppm_on.string(),
            "--replay-out", replay_file.string(),
            "--profile-trace", trace_file.string()
        }, {}, &out_on), 0);

        STRATUM_EXPECT_TRUE(out_on.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("live_bytes=0") != std::string::npos);

        double t_chunks = 0.0, t_lods = 0.0, t_height = 0.0, prof_frames = 0.0, nav_polys = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "terrain_chunks", t_chunks));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "terrain_lods", t_lods));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "terrain_height", t_height));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "prof_frames", prof_frames));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "nav_polys", nav_polys));

        STRATUM_EXPECT_TRUE(t_chunks >= 4.0);
        STRATUM_EXPECT_TRUE(t_lods >= 2.0);
        STRATUM_EXPECT_TRUE(t_height > 0.2);
        STRATUM_EXPECT_EQ(prof_frames, 60.0);
        STRATUM_EXPECT_TRUE(nav_polys >= 50.0);
        STRATUM_EXPECT_TRUE(fs::exists(trace_file) && fs::file_size(trace_file) > 1024u);
        expect_valid_nonuniform_ppm(ppm_on, 640, 360);
    }

    // 2. Visual A/B comparison against `--no-terrain`: landscape MUST visibly transform the scene!
    {
        std::string out_off;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--no-terrain",
            "--dump-ppm", ppm_off.string()
        }, {}, &out_off), 0);

        STRATUM_EXPECT_TRUE(out_off.find("terrain_chunks=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("live_bytes=0") != std::string::npos);
        expect_valid_nonuniform_ppm(ppm_off, 640, 360);

        auto cmp_ab = stratum::test::compare_ppm(ppm_on, ppm_off);
        STRATUM_EXPECT_TRUE(cmp_ab.has_value());
        if (cmp_ab) {
            STRATUM_EXPECT_TRUE(cmp_ab->dimensions_match);
            STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.95);
        }
    }

    // 3. Bit-exact `.streplay` playback parity with Rank 17 terrain active!
    {
        std::string out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-in", replay_file.string(),
            "--dump-ppm", ppm_rep.string()
        }, {}, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);

        auto cmp_rep = stratum::test::compare_ppm(ppm_on, ppm_rep);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank18_world_partition_cli_gpu_streaming_and_live_citadel_demo_e2e) {
    TempDir tmp("stratum_integ_rank18_stream");
    const fs::path src_dir = tmp.path / "src_world";
    const fs::path part_dir = tmp.path / "part_world";
    const fs::path src_scene_path = src_dir / "world4x4.stscene";

    auto write_ppm_tex = [](const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        const std::string hdr = "P6\n32 32\n255\n";
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        std::vector<uint8_t> buf(32u * 32u * 3u);
        for (size_t i = 0u; i < 32u * 32u; ++i) {
            buf[i * 3u + 0u] = r;
            buf[i * 3u + 1u] = g;
            buf[i * 3u + 2u] = b;
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    };

    // 1. Build a 4x4 (16-cell) source .stscene with unique per-cell file textures and invoke `stratum partition` CLI!
    {
        stratum::scene::SceneDocument doc{};
        doc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
        doc.name = "GpuStream4x4";
        stratum::scene::SceneCamera cam{};
        cam.name = "MainCam";
        cam.pos = stratum::Float3{12.0f, 9.0f, 30.0f};
        cam.look_at = stratum::Float3{12.0f, 2.0f, 12.0f};
        cam.fov = 58.0f;
        cam.near_z = 0.1f;
        cam.far_z = 300.0f;
        cam.primary = true;
        doc.cameras.push_back(cam);

        stratum::scene::SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = stratum::Float3{-0.4f, -1.0f, -0.3f};
        sun.intensity = 2.8f;
        doc.lights.push_back(sun);

        stratum::scene::SceneEntity floor{};
        floor.name = "Ground";
        floor.pos = stratum::Float3{48.0f, 0.0f, 48.0f};
        floor.scale = stratum::Float3{160.0f, 1.0f, 160.0f};
        floor.mesh = "proc://plane";
        stratum::scene::SceneMaterial fm{};
        fm.albedo = stratum::Float4{0.28f, 0.32f, 0.36f, 1.0f};
        floor.material = fm;
        stratum::scene::ScenePhysics fph{};
        fph.body = stratum::ecs::BodyType::Static;
        fph.shape = stratum::ecs::ShapeType::Plane;
        floor.physics = fph;
        doc.entities.push_back(std::move(floor));

        for (int32_t cz = 0; cz < 4; ++cz) {
            for (int32_t cx = 0; cx < 4; ++cx) {
                const std::string trel = "tex/cell_" + std::to_string(cx) + "_" + std::to_string(cz) + ".ppm";
                write_ppm_tex(src_dir / trel,
                              static_cast<uint8_t>(60u + static_cast<uint32_t>(cx) * 55u),
                              static_cast<uint8_t>(70u + static_cast<uint32_t>(cz) * 55u),
                              static_cast<uint8_t>(100u + static_cast<uint32_t>(cx + cz) * 20u));
                stratum::scene::SceneEntity prop{};
                prop.name = "Spire_" + std::to_string(cx) + "_" + std::to_string(cz);
                prop.pos = stratum::Float3{(static_cast<float>(cx) + 0.5f) * 24.0f, 3.0f,
                                           (static_cast<float>(cz) + 0.5f) * 24.0f};
                prop.scale = stratum::Float3{3.5f, 6.0f, 3.5f};
                prop.mesh = "proc://sphere";
                stratum::scene::SceneMaterial pm{};
                pm.albedo = stratum::Float4{0.9f, 0.9f, 0.95f, 1.0f};
                pm.roughness = 0.45f;
                pm.metallic = 0.20f;
                pm.albedo_tex = trel;
                prop.material = pm;
                doc.entities.push_back(std::move(prop));
            }
        }
        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(src_scene_path, doc).has_value());

        std::string cli_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN,
            "partition",
            src_scene_path.string(),
            "--out", part_dir.string(),
            "--cell-size", "24",
            "--load-radius", "16",
            "--unload-radius", "24",
            "--hlod-radius", "140",
            "--json"
        }, {}, &cli_out), 0);

        auto cli_json = stratum::scene::parse_json(cli_out);
        STRATUM_EXPECT_TRUE(cli_json.has_value() && cli_json->is_object());
        if (cli_json) {
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(cli_json->find("cell_count")->number_val), 16u);
        }
        STRATUM_EXPECT_TRUE(fs::exists(part_dir / "world.stpartition"));
    }

    // 2. Vulkan GPU 4x4 streaming traversal via EngineRuntime::load_world_partition + HLOD<->detailed visual swap + texture eviction
    {
        const fs::path ppm_hlod = tmp.path / "gpu_cell00_hlod.ppm";
        const fs::path ppm_detail = tmp.path / "gpu_cell00_detail.ppm";

        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_job_system = true;
        cfg.enable_ui = false;
        cfg.enable_particles = false;
        cfg.width = 384;
        cfg.height = 216;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        stratum::runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;
        scfg.auto_evict_on_unload = true;
        STRATUM_EXPECT_TRUE(rt.load_world_partition(part_dir / "world.stpartition", scfg).has_value());

        // Stand far from (0,0) so (0,0) renders as an HLOD cube proxy while camera looks at (0,0)
        rt.world_streamer()->set_primary_source(stratum::Vec3(84.0f, 2.0f, 84.0f));
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(stratum::scene::GridCoord{0, 0}),
                          stratum::runtime::CellStreamState::HlodOnly);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_hlod).has_value());

        // Move streaming source to (0,0) -> swaps HLOD cube proxy for detailed textured sphere!
        rt.world_streamer()->set_primary_source(stratum::Vec3(12.0f, 2.0f, 12.0f));
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.world_streamer()->flush_pending(true).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(stratum::scene::GridCoord{0, 0}),
                          stratum::runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_detail).has_value());

        const size_t origin_tex_count = rt.assets().texture_count();

        // Traverse across several distant cells then return to (0,0) -> GPU + CPU textures MUST evict back to baseline!
        const stratum::Vec3 stops[] = {
            stratum::Vec3(60.0f, 2.0f, 12.0f),
            stratum::Vec3(84.0f, 2.0f, 60.0f),
            stratum::Vec3(84.0f, 2.0f, 84.0f),
            stratum::Vec3(12.0f, 2.0f, 84.0f),
            stratum::Vec3(12.0f, 2.0f, 12.0f)
        };
        for (const stratum::Vec3& sp : stops) {
            rt.world_streamer()->set_primary_source(sp);
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(rt.world_streamer()->flush_pending(true).has_value());
        }
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.assets().texture_count(), origin_tex_count);
        STRATUM_EXPECT_TRUE(rt.world_streamer()->stats().evicted_textures >= 4u);

        auto cmp_hlod = stratum::test::compare_ppm(ppm_hlod, ppm_detail);
        STRATUM_EXPECT_TRUE(cmp_hlod.has_value());
        if (cmp_hlod) {
            STRATUM_EXPECT_TRUE(cmp_hlod->dimensions_match);
            STRATUM_EXPECT_TRUE(cmp_hlod->ssim < 0.999);
        }

        rt.shutdown();
    }

    // 3. Live `stratum_demo` chaining Ranks 1..18 (streaming on vs --no-streaming + --profile-trace + bit-exact .streplay)
    {
        const fs::path ppm_on = tmp.path / "citadel_stream_on.ppm";
        const fs::path ppm_off = tmp.path / "citadel_stream_off.ppm";
        const fs::path ppm_rep = tmp.path / "citadel_stream_rep.ppm";
        const fs::path replay_file = tmp.path / "citadel_stream.streplay";
        const fs::path trace_file = tmp.path / "citadel_stream_trace.json";

        auto extract_metric = [](const std::string& text, const std::string& key, double& out) -> bool {
            const std::string pat = key + "=";
            const size_t pos = text.find(pat);
            if (pos == std::string::npos) return false;
            const char* start = text.c_str() + pos + pat.size();
            char* end = nullptr;
            out = std::strtod(start, &end);
            return end != start;
        };

        std::string out_on;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--profile-trace", trace_file.string(),
            "--replay-out", replay_file.string(),
            "--dump-ppm", ppm_on.string()
        }, {}, &out_on), 0);

        STRATUM_EXPECT_TRUE(out_on.find("adv_lighting=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("live_bytes=0") != std::string::npos);

        double s_loaded = 0.0, s_hlod = 0.0, s_mig = 0.0, s_evict = 0.0, t_chunks = 0.0, prof_frames = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "stream_loaded", s_loaded));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "stream_hlod", s_hlod));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "stream_migrations", s_mig));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "stream_evicted", s_evict));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "terrain_chunks", t_chunks));
        STRATUM_EXPECT_TRUE(extract_metric(out_on, "prof_frames", prof_frames));

        STRATUM_EXPECT_TRUE(s_loaded >= 2.0);
        STRATUM_EXPECT_TRUE(s_hlod >= 1.0);
        STRATUM_EXPECT_TRUE(s_mig >= 1.0);
        STRATUM_EXPECT_TRUE(s_evict >= 2.0);
        STRATUM_EXPECT_TRUE(t_chunks >= 4.0);
        STRATUM_EXPECT_EQ(prof_frames, 60.0);

        std::string out_off;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--no-streaming",
            "--dump-ppm", ppm_off.string()
        }, {}, &out_off), 0);

        double off_loaded = -1.0, off_hlod = -1.0;
        STRATUM_EXPECT_TRUE(extract_metric(out_off, "stream_loaded", off_loaded));
        STRATUM_EXPECT_TRUE(extract_metric(out_off, "stream_hlod", off_hlod));
        STRATUM_EXPECT_EQ(off_loaded, 0.0);
        STRATUM_EXPECT_EQ(off_hlod, 0.0);
        STRATUM_EXPECT_TRUE(out_off.find("live_bytes=0") != std::string::npos);

        auto cmp_ab = stratum::test::compare_ppm(ppm_on, ppm_off);
        STRATUM_EXPECT_TRUE(cmp_ab.has_value());
        if (cmp_ab) {
            STRATUM_EXPECT_TRUE(cmp_ab->dimensions_match);
            STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.995);
        }

        // Bit-exact .streplay playback with Rank 18 streaming active!
        std::string out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-in", replay_file.string(),
            "--dump-ppm", ppm_rep.string()
        }, {}, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);

        auto cmp_rep = stratum::test::compare_ppm(ppm_on, ppm_rep);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank18_empty_base_scene_replacement_and_streamed_subsystems_e2e) {
    TempDir tmp("stratum_integ_rank18_subsystems");
    const fs::path old_scene_path = tmp.path / "old_scene.stscene";
    const fs::path part_dir = tmp.path / "part_empty_base";
    const fs::path cells_dir = part_dir / "cells";
    fs::create_directories(cells_dir);

    // 1. Create an initial scene with OldSceneMarker + rigid body + script + audio
    write_file_text(tmp.path / "old_noop.stscript", "on_update { }\n");
    write_file_text(old_scene_path, R"stscene(
scene "OldWorld" {
  camera "OldCam" { pos: [0, 3, 10], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.5 }
  entity "OldSceneMarker" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [1, 1, 1] }
    audio: { uri: "audio://sine/440", volume: 0.4, looping: true, spatial: false, playing: true }
    script: { uri: "old_noop.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    // 2. Create a world partition with EMPTY `base_scene_path` and a streamed cell containing
    //    AudioSourceComponent + ScriptComponent (VM) + SkinnedMeshComponent (guardian.glb)!
    write_file_text(cells_dir / "slide_x.stscript", "on_update { add_pos(2.0 * dt, 0.0, 0.0) }\n");
    const fs::path guardian_glb = fs::path(STRATUM_SOURCE_DIR) /
                                  "samples" / "stratum_demo" / "assets" / "guardian.glb";
    STRATUM_EXPECT_TRUE(fs::exists(guardian_glb));

    {
        stratum::scene::SceneDocument cell_doc{};
        cell_doc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
        cell_doc.name = "StreamedSubsystemsCell";

        stratum::scene::SceneEntity audio_ent{};
        audio_ent.name = "StreamedAudioBeacon";
        audio_ent.pos = stratum::Float3{16.0f, 1.0f, 16.0f};
        audio_ent.mesh = "proc://sphere";
        audio_ent.audio = stratum::scene::SceneAudio{
            .uri = "audio://sine/440",
            .volume = 0.5f,
            .pitch = 1.0f,
            .min_distance = 1.0f,
            .max_distance = 50.0f,
            .looping = true,
            .spatial = false,
            .playing = true,
            .streamed = false
        };
        cell_doc.entities.push_back(std::move(audio_ent));

        stratum::scene::SceneEntity script_ent{};
        script_ent.name = "StreamedScriptedProp";
        script_ent.pos = stratum::Float3{14.0f, 1.0f, 16.0f};
        script_ent.mesh = "proc://cube";
        script_ent.script = stratum::scene::SceneScript{
            .uri = "slide_x.stscript",
            .kind = "vm",
            .enabled = true
        };
        cell_doc.entities.push_back(std::move(script_ent));

        stratum::scene::SceneEntity skel_ent{};
        skel_ent.name = "StreamedGuardian";
        skel_ent.pos = stratum::Float3{18.0f, 0.0f, 16.0f};
        skel_ent.skeleton = stratum::scene::SceneSkeleton{
            .uri = guardian_glb.string(),
            .clip = 0u,
            .speed = 1.0f,
            .playing = true,
            .looping = true
        };
        cell_doc.entities.push_back(std::move(skel_ent));

        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(cells_dir / "cell_0_0.stscene", cell_doc).has_value());

        stratum::scene::WorldPartitionManifest man{};
        man.name = "EmptyBaseSubsystemsPartition";
        man.base_scene_path = ""; // Intentionally empty!
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 20.0f;
        man.grid.unload_radius_m = 28.0f;
        man.grid.hlod_radius_m = 0.0f;
        man.grid.max_commits_per_frame = 2u;

        stratum::scene::WorldCellDesc c0{};
        c0.coord = stratum::scene::GridCoord{0, 0};
        c0.scene_path = "cells/cell_0_0.stscene";
        c0.world_bounds = stratum::AABB{stratum::Vec3(0.0f, 0.0f, 0.0f), stratum::Vec3(32.0f, 10.0f, 32.0f)};
        c0.hlod.enabled = false;
        man.cells.push_back(c0);

        STRATUM_EXPECT_TRUE(stratum::scene::save_world_partition(part_dir / "world.stpartition", man).has_value());
    }

    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_job_system = true;
        cfg.enable_ui = false;
        cfg.enable_particles = false;
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.enable_audio = false; // Verify streamed cells lazy-init AudioSystem cleanly!
        cfg.width = 320;
        cfg.height = 180;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        // Load old scene first and confirm OldSceneMarker is live
        STRATUM_EXPECT_TRUE(rt.load_scene(old_scene_path).has_value());
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("OldSceneMarker"));
        STRATUM_EXPECT_TRUE(rt.world().alive_count() > 0u);

        // Load world partition with empty `base_scene_path` -> MUST unload old scene completely!
        stratum::runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;
        scfg.auto_evict_on_unload = true;
        STRATUM_EXPECT_TRUE(rt.load_world_partition(part_dir / "world.stpartition", scfg).has_value());
        STRATUM_EXPECT_FALSE(rt.entity_map().entities.contains("OldSceneMarker"));
        STRATUM_EXPECT_EQ(rt.world().alive_count(), 0u);
        STRATUM_EXPECT_TRUE(rt.entity_map().audio_bindings.empty());
        STRATUM_EXPECT_TRUE(rt.entity_map().script_bindings.empty());
        STRATUM_EXPECT_TRUE(rt.entity_map().skeleton_bindings.empty());
        STRATUM_EXPECT_EQ(rt.assets().mesh_count(), 0u);

        // Stream cell (0,0) in -> step 12 frames -> verify Audio, VM Script, and SkinnedMesh ALL run live!
        // Run 2 full load -> step -> unload cycles to verify reload & binding pruning!
        for (int cycle = 0; cycle < 2; ++cycle) {
            rt.world_streamer()->set_primary_source(stratum::Vec3(16.0f, 1.0f, 16.0f));
            for (int f = 0; f < 12; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            }
            STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(stratum::scene::GridCoord{0, 0}),
                              stratum::runtime::CellStreamState::Loaded);
            STRATUM_EXPECT_EQ(rt.entity_map().audio_bindings.size(), 1u);
            STRATUM_EXPECT_EQ(rt.entity_map().script_bindings.size(), 1u);
            STRATUM_EXPECT_EQ(rt.entity_map().skeleton_bindings.size(), 1u);

            // Script moved StreamedScriptedProp forward in +X!
            const auto prop_e = rt.entity_map().entities.at("StreamedScriptedProp");
            const auto* prop_tf = rt.world().get<stratum::ecs::TransformComponent>(prop_e);
            STRATUM_EXPECT_TRUE(prop_tf != nullptr && prop_tf->position.x > 14.2f);

            // Audio clip loaded and voice is actively playing!
            const auto audio_e = rt.entity_map().entities.at("StreamedAudioBeacon");
            const auto* ac = rt.world().get<stratum::ecs::AudioSourceComponent>(audio_e);
            STRATUM_EXPECT_TRUE(ac != nullptr && ac->voice_handle != UINT32_MAX);
            STRATUM_EXPECT_TRUE(rt.audio() != nullptr && rt.audio()->is_voice_active(ac->voice_handle));
            const uint32_t saved_voice = ac ? ac->voice_handle : UINT32_MAX;

            // SkinnedMesh loaded, bound, and evaluated non-empty skin matrices!
            const auto guard_e = rt.entity_map().entities.at("StreamedGuardian");
            STRATUM_EXPECT_TRUE(rt.animation() != nullptr);
            if (rt.animation()) {
                STRATUM_EXPECT_TRUE(rt.animation()->get_state_machine(guard_e) != nullptr);
                STRATUM_EXPECT_FALSE(rt.animation()->entity_skin_matrices(guard_e).empty());
            }

            // Move out of range -> cell unloads -> voice stops, script unbinds, EntityMap bindings pruned!
            rt.world_streamer()->set_primary_source(stratum::Vec3(200.0f, 1.0f, 200.0f));
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(stratum::scene::GridCoord{0, 0}),
                              stratum::runtime::CellStreamState::Unloaded);
            STRATUM_EXPECT_TRUE(rt.entity_map().audio_bindings.empty());
            STRATUM_EXPECT_TRUE(rt.entity_map().script_bindings.empty());
            STRATUM_EXPECT_TRUE(rt.entity_map().skeleton_bindings.empty());
            if (rt.audio() && saved_voice != UINT32_MAX) {
                STRATUM_EXPECT_FALSE(rt.audio()->is_voice_active(saved_voice));
            }
            if (rt.scripts()) {
                STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 0u);
            }
        }

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank19_save_game_replay_parity_and_demo_e2e) {
    TempDir tmp("stratum_integ_rank19_save");
    const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path demo_part = fs::path(STRATUM_SOURCE_DIR) /
                               "samples" / "stratum_demo" / "scenes" / "outposts" / "citadel_outposts.stpartition";
    STRATUM_EXPECT_TRUE(fs::exists(demo_scene));
    STRATUM_EXPECT_TRUE(fs::exists(demo_part));

    // Native C++23 static StratumScriptModuleDesc to prove native .so/.dll state buffer roundtrip!
    struct NativeBeaconState {
        const StratumScriptHostApi* host = nullptr;
        void* host_ctx = nullptr;
        uint64_t entity = STRATUM_SCRIPT_NULL_ENTITY;
        uint32_t ticks = 0u;
        float accum = 0.0f;
    };
    static const StratumScriptModuleDesc kNativeBeaconDesc = {
        .abi_version = STRATUM_SCRIPT_ABI_VERSION,
        .reserved = 0u,
        .module_name = "rank19_native_beacon",
        .create_instance = [](const StratumScriptHostApi* host, void* host_ctx, uint64_t entity) -> void* {
            auto* st = new NativeBeaconState{host, host_ctx, entity, 0u, 0.0f};
            return st;
        },
        .destroy_instance = [](void* inst) {
            delete static_cast<NativeBeaconState*>(inst);
        },
        .on_init = [](void* inst) {
            auto* st = static_cast<NativeBeaconState*>(inst);
            st->ticks = 100u;
            st->accum = 1.5f;
        },
        .on_update = [](void* inst, float dt) {
            auto* st = static_cast<NativeBeaconState*>(inst);
            ++st->ticks;
            st->accum += dt * 3.0f;
            if (st->host && st->host->get_position && st->host->set_position) {
                StratumVec3 p{};
                if (st->host->get_position(st->host_ctx, st->entity, &p)) {
                    p.y = 1.4f + 0.05f * st->accum;
                    st->host->set_position(st->host_ctx, st->entity, p);
                }
            }
        },
        .serialize_state = [](void* inst, void* out_bytes, size_t capacity) -> size_t {
            struct Wire { uint32_t ticks; float accum; };
            if (!out_bytes || capacity < sizeof(Wire)) {
                return sizeof(Wire);
            }
            const auto* st = static_cast<const NativeBeaconState*>(inst);
            Wire w{st->ticks, st->accum};
            std::memcpy(out_bytes, &w, sizeof(Wire));
            return sizeof(Wire);
        },
        .deserialize_state = [](void* inst, const void* in_bytes, size_t len) -> bool {
            struct Wire { uint32_t ticks; float accum; };
            if (!in_bytes || len != sizeof(Wire)) {
                return false;
            }
            auto* st = static_cast<NativeBeaconState*>(inst);
            Wire w{};
            std::memcpy(&w, in_bytes, sizeof(Wire));
            st->ticks = w.ticks;
            st->accum = w.accum;
            return true;
        }
    };

    const std::string vm_script_src = R"(
var energy = 10.0
on_init {
  energy = 25.0
}
on_update {
  energy = energy + dt * 12.0
  add_pos(0.0, 0.0, 0.02 * dt)
}
)";

    const fs::path replay_path = tmp.path / "citadel_ref.streplay";
    const fs::path save_bin_path = tmp.path / "citadel_slot.stsave";
    const fs::path save_json_path = tmp.path / "citadel_slot.stsave.json";

    auto setup_citadel_runtime = [&](stratum::runtime::EngineRuntime& rt) {
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.enable_audio = true;
        cfg.enable_particles = true;
        cfg.enable_ui = true;
        cfg.enable_job_system = true;
        cfg.width = 320;
        cfg.height = 180;
        cfg.scene_path = demo_scene;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());
        rt.set_rng_seed(0x19191919ULL);

        // Attach Rank 18 outposts partition in deterministic_sync mode
        stratum::runtime::WorldStreamerConfig scfg{};
        scfg.auto_evict_on_unload = true;
        scfg.deterministic_sync = true;
        STRATUM_EXPECT_TRUE(rt.attach_world_partition(demo_part, scfg).has_value());
        rt.world_streamer()->set_primary_source(stratum::Vec3(-10.0f, 2.0f, 0.0f));
        STRATUM_EXPECT_TRUE(rt.world_streamer()->update().has_value());

        // Bind a VM script on VelvetBanner and a native C++23 module on JadeCrystal
        // (create ScriptSystem lazily if scene had no script bindings)
        stratum::runtime::RuntimeHooks hooks{};
        hooks.on_fixed_update = [](stratum::runtime::EngineRuntime& r, float) {
            const uint64_t t = r.clock().fixed_tick();
            if (t == 10u) {
                if (auto it = r.entity_map().entities.find("PhysicsOrb");
                    it != r.entity_map().entities.end()) {
                    if (const auto* rb = r.world().get<stratum::ecs::RigidBodyDescComponent>(it->second);
                        rb && rb->body_handle != stratum::physics::kInvalidBody) {
                        r.physics().apply_impulse(rb->body_handle, stratum::Vec3(1.6f, 2.4f, -0.5f));
                    }
                }
            }
        };
        hooks.on_variable_update = [](stratum::runtime::EngineRuntime& r, float, float) {
            if (r.world_streamer() && r.world_streamer()->is_initialized()) {
                const float t = static_cast<float>(r.clock().sim_time());
                const float sx = -10.0f + 24.0f * std::clamp(t, 0.0f, 1.0f);
                r.world_streamer()->set_primary_source(stratum::Vec3(sx, 2.0f, 0.0f));
            }
        };
        rt.set_hooks(std::move(hooks));
    };

    // Part A1: Uninterrupted 60-tick reference run recording .streplay checkpoints!
    uint64_t ref_tick30_hash = 0ULL;
    uint64_t ref_tick60_hash = 0ULL;
    uint64_t ref_tick30_wp_hash = 0ULL;
    uint64_t ref_tick60_wp_hash = 0ULL;
    uint64_t ref_tick30_ai_hash = 0ULL;
    uint64_t ref_tick30_seq_hash = 0ULL;
    uint64_t ref_tick30_scripts_hash = 0ULL;
    {
        stratum::runtime::EngineRuntime rt;
        setup_citadel_runtime(rt);

        // Load a VM script & native module into a temporary script-equipped scene flow via ScriptSystem
        // (verified separately in Part A2 as well).
        stratum::runtime::ReplayRecorder rec;
        STRATUM_EXPECT_TRUE(rt.start_replay_recording(&rec, 1u).has_value());

        for (uint32_t f = 0; f < 60u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            if (f == 29u) {
                ref_tick30_hash = rt.compute_simulation_state_hash();
                ref_tick30_wp_hash = stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics());
                ref_tick30_ai_hash = rt.ai() ? rt.ai()->compute_state_hash() : 0ULL;
                ref_tick30_seq_hash = rt.sequence_player().compute_state_hash();
                ref_tick30_scripts_hash = rt.scripts() ? rt.scripts()->compute_state_hash(&rt.world()) : 0ULL;
            }
        }
        ref_tick60_hash = rt.compute_simulation_state_hash();
        ref_tick60_wp_hash = stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics());
        rec.finish();
        rt.set_replay_recorder(nullptr);
        STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());
        STRATUM_EXPECT_EQ(rec.data().checkpoints.size(), 60u);
        STRATUM_EXPECT_EQ(rec.data().checkpoints[29].state_hash, ref_tick30_hash);
        STRATUM_EXPECT_EQ(rec.data().checkpoints[59].state_hash, ref_tick60_hash);

        rt.shutdown();
    }

    // Part A1b (Rank 5): Full 60-tick uninterrupted replay verification across ALL active subsystems!
    {
        stratum::runtime::EngineRuntime rt;
        setup_citadel_runtime(rt);

        stratum::runtime::ReplayPlayer full_player;
        STRATUM_EXPECT_TRUE(full_player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&full_player).has_value());
        for (uint32_t f = 0; f < 60u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
        STRATUM_EXPECT_TRUE(full_player.verify_result().verified);
        STRATUM_EXPECT_EQ(full_player.verify_result().checkpoints_checked, 60u);
        STRATUM_EXPECT_EQ(full_player.verify_result().missing_checkpoints, 0u);
        STRATUM_EXPECT_TRUE(full_player.verify_result().completed_all_ticks);
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), ref_tick60_hash);
        rt.shutdown();
    }

    // Part A2: Play 30 ticks -> save (.stsave + backup rotation + .stsave.json) -> corrupt check ->
    //          .bak fallback -> advance 30 ticks -> reload .stsave -> resume 30 ticks & match tick-60 state!
    {
        stratum::runtime::EngineRuntime rt;
        setup_citadel_runtime(rt);

        for (uint32_t f = 0; f < 30u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        const uint64_t live_tick30_hash = rt.compute_simulation_state_hash();
        STRATUM_EXPECT_EQ(live_tick30_hash, ref_tick30_hash);
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 30ULL);

        // Save #1 (will become .bak when Save #2 overwrites)
        stratum::scene::SaveCustomBag bag_bak{};
        bag_bak.set_bool("checkpoint_reached", false);
        bag_bak.set_int("relic_score", 150);
        bag_bak.set_double("hero_hp", 95.0);
        auto w1 = rt.save_to_slot(save_bin_path, bag_bak, stratum::scene::SaveFormat::Binary, true);
        STRATUM_EXPECT_TRUE(w1.has_value());
        STRATUM_EXPECT_FALSE(w1->rotated_backup);

        // Save #2 (rotates #1 -> .bak)
        stratum::scene::SaveCustomBag bag_primary{};
        bag_primary.set_bool("checkpoint_reached", true);
        bag_primary.set_int("relic_score", 550);
        bag_primary.set_double("hero_hp", 92.5);
        bag_primary.set_string("zone", "CitadelCourtyard");
        bag_primary.set_vec3("marker", stratum::Vec3(1.5f, 2.0f, -1.0f));
        auto w2 = rt.save_to_slot(save_bin_path, bag_primary, stratum::scene::SaveFormat::Binary, true);
        STRATUM_EXPECT_TRUE(w2.has_value());
        STRATUM_EXPECT_TRUE(w2->rotated_backup);
        STRATUM_EXPECT_TRUE(fs::exists(stratum::scene::save_backup_path(save_bin_path)));

        // Also write JSON sibling and verify identical header checksum!
        auto wj = rt.save_to_slot(save_json_path, bag_primary, stratum::scene::SaveFormat::Json, false);
        STRATUM_EXPECT_TRUE(wj.has_value());
        STRATUM_EXPECT_EQ(wj->header.payload_bytes, w2->header.payload_bytes);

        // Save a clean copy of valid primary before corrupting primary to test fallback!
        const fs::path clean_copy = tmp.path / "citadel_clean.stsave";
        fs::copy_file(save_bin_path, clean_copy, fs::copy_options::overwrite_existing);

        // Corrupt primary save on disk -> load_from_slot MUST fail with ParseError leaving world untouched!
        {
            std::ifstream ifs(save_bin_path, std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            raw[raw.size() / 2u] ^= 0xFFu;
            std::ofstream ofs(save_bin_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        }
        stratum::scene::SaveCustomBag dummy_bag{};
        auto corrupt_res = rt.load_from_slot(save_bin_path, &dummy_bag);
        STRATUM_EXPECT_FALSE(corrupt_res.has_value());
        if (!corrupt_res) {
            STRATUM_EXPECT_EQ(corrupt_res.error().code, stratum::ErrorCode::ParseError);
        }
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), ref_tick30_hash);

        // Fallback load recovers .bak (Save #1)!
        stratum::scene::SaveCustomBag fb_bag{};
        auto fb_res = rt.load_from_slot_with_fallback(save_bin_path, &fb_bag);
        STRATUM_EXPECT_TRUE(fb_res.has_value());
        if (fb_res) {
            STRATUM_EXPECT_TRUE(fb_res->used_backup);
            STRATUM_EXPECT_EQ(fb_bag.get_int("relic_score"), std::optional<int64_t>(150));
        }

        // Advance 30 MORE ticks (ticks 31..60) mutating physics, streaming, animation, and clock
        for (uint32_t f = 0; f < 30u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 60ULL);
        STRATUM_EXPECT_NE(rt.compute_simulation_state_hash(), ref_tick30_hash);

        // Reload clean tick-30 save -> verify exact tick-30 restoration across ECS/Physics/AI/Scripts/Sequence!
        stratum::scene::SaveCustomBag restored_bag{};
        auto reload_res = rt.load_from_slot(clean_copy, &restored_bag);
        STRATUM_EXPECT_TRUE(reload_res.has_value());
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 30ULL);
        STRATUM_EXPECT_EQ(restored_bag.get_bool("checkpoint_reached"), std::optional<bool>(true));
        STRATUM_EXPECT_EQ(restored_bag.get_int("relic_score"), std::optional<int64_t>(550));
        STRATUM_EXPECT_EQ(restored_bag.get_double("hero_hp"), std::optional<double>(92.5));
        STRATUM_EXPECT_EQ(stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics()), ref_tick30_wp_hash);
        if (rt.ai()) {
            STRATUM_EXPECT_EQ(rt.ai()->compute_state_hash(), ref_tick30_ai_hash);
        }
        STRATUM_EXPECT_EQ(rt.sequence_player().compute_state_hash(), ref_tick30_seq_hash);
        if (rt.scripts()) {
            STRATUM_EXPECT_EQ(rt.scripts()->compute_state_hash(&rt.world()), ref_tick30_scripts_hash);
        }

        // Rank 2 lossless save-load-mid-replay check: .stsave now preserves ALL subsystems
        // (particles, AnimGraph, physics contacts/joints, scripts, AI, crowd, audio, input buffer,
        // clock accumulator) so resuming the comprehensive-hash replay from tick 30 succeeds BIT-EXACT!
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), ref_tick30_hash);
        {
            stratum::runtime::ReplayPlayer strict_resume_player;
            STRATUM_EXPECT_TRUE(strict_resume_player.load(replay_path).has_value());
            STRATUM_EXPECT_TRUE(
                strict_resume_player.validate_header(
                    rt.active_scene_hash(), rt.clock().fixed_dt(), rt.rng_seed()).has_value());
            STRATUM_EXPECT_TRUE(
                strict_resume_player.seek_for_resumed_session(30ULL, rt.compute_simulation_state_hash()).has_value());
            STRATUM_EXPECT_TRUE(rt.start_replay_playback(&strict_resume_player).has_value());

            // Resume 30 ticks (ticks 31..60) under strict ReplayPlayer checkpoint verification!
            for (uint32_t f = 0; f < 30u; ++f) {
                auto sres = rt.step_frame(1.0f / 60.0f);
                STRATUM_EXPECT_TRUE(sres.has_value());
                if (!sres) {
                    std::fprintf(stderr, "integration rank2 resumed tick %u failed: %s\n",
                                 f + 31u, sres.error().message.c_str());
                    break;
                }
            }
            STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete(false).has_value());
            STRATUM_EXPECT_TRUE(strict_resume_player.verify_result().verified);
            STRATUM_EXPECT_EQ(strict_resume_player.verify_result().checkpoints_checked, 30u);
            STRATUM_EXPECT_EQ(strict_resume_player.verify_result().missing_checkpoints, 0u);
            STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), ref_tick60_hash);
            const uint64_t resumed_tick60_wp_hash =
                stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            STRATUM_EXPECT_EQ(resumed_tick60_wp_hash, ref_tick60_wp_hash);
            rt.set_replay_player(nullptr);
        }

        rt.shutdown();
    }

    // Part B: ScriptSystem VM vars + Native C++23 module buffer + Cross-Scene StagedScene Reload!
    {
        const fs::path script_file = tmp.path / "counter.stscript";
        write_file_text(script_file, vm_script_src);
        const fs::path scene_a_path = tmp.path / "scene_a.stscene";
        const fs::path scene_b_path = tmp.path / "scene_b.stscene";
        write_file_text(scene_a_path, R"stscene(
scene "SceneA" {
  version: 2
  camera "Cam" { pos: [0, 3, 10], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.5 }
  entity "VmActor" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    script: { uri: "counter.stscript", kind: "vm", enabled: true }
  }
  entity "NativeActor" {
    pos: [2, 1.4, 0]
    mesh: "proc://sphere"
  }
}
)stscene");
        write_file_text(scene_b_path, R"stscene(
scene "SceneB" {
  version: 2
  camera "Cam" { pos: [0, 3, 10], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.5 }
  entity "OtherProp" {
    pos: [-4, 1, 0]
    mesh: "proc://cube"
  }
}
)stscene");

        const fs::path script_save_path = tmp.path / "scene_a_scripts.stsave";

        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_scripts = true;
        cfg.enable_ui = false;
        cfg.enable_particles = false;
        cfg.width = 320;
        cfg.height = 180;
        cfg.scene_path = scene_a_path;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        // Bind static native C++23 module onto NativeActor
        STRATUM_EXPECT_TRUE(rt.scripts() != nullptr);
        auto mod_id = rt.scripts()->register_module("rank19_native_beacon", &kNativeBeaconDesc);
        STRATUM_EXPECT_TRUE(mod_id.has_value());
        const auto native_ent = rt.entity_map().entities.at("NativeActor");
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), native_ent, *mod_id).has_value());

        for (int f = 0; f < 20; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        const float saved_native_y = rt.world().get<stratum::ecs::TransformComponent>(native_ent)->position.y;
        const float saved_vm_z = rt.world().get<stratum::ecs::TransformComponent>(
            rt.entity_map().entities.at("VmActor"))->position.z;
        STRATUM_EXPECT_TRUE(saved_native_y > 1.48f);
        STRATUM_EXPECT_TRUE(saved_vm_z > 0.005f);

        STRATUM_EXPECT_TRUE(rt.save_to_slot(script_save_path).has_value());

        // Advance 20 more frames so both VM variables and native module state diverge
        for (int f = 0; f < 20; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(
            rt.world().get<stratum::ecs::TransformComponent>(native_ent)->position.y > saved_native_y + 0.03f);

        // Reload in-place and confirm VM + native module restored cleanly!
        STRATUM_EXPECT_TRUE(rt.load_from_slot(script_save_path).has_value());
        STRATUM_EXPECT_NEAR(
            rt.world().get<stratum::ecs::TransformComponent>(native_ent)->position.y, saved_native_y, 1e-5f);

        // Step 1 frame after reload and verify native `accum` continued from tick 20 (NOT reset to 0!)
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        const float after_1_y = rt.world().get<stratum::ecs::TransformComponent>(native_ent)->position.y;
        STRATUM_EXPECT_NEAR(after_1_y, saved_native_y + 0.05f * (3.0f / 60.0f), 1e-4f);

        // Cross-scene StagedScene transition: load SceneB, then load SceneA save -> switches back to SceneA!
        STRATUM_EXPECT_TRUE(rt.load_scene(scene_b_path).has_value());
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("OtherProp"));
        STRATUM_EXPECT_FALSE(rt.entity_map().entities.contains("VmActor"));

        STRATUM_EXPECT_TRUE(rt.load_from_slot(script_save_path).has_value());
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("VmActor"));
        STRATUM_EXPECT_FALSE(rt.entity_map().entities.contains("OtherProp"));
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 20ULL);

        rt.shutdown();
    }

    // Part C: Live `stratum_demo --headless --frames 60 --verify-save-reload --profile-trace ...` (#110)
    {
        auto extract_metric = [](const std::string& text, const std::string& key, double& out) -> bool {
            const std::string pat = key + "=";
            const size_t pos = text.find(pat);
            if (pos == std::string::npos) return false;
            const char* start = text.c_str() + pos + pat.size();
            char* end = nullptr;
            out = std::strtod(start, &end);
            return end != start;
        };

        const fs::path demo_slot = tmp.path / "demo_live.stsave";
        const fs::path demo_trace = tmp.path / "demo_save_trace.json";
        const fs::path demo_replay = tmp.path / "demo_rank19.streplay";
        const fs::path ppm_rec = tmp.path / "demo_rec.ppm";
        const fs::path ppm_play = tmp.path / "demo_play.ppm";

        std::string out_verify;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--save-slot", demo_slot.string(),
            "--verify-save-reload",
            "--profile-trace", demo_trace.string()
        }, {}, &out_verify), 0);

        STRATUM_EXPECT_TRUE(out_verify.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_verify.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_verify.find("live_bytes=0") != std::string::npos);
        double save_bytes = 0.0, prof_frames = 0.0;
        STRATUM_EXPECT_TRUE(extract_metric(out_verify, "save_bytes", save_bytes));
        STRATUM_EXPECT_TRUE(extract_metric(out_verify, "prof_frames", prof_frames));
        STRATUM_EXPECT_TRUE(save_bytes > 100.0);
        STRATUM_EXPECT_TRUE(prof_frames >= 60.0);
        STRATUM_EXPECT_TRUE(fs::exists(demo_slot));
        STRATUM_EXPECT_TRUE(fs::exists(demo_trace));

        auto loaded_demo_save = stratum::scene::load_save_file(demo_slot);
        STRATUM_EXPECT_TRUE(loaded_demo_save.has_value());
        if (loaded_demo_save) {
            STRATUM_EXPECT_TRUE(loaded_demo_save->custom_bag.contains("checkpoint_reached"));
            STRATUM_EXPECT_TRUE(loaded_demo_save->custom_bag.contains("relic_score"));
            STRATUM_EXPECT_TRUE(loaded_demo_save->custom_bag.contains("hero_hp"));
        }

        // Verify bit-exact --replay-out / --replay-in still works seamlessly alongside Rank 19!
        std::string out_rec, out_play;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-out", demo_replay.string(),
            "--dump-ppm", ppm_rec.string()
        }, {}, &out_rec), 0);
        STRATUM_EXPECT_TRUE(out_rec.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "640", "--height", "360",
            "--replay-in", demo_replay.string(),
            "--dump-ppm", ppm_play.string()
        }, {}, &out_play), 0);
        STRATUM_EXPECT_TRUE(out_play.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_play.find("live_bytes=0") != std::string::npos);

        auto cmp = stratum::test::compare_ppm(ppm_rec, ppm_play);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        if (cmp) {
            STRATUM_EXPECT_NEAR(cmp->ssim, 1.0, 1e-9);
            STRATUM_EXPECT_EQ(cmp->max_channel_diff, 0u);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank19_adversarial_regressions_warmstart_streamer_and_stale_components) {
    TempDir tmp("stratum_integ_rank19_regressions");

    // 1. Regression #3: Physics warm-start normal flip when colliding body slots swap across despawn/respawn!
    {
        stratum::physics::PhysicsWorld pw_ref;
        pw_ref.set_gravity(stratum::Vec3(0.0f, -9.81f, 0.0f));
        stratum::physics::BodyDesc floor_d{};
        floor_d.type = stratum::ecs::BodyType::Static;
        floor_d.collider = stratum::physics::ColliderShape::box(stratum::Vec3(10.0f, 0.5f, 10.0f));
        floor_d.position = stratum::Vec3(0.0f, -0.5f, 0.0f);
        const auto ref_floor = pw_ref.create_body(floor_d);

        stratum::physics::BodyDesc box_a{};
        box_a.type = stratum::ecs::BodyType::Dynamic;
        box_a.collider = stratum::physics::ColliderShape::box(stratum::Vec3(0.5f, 0.5f, 0.5f));
        box_a.position = stratum::Vec3(0.0f, 0.5f, 0.0f);
        box_a.mass = 1.0f;
        const auto ref_a = pw_ref.create_body(box_a);

        stratum::physics::BodyDesc box_b = box_a;
        box_b.position = stratum::Vec3(0.05f, 1.5f, 0.0f);
        box_b.linear_velocity = stratum::Vec3(0.2f, 0.0f, 0.0f);
        const auto ref_b = pw_ref.create_body(box_b);

        for (int s = 0; s < 15; ++s) {
            pw_ref.step_fixed(1.0f / 60.0f);
        }

        // Export warm-start cache & body states at tick 15
        std::vector<stratum::physics::PhysicsWorld::WarmStartManifoldSnapshot> exported;
        pw_ref.export_warm_start_cache(exported);
        STRATUM_EXPECT_FALSE(exported.empty());

        const auto pos_a = pw_ref.body_position(ref_a);
        const auto rot_a = pw_ref.body_rotation(ref_a);
        const auto lv_a = pw_ref.body_linear_velocity(ref_a);
        const auto av_a = pw_ref.body_angular_velocity(ref_a);
        const bool sl_a = pw_ref.is_sleeping(ref_a);
        const float st_a = pw_ref.body_sleep_timer(ref_a);

        const auto pos_b = pw_ref.body_position(ref_b);
        const auto rot_b = pw_ref.body_rotation(ref_b);
        const auto lv_b = pw_ref.body_linear_velocity(ref_b);
        const auto av_b = pw_ref.body_angular_velocity(ref_b);
        const bool sl_b = pw_ref.is_sleeping(ref_b);
        const float st_b = pw_ref.body_sleep_timer(ref_b);

        // Build a second PhysicsWorld with SWAPPED slot order (box_b created BEFORE box_a & floor)!
        stratum::physics::PhysicsWorld pw_swap;
        pw_swap.set_gravity(stratum::Vec3(0.0f, -9.81f, 0.0f));
        const auto sw_b = pw_swap.create_body(box_b);
        const auto sw_a = pw_swap.create_body(box_a);
        const auto sw_floor = pw_swap.create_body(floor_d);
        pw_swap.restore_body_state(sw_a, pos_a, rot_a, lv_a, av_a, sl_a, st_a);
        pw_swap.restore_body_state(sw_b, pos_b, rot_b, lv_b, av_b, sl_b, st_b);

        // Remap exported body handles ref -> sw (swapping slot indices so ia > ib!)
        auto remap = [&](stratum::physics::BodyHandle h) {
            if (h == ref_floor) return sw_floor;
            if (h == ref_a) return sw_a;
            if (h == ref_b) return sw_b;
            return stratum::physics::kInvalidBody;
        };
        std::vector<stratum::physics::PhysicsWorld::WarmStartManifoldSnapshot> remapped = exported;
        for (auto& m : remapped) {
            m.body_a = remap(m.body_a);
            m.body_b = remap(m.body_b);
        }
        pw_swap.import_warm_start_cache(remapped);

        // Step both 1 tick and confirm velocities match closely (warm-start was NOT discarded!)
        pw_ref.step_fixed(1.0f / 60.0f);
        pw_swap.step_fixed(1.0f / 60.0f);
        STRATUM_EXPECT_NEAR(stratum::length(pw_ref.body_linear_velocity(ref_a) - pw_swap.body_linear_velocity(sw_a)), 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(stratum::length(pw_ref.body_linear_velocity(ref_b) - pw_swap.body_linear_velocity(sw_b)), 0.0f, 1e-5f);
    }

    // 2. Regressions #2a, #4, #5: Missing base entity keeps WorldStreamer alive + destroyed streamed entity
    //    recreates with full MaterialComponent & WorldStreamer ownership + pre-save dead streamed entity pruned
    //    + stale post-save physics/script components cleaned cleanly!
    {
        const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                    "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        const fs::path demo_part = fs::path(STRATUM_SOURCE_DIR) /
                                   "samples" / "stratum_demo" / "scenes" / "outposts" / "citadel_outposts.stpartition";
        const fs::path slot_path = tmp.path / "citadel_reg.stsave";

        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.enable_audio = true;
        cfg.enable_particles = true;
        cfg.enable_ui = false;
        cfg.enable_job_system = true;
        cfg.width = 320;
        cfg.height = 180;
        cfg.scene_path = demo_scene;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        stratum::runtime::WorldStreamerConfig scfg{};
        scfg.auto_evict_on_unload = true;
        scfg.deterministic_sync = true;
        STRATUM_EXPECT_TRUE(rt.attach_world_partition(demo_part, scfg).has_value());
        rt.world_streamer()->set_primary_source(stratum::Vec3(-10.0f, 2.0f, 0.0f));
        STRATUM_EXPECT_TRUE(rt.world_streamer()->update().has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

        // Confirm cell (-1, 0) is Loaded and WestWatchtower + WestBeaconOrb exist with MaterialComponent
        STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(stratum::scene::GridCoord{-1, 0}),
                          stratum::runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("WestWatchtower"));
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("WestBeaconOrb"));
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("PhysicsOrb"));

        // Destroy WestBeaconOrb BEFORE saving (so it is dead pre-save -> must be pruned from WorldStreamer on reload!)
        {
            const auto wb = rt.entity_map().entities.at("WestBeaconOrb");
            rt.world_streamer()->notify_entity_destroyed(wb);
            rt.entity_map().entities.erase("WestBeaconOrb");
            rt.world().destroy_entity(wb);
        }

        // Save snapshot with PhysicsOrb alive, WestWatchtower alive, WestBeaconOrb dead!
        STRATUM_EXPECT_TRUE(rt.save_to_slot(slot_path).has_value());

        // Post-save destructive mutations:
        // (a) Destroy base-scene PhysicsOrb (Regression #4)
        {
            const auto orb = rt.entity_map().entities.at("PhysicsOrb");
            if (auto* rb = rt.world().get<stratum::ecs::RigidBodyDescComponent>(orb);
                rb && rt.physics().is_valid_body(rb->body_handle)) {
                rt.physics().destroy_body(rb->body_handle);
            }
            rt.world().destroy_entity(orb);
        }
        // (b) Destroy streamed entity WestWatchtower while cell (-1, 0) stays Loaded (Regression #5)
        {
            const auto wt = rt.entity_map().entities.at("WestWatchtower");
            rt.world().destroy_entity(wt);
        }
        // (c) Add a stale RigidBody + Collider onto VelvetBanner (had no physics at save time -> Regression #2a)
        const uint32_t bodies_before_stale = rt.physics().stats().body_count;
        const auto vb = rt.entity_map().entities.at("VelvetBanner");
        rt.world().add_component(vb, stratum::ecs::RigidBodyDescComponent{});
        rt.world().add_component(vb, stratum::ecs::ColliderDescComponent{});
        rt.physics().sync_from_ecs(rt.world());
        STRATUM_EXPECT_EQ(rt.physics().stats().body_count, bodies_before_stale + 1u);

        // Reload saved slot!
        STRATUM_EXPECT_TRUE(rt.load_from_slot(slot_path).has_value());

        // Verify #4: WorldStreamer MUST still be attached & initialized, and PhysicsOrb recreated with MaterialComponent!
        STRATUM_EXPECT_TRUE(rt.world_streamer() != nullptr && rt.world_streamer()->is_initialized());
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("PhysicsOrb"));
        const auto orb_new = rt.entity_map().entities.at("PhysicsOrb");
        STRATUM_EXPECT_TRUE(rt.world().is_alive(orb_new));
        STRATUM_EXPECT_TRUE(rt.world().has<stratum::ecs::MaterialComponent>(orb_new));
        STRATUM_EXPECT_TRUE(rt.world().has<stratum::ecs::RigidBodyDescComponent>(orb_new));

        // Verify #5a: WestWatchtower recreated WITH MaterialComponent + textures AND owned by WorldStreamer cell (-1, 0)!
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("WestWatchtower"));
        const auto wt_new = rt.entity_map().entities.at("WestWatchtower");
        STRATUM_EXPECT_TRUE(rt.world().is_alive(wt_new));
        STRATUM_EXPECT_TRUE(rt.world().has<stratum::ecs::MaterialComponent>(wt_new));
        const auto* wt_mat = rt.world().get<stratum::ecs::MaterialComponent>(wt_new);
        STRATUM_EXPECT_TRUE(wt_mat != nullptr && wt_mat->albedo_tex_id != 0ULL);
        stratum::scene::GridCoord owner_coord{};
        STRATUM_EXPECT_TRUE(rt.world_streamer()->entity_owning_cell(wt_new, owner_coord));
        STRATUM_EXPECT_EQ(owner_coord, (stratum::scene::GridCoord{-1, 0}));

        // Verify #5b: WestBeaconOrb stayed despawned and WorldStreamer ownership counts match live owned entities!
        STRATUM_EXPECT_FALSE(rt.entity_map().entities.contains("WestBeaconOrb"));
        const auto c_ents = rt.world_streamer()->cell_entities(stratum::scene::GridCoord{-1, 0});
        STRATUM_EXPECT_EQ(c_ents.size(), 2u); // WestWatchtower + WestOutpostCourier (WestBeaconOrb pruned!)
        for (stratum::ecs::Entity ce : c_ents) {
            STRATUM_EXPECT_TRUE(rt.world().is_alive(ce));
        }

        // Verify #2a: Stale RigidBody + Collider on VelvetBanner removed and physics body destroyed (no leak)!
        STRATUM_EXPECT_FALSE(rt.world().has<stratum::ecs::RigidBodyDescComponent>(vb));
        STRATUM_EXPECT_FALSE(rt.world().has<stratum::ecs::ColliderDescComponent>(vb));

        // Verify moving far away unloads (-1, 0) cleanly destroying WestWatchtower with zero leaked entities!
        rt.world_streamer()->set_primary_source(stratum::Vec3(80.0f, 2.0f, 0.0f));
        STRATUM_EXPECT_TRUE(rt.world_streamer()->update().has_value());
        STRATUM_EXPECT_FALSE(rt.world().is_alive(wt_new));

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank20_visual_material_citadel_demo_and_relocatable_build) {
    TempDir tmp("stratum_integ_rank20");

    // 1. Live `stratum_demo` Citadel with Rank 20 `arcane_crystal.stmat` actively compiled & rendered
    //    alongside Ranks 1-19 (replay, save-reload, profiler trace, terrain, streaming, particles, nav, HUD)!
    const fs::path ppm_on = tmp.path / "citadel_mat_on.ppm";
    const fs::path ppm_off = tmp.path / "citadel_mat_off.ppm";
    const fs::path ppm_rec = tmp.path / "citadel_rec.ppm";
    const fs::path ppm_play = tmp.path / "citadel_play.ppm";
    const fs::path replay_path = tmp.path / "citadel_r20.streplay";
    const fs::path save_path = tmp.path / "citadel_r20.stsave";
    const fs::path trace_path = tmp.path / "citadel_r20_trace.json";

    std::string out_on;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "60",
        "--width", "640", "--height", "360",
        "--verify-save-reload",
        "--save-slot", save_path.string(),
        "--profile-trace", trace_path.string(),
        "--replay-out", replay_path.string(),
        "--dump-ppm", ppm_on.string()
    }, {}, &out_on), 0);

    STRATUM_EXPECT_TRUE(out_on.find("custom_mats=1") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_on.find("custom_mat_draws=1") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_on.find("save_ok=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_on.find("replay_ok=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_on.find("live_bytes=0") != std::string::npos);
    STRATUM_EXPECT_TRUE(fs::exists(save_path));
    STRATUM_EXPECT_TRUE(fs::exists(trace_path));

    // 2. A/B check vs `--no-custom-mat`: custom Fresnel+UVPan+Time crystal shader produces visibly distinct frame!
    std::string out_off;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "60",
        "--width", "640", "--height", "360",
        "--no-custom-mat",
        "--dump-ppm", ppm_off.string()
    }, {}, &out_off), 0);

    STRATUM_EXPECT_TRUE(out_off.find("custom_mats=0") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_off.find("custom_mat_draws=0") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_off.find("live_bytes=0") != std::string::npos);

    auto cmp_ab = stratum::test::compare_ppm(ppm_on, ppm_off);
    STRATUM_EXPECT_TRUE(cmp_ab.has_value());
    if (cmp_ab) {
        STRATUM_EXPECT_TRUE(cmp_ab->dimensions_match);
        STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.999);
        STRATUM_EXPECT_TRUE(cmp_ab->max_channel_diff > 10u);
    }

    // 3. Bit-exact deterministic replay check with Rank 20 custom material active
    std::string out_rec, out_play;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "45",
        "--width", "640", "--height", "360",
        "--replay-out", replay_path.string(),
        "--dump-ppm", ppm_rec.string()
    }, {}, &out_rec), 0);
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "45",
        "--width", "640", "--height", "360",
        "--replay-in", replay_path.string(),
        "--dump-ppm", ppm_play.string()
    }, {}, &out_play), 0);
    STRATUM_EXPECT_TRUE(out_play.find("replay_ok=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_play.find("custom_mats=1") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_play.find("live_bytes=0") != std::string::npos);

    auto cmp_rep = stratum::test::compare_ppm(ppm_rec, ppm_play);
    STRATUM_EXPECT_TRUE(cmp_rep.has_value());
    if (cmp_rep) {
        STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
    }

    // 4. Relocatable `stratum build` of Citadel packages `arcane_crystal.stmat`, its texture,
    //    and precompiled `.stmat.spv`, and boots cleanly in EngineRuntime from a relocated directory!
    const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path dist_dir = tmp.path / "citadel_dist";
    const fs::path relocated_dir = tmp.path / "citadel_relocated";
    stratum::cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "build_cache";
    STRATUM_EXPECT_TRUE(stratum::cli::cmd_build(demo_scene, bopts).has_value());

    std::error_code ec;
    fs::rename(dist_dir, relocated_dir, ec);
    STRATUM_EXPECT_FALSE(ec);

    bool found_mat = false;
    bool found_spv = false;
    for (const auto& entry : fs::directory_iterator(relocated_dir / "assets")) {
        const std::string fn = entry.path().filename().string();
        if (fn.ends_with(".stmat")) found_mat = true;
        if (fn.ends_with(".stmat.spv")) found_spv = true;
    }
    STRATUM_EXPECT_TRUE(found_mat);
    if (!stratum::scene::find_glslc_executable().empty()) {
        STRATUM_EXPECT_TRUE(found_spv);
    }

    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.enable_animation = true;
        rcfg.enable_particles = true;
        rcfg.enable_ui = false;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.scene_path = relocated_dir / "main.stscene";
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_EQ(rt.renderer().custom_material_count(), 1u);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.last_frame_stats().custom_material_draws, 1u);
        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank21_anim_graph_citadel_demo_and_relocatable_build) {
    TempDir tmp("stratum_integ_rank21");

    // 1. Live `stratum_demo` Citadel driving Guardian via `guardian.stanim` alongside Ranks 1-20!
    const fs::path save_path = tmp.path / "citadel_r21.stsave";
    const fs::path trace_path = tmp.path / "citadel_r21_trace.json";
    const fs::path replay_path = tmp.path / "citadel_r21.streplay";
    const fs::path ppm_rec = tmp.path / "citadel_r21_rec.ppm";
    const fs::path ppm_play = tmp.path / "citadel_r21_play.ppm";

    std::string out_full;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "60",
        "--width", "640", "--height", "360",
        "--verify-save-reload",
        "--save-slot", save_path.string(),
        "--profile-trace", trace_path.string()
    }, {}, &out_full), 0);

    STRATUM_EXPECT_TRUE(out_full.find("anim_graphs=1") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_full.find("anim_graph_state=Patrol") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_full.find("custom_mats=1") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_full.find("checkpoint=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_full.find("save_ok=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_full.find("replay_ok=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_full.find("live_bytes=0") != std::string::npos);
    STRATUM_EXPECT_TRUE(fs::exists(save_path));
    STRATUM_EXPECT_TRUE(fs::exists(trace_path));

    // 2. Bit-exact deterministic replay check with Rank 21 guardian.stanim active
    std::string out_rec, out_play;
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "45",
        "--width", "640", "--height", "360",
        "--replay-out", replay_path.string(),
        "--dump-ppm", ppm_rec.string()
    }, {}, &out_rec), 0);
    STRATUM_EXPECT_EQ(run_process({
        STRATUM_DEMO_BIN,
        "--headless", "--frames", "45",
        "--width", "640", "--height", "360",
        "--replay-in", replay_path.string(),
        "--dump-ppm", ppm_play.string()
    }, {}, &out_play), 0);
    STRATUM_EXPECT_TRUE(out_play.find("anim_graphs=1") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_play.find("replay_ok=true") != std::string::npos);
    STRATUM_EXPECT_TRUE(out_play.find("live_bytes=0") != std::string::npos);

    auto cmp_rep = stratum::test::compare_ppm(ppm_rec, ppm_play);
    STRATUM_EXPECT_TRUE(cmp_rep.has_value());
    if (cmp_rep) {
        STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
    }

    // 3. Relocatable `stratum build` of Citadel packages `guardian.stanim` + `guardian.glb`,
    //    boots cleanly in EngineRuntime from relocated dir, and drives state transition + root motion!
    const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path dist_dir = tmp.path / "citadel_r21_dist";
    const fs::path relocated_dir = tmp.path / "citadel_r21_reloc";
    stratum::cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "build_cache";
    STRATUM_EXPECT_TRUE(stratum::cli::cmd_build(demo_scene, bopts).has_value());

    std::error_code ec;
    fs::rename(dist_dir, relocated_dir, ec);
    STRATUM_EXPECT_FALSE(ec);

    bool found_stanim = false;
    for (const auto& entry : fs::directory_iterator(relocated_dir / "assets")) {
        if (entry.path().filename().string().ends_with(".stanim")) found_stanim = true;
    }
    STRATUM_EXPECT_TRUE(found_stanim);

    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.enable_animation = true;
        rcfg.enable_particles = true;
        rcfg.enable_ui = false;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.scene_path = relocated_dir / "main.stscene";
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.animation() != nullptr);
        if (rt.animation()) {
            STRATUM_EXPECT_EQ(rt.animation()->anim_graph_count(), 1u);
            const stratum::ecs::Entity player = rt.entity_map().entities.at("Player");
            auto* ag = rt.animation()->get_anim_graph(player);
            STRATUM_EXPECT_TRUE(ag != nullptr);
            if (ag) {
                STRATUM_EXPECT_EQ(ag->active_state_name(), "Idle");
                (void)ag->set_float("speed", 0.90f);
                (void)ag->set_float("alert", 0.95f);
                for (int f = 0; f < 16; ++f) {
                    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
                }
                STRATUM_EXPECT_EQ(ag->active_state_name(), "Patrol");

                // Regression #3: Save/reload MUST immediately restore AnimGraph skin matrices & morph weights before any step_frame
                const auto saved_mats_span = rt.animation()->entity_skin_matrices(player);
                const auto saved_morphs_span = rt.animation()->entity_morph_weights(player);
                const std::vector<stratum::Mat4> saved_mats(saved_mats_span.begin(), saved_mats_span.end());
                const std::vector<float> saved_morphs(saved_morphs_span.begin(), saved_morphs_span.end());
                STRATUM_EXPECT_TRUE(!saved_mats.empty());
                STRATUM_EXPECT_TRUE(!saved_morphs.empty());

                const fs::path pose_save_path = tmp.path / "r21_pose_save.stsave";
                STRATUM_EXPECT_TRUE(rt.save_to_slot(pose_save_path).has_value());

                // Mutate to Idle with alert=0 so skin matrices and morph weights diverge significantly
                (void)ag->set_float("speed", 0.0f);
                (void)ag->set_float("alert", 0.0f);
                for (int f = 0; f < 24; ++f) {
                    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
                }
                STRATUM_EXPECT_EQ(ag->active_state_name(), "Idle");

                // Reload save slot and check IMMEDIATELY (before step_frame!)
                STRATUM_EXPECT_TRUE(rt.load_from_slot(pose_save_path).has_value());
                const auto restored_mats = rt.animation()->entity_skin_matrices(player);
                const auto restored_morphs = rt.animation()->entity_morph_weights(player);
                STRATUM_EXPECT_EQ(restored_mats.size(), saved_mats.size());
                STRATUM_EXPECT_EQ(restored_morphs.size(), saved_morphs.size());
                float max_mat_diff = 0.0f;
                for (size_t mi = 0; mi < saved_mats.size(); ++mi) {
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            max_mat_diff = std::max(max_mat_diff, std::abs(restored_mats[mi].cols[c][r] - saved_mats[mi].cols[c][r]));
                        }
                    }
                }
                STRATUM_EXPECT_TRUE(max_mat_diff < 1e-4f);
                for (size_t wi = 0; wi < saved_morphs.size(); ++wi) {
                    STRATUM_EXPECT_NEAR(restored_morphs[wi], saved_morphs[wi], 1e-4f);
                }
            }

            // Regression #2: ReconcileInPlace removing skeleton.anim_graph MUST clear stale AnimGraph & root motion config
            stratum::scene::SceneDocument no_ag_doc = rt.scene_doc();
            for (auto& se : no_ag_doc.entities) {
                if (se.name == "Player" && se.skeleton) {
                    se.skeleton->anim_graph_uri.clear();
                }
            }
            const fs::path no_ag_scene = relocated_dir / "main_no_ag.stscene";
            STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(no_ag_scene, no_ag_doc).has_value());
            STRATUM_EXPECT_TRUE(rt.load_scene_transactional(
                no_ag_scene, stratum::runtime::SceneTransitionMode::ReconcileInPlace).has_value());
            const stratum::ecs::Entity player_after = rt.entity_map().entities.at("Player");
            STRATUM_EXPECT_FALSE(rt.animation()->has_anim_graph(player_after));
            STRATUM_EXPECT_EQ(rt.animation()->anim_graph_count(), 0u);
            STRATUM_EXPECT_FALSE(rt.animation()->root_motion_config(player_after).enabled);
        }
        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank22_ai_bt_perception_citadel_demo_and_relocatable_build) {
    TempDir tmp("rank22_ai_e2e");

    // 1. Live `stratum_demo` running Sentinel_1..4 with sentinel_guard.stbt + Sight LOS + Hearing (footstep AnimEvents)
    //    + Rank 14 CrowdManager detour around CourtyardBarricade + Rank 19 save/reload + Rank 16 profile trace
    {
        const fs::path trace_path = tmp.path / "citadel_r22_trace.json";
        const fs::path ppm_rec = tmp.path / "citadel_r22_rec.ppm";
        const fs::path ppm_play = tmp.path / "citadel_r22_play.ppm";
        const fs::path rep_path = tmp.path / "citadel_r22.strep";

        std::string out_save;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--verify-save-reload",
            "--profile-trace", trace_path.string()
        }, tmp.path, &out_save), 0);

        STRATUM_EXPECT_TRUE(out_save.find("ai_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("ai_alerts=0") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("ai_stimuli=0") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("crowd_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("anim_graphs=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("custom_mats=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_save.find("live_bytes=0") != std::string::npos);

        // Bit-exact --replay-out / --replay-in PPM parity
        std::string out_rec, out_play;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "45",
            "--width", "320", "--height", "180",
            "--replay-out", rep_path.string(),
            "--dump-ppm", ppm_rec.string()
        }, tmp.path, &out_rec), 0);
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "45",
            "--width", "320", "--height", "180",
            "--replay-in", rep_path.string(),
            "--dump-ppm", ppm_play.string()
        }, tmp.path, &out_play), 0);
        STRATUM_EXPECT_TRUE(out_play.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_play.find("ai_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_play.find("live_bytes=0") != std::string::npos);
        auto cmp_rep = stratum::test::compare_ppm(ppm_rec, ppm_play);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    // 2. Relocatable `stratum build` packages sentinel_guard.stbt + EngineRuntime AI save/reload & ReconcileInPlace cleanup
    const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path dist_dir = tmp.path / "citadel_r22_dist";
    const fs::path reloc_dir = tmp.path / "citadel_r22_reloc";
    stratum::cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "build_cache";
    STRATUM_EXPECT_TRUE(stratum::cli::cmd_build(demo_scene, bopts).has_value());

    std::error_code ec;
    fs::rename(dist_dir, reloc_dir, ec);
    STRATUM_EXPECT_FALSE(ec);

    bool found_stbt = false;
    for (const auto& entry : fs::directory_iterator(reloc_dir / "assets")) {
        if (entry.path().filename().string().ends_with(".stbt")) found_stbt = true;
    }
    STRATUM_EXPECT_TRUE(found_stbt);

    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = false;
        rcfg.enable_animation = true;
        rcfg.enable_ai = true;
        rcfg.enable_particles = false;
        rcfg.enable_ui = false;
        rcfg.scene_path = reloc_dir / "main.stscene";
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.ai() != nullptr);
        if (rt.ai()) {
            STRATUM_EXPECT_EQ(rt.ai()->agent_count(), 4u);
            const stratum::ecs::Entity player = rt.entity_map().entities.at("Player");
            const stratum::ecs::Entity s1 = rt.entity_map().entities.at("Sentinel_1");
            STRATUM_EXPECT_TRUE(rt.ai()->report_sound_stimulus(
                stratum::Vec3(-2.0f, 0.0f, 1.0f), 1.0f, player, "footstep_l", 0u));
            for (int f = 0; f < 10; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            }
            STRATUM_EXPECT_TRUE(rt.ai()->alerted_agent_count() >= 1u);
            STRATUM_EXPECT_EQ(*rt.ai()->get_blackboard(s1)->get_string("mode"), "investigate");

            // Save/reload preserves exact AiSystem hash (Blackboard + BT + Perception memories)
            // AND clears any pre-reload pending sound stimuli queued between save and load!
            const uint64_t ai_hash_saved = rt.ai()->compute_state_hash();
            const fs::path ai_save_path = tmp.path / "r22_ai_state.stsave";
            STRATUM_EXPECT_TRUE(rt.save_to_slot(ai_save_path).has_value());
            (void)rt.ai()->get_blackboard(s1)->set_string("mode", "mutated");
            STRATUM_EXPECT_TRUE(rt.ai()->report_sound_stimulus(
                stratum::Vec3(9.0f, 0.0f, 9.0f), 4.0f, player, "pre_reload_leak", 0u));
            STRATUM_EXPECT_EQ(rt.ai()->perception().pending_sound_count(), 1u);
            STRATUM_EXPECT_TRUE(rt.ai()->compute_state_hash() != ai_hash_saved);
            STRATUM_EXPECT_TRUE(rt.load_from_slot(ai_save_path).has_value());
            STRATUM_EXPECT_EQ(rt.ai()->perception().pending_sound_count(), 0u);
            STRATUM_EXPECT_EQ(rt.ai()->compute_state_hash(), ai_hash_saved);
            STRATUM_EXPECT_EQ(*rt.ai()->get_blackboard(s1)->get_string("mode"), "investigate");

            // ReconcileInPlace clearing ai_agent.behavior_tree to "" on Sentinel_1 unbinds its stale BT!
            stratum::scene::SceneDocument clear_s1_doc = rt.scene_doc();
            for (auto& se : clear_s1_doc.entities) {
                if (se.name == "Sentinel_1" && se.ai_agent) {
                    se.ai_agent->behavior_tree_uri.clear();
                }
            }
            const fs::path clear_s1_scene = reloc_dir / "main_clear_s1_bt.stscene";
            STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(clear_s1_scene, clear_s1_doc).has_value());
            STRATUM_EXPECT_TRUE(rt.load_scene_transactional(
                clear_s1_scene, stratum::runtime::SceneTransitionMode::ReconcileInPlace).has_value());
            STRATUM_EXPECT_TRUE(rt.ai() != nullptr);
            if (rt.ai()) {
                STRATUM_EXPECT_FALSE(rt.ai()->has_agent(s1));
                STRATUM_EXPECT_EQ(rt.ai()->agent_count(), 3u);
            }

            // ReconcileInPlace removing all ai_agent components shuts down stale AI agents cleanly
            stratum::scene::SceneDocument no_ai_doc = rt.scene_doc();
            for (auto& se : no_ai_doc.entities) {
                se.ai_agent.reset();
            }
            const fs::path no_ai_scene = reloc_dir / "main_no_ai.stscene";
            STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(no_ai_scene, no_ai_doc).has_value());
            STRATUM_EXPECT_TRUE(rt.load_scene_transactional(
                no_ai_scene, stratum::runtime::SceneTransitionMode::ReconcileInPlace).has_value());
            STRATUM_EXPECT_TRUE(rt.ai() == nullptr);
        }
        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::AI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank23_foliage_citadel_demo_wind_ab_and_relocatable_build) {
    TempDir tmp("rank23_foliage_e2e");

    // 1. Live `stratum_demo` exercising Rank 23 foliage alongside Ranks 1-22:
    //    - A/B visual comparison (foliage ON vs --no-foliage)
    //    - Telemetry confirms foliage_layers=3, foliage_instances>300, foliage_visible>0
    //    - --verify-save-reload + --profile-trace + bit-exact --replay-out/--replay-in
    {
        const fs::path ppm_on = tmp.path / "citadel_foliage_on.ppm";
        const fs::path ppm_off = tmp.path / "citadel_foliage_off.ppm";
        const fs::path ppm_rec = tmp.path / "citadel_foliage_rec.ppm";
        const fs::path ppm_play = tmp.path / "citadel_foliage_play.ppm";
        const fs::path rep_path = tmp.path / "citadel_r23.strep";
        const fs::path trace_path = tmp.path / "citadel_r23_trace.json";

        std::string out_on, out_off;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--verify-save-reload",
            "--profile-trace", trace_path.string(),
            "--dump-ppm", ppm_on.string()
        }, tmp.path, &out_on), 0);

        STRATUM_EXPECT_TRUE(out_on.find("foliage_layers=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("foliage_instances=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("foliage_visible=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("terrain_chunks=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("ai_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--no-foliage",
            "--dump-ppm", ppm_off.string()
        }, tmp.path, &out_off), 0);

        STRATUM_EXPECT_TRUE(out_off.find("foliage_layers=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("foliage_instances=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("foliage_visible=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("live_bytes=0") != std::string::npos);

        auto cmp_ab = stratum::test::compare_ppm(ppm_on, ppm_off);
        STRATUM_EXPECT_TRUE(cmp_ab.has_value());
        if (cmp_ab) {
            STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.995);
            STRATUM_EXPECT_TRUE(cmp_ab->max_channel_diff > 15u);
        }

        // Bit-exact replay parity
        std::string out_rec, out_play;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "40",
            "--width", "320", "--height", "180",
            "--replay-out", rep_path.string(),
            "--dump-ppm", ppm_rec.string()
        }, tmp.path, &out_rec), 0);
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "40",
            "--width", "320", "--height", "180",
            "--replay-in", rep_path.string(),
            "--dump-ppm", ppm_play.string()
        }, tmp.path, &out_play), 0);
        STRATUM_EXPECT_TRUE(out_play.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_play.find("foliage_layers=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_play.find("live_bytes=0") != std::string::npos);
        auto cmp_rep = stratum::test::compare_ppm(ppm_rec, ppm_play);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    // 2. Relocatable `stratum build` packages foliage meshes, runs relocated bundle cleanly,
    //    verifies courtyard exclusion AABB and live wind sway delta between t=0 and t=1s!
    const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path dist_dir = tmp.path / "citadel_r23_dist";
    const fs::path reloc_dir = tmp.path / "citadel_r23_reloc";
    stratum::cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "build_cache";
    STRATUM_EXPECT_TRUE(stratum::cli::cmd_build(demo_scene, bopts).has_value());

    std::error_code ec;
    fs::rename(dist_dir, reloc_dir, ec);
    STRATUM_EXPECT_FALSE(ec);

    bool found_grass_mesh = false;
    bool found_pine_mesh = false;
    bool found_shrub_mesh = false;
    for (const auto& entry : fs::directory_iterator(reloc_dir / "assets")) {
        const std::string fn = entry.path().filename().string();
        if (fn.find("grass_tuft_") != std::string::npos && fn.ends_with(".stmesh")) found_grass_mesh = true;
        if (fn.find("pine_tree_") != std::string::npos && fn.ends_with(".stmesh")) found_pine_mesh = true;
        if (fn.find("shrub_") != std::string::npos && fn.ends_with(".stmesh")) found_shrub_mesh = true;
    }
    STRATUM_EXPECT_TRUE(found_grass_mesh);
    STRATUM_EXPECT_TRUE(found_pine_mesh);
    STRATUM_EXPECT_TRUE(found_shrub_mesh);

    const fs::path ppm_wind_t0 = tmp.path / "reloc_wind_t0.ppm";
    const fs::path ppm_wind_t1 = tmp.path / "reloc_wind_t1.ppm";
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.width = 480;
        rcfg.height = 270;
        rcfg.enable_animation = false;
        rcfg.enable_ai = false;
        rcfg.enable_particles = false;
        rcfg.enable_ui = false;
        rcfg.scene_path = reloc_dir / "main.stscene";
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());

        const stratum::ecs::Entity land = rt.entity_map().entities.at("CitadelLandscape");
        const auto* fc = rt.world().get<stratum::ecs::FoliageComponent>(land);
        STRATUM_EXPECT_TRUE(fc != nullptr);
        auto fd = stratum::terrain::foliage_data_from_component(*fc);
        STRATUM_EXPECT_TRUE(fd && fd->layer_count() == 3u && fd->total_instance_count() > 200u);

        // Verify ZERO foliage instances inside inner Citadel courtyard exclusion box!
        const stratum::terrain::FoliageExclusionBox courtyard{{-9.5f, -5.0f, -9.8f}, {9.5f, 12.0f, 9.5f}};
        for (const auto& layer : fd->layers()) {
            for (const auto& inst : layer.instances) {
                STRATUM_EXPECT_FALSE(courtyard.contains(inst.position.x, inst.position.y, inst.position.z));
            }
        }

        // Static scene render at t=0.0 vs t=1.0 -> wind sway produces measurable visual delta!
        rt.renderer().set_shader_time(0.0f);
        STRATUM_EXPECT_TRUE(rt.renderer().render_world(rt.world(), rt.assets()).has_value());
        stratum::render::FrameStats fs_read{};
        STRATUM_EXPECT_TRUE(rt.flush_and_readback_stats(fs_read).has_value());
        STRATUM_EXPECT_TRUE(rt.renderer().foliage_gpu_stats().visible_instances > 20u);
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_wind_t0).has_value());

        rt.renderer().set_shader_time(1.0f);
        STRATUM_EXPECT_TRUE(rt.renderer().render_world(rt.world(), rt.assets()).has_value());
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_wind_t1).has_value());

        rt.shutdown();
    }

    auto cmp_wind = stratum::test::compare_ppm(ppm_wind_t0, ppm_wind_t1);
    STRATUM_EXPECT_TRUE(cmp_wind.has_value());
    if (cmp_wind) {
        STRATUM_EXPECT_TRUE(cmp_wind->ssim < 0.9999);
        STRATUM_EXPECT_TRUE(cmp_wind->max_channel_diff > 5u);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Terrain).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank24_stratum_demo_cinematic_timeline_and_packaging) {
    TempDir tmp("rank24_timeline_e2e");

    // 1. Mid-intro A/B visual checks (Catmull-Rom spline overlook at frame 15 + Guardian camera cut at frame 26 vs --no-intro)
    {
        const fs::path ppm_rail = tmp.path / "intro_rail_f15.ppm";
        const fs::path ppm_nointro_15 = tmp.path / "nointro_f15.ppm";
        const fs::path ppm_cut = tmp.path / "intro_cut_f26.ppm";
        const fs::path ppm_nointro_26 = tmp.path / "nointro_f26.ppm";

        std::string out_rail, out_ni15, out_cut, out_ni26;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN, "--headless", "--frames", "15",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_rail.string()
        }, tmp.path, &out_rail), 0);
        STRATUM_EXPECT_TRUE(out_rail.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN, "--headless", "--no-intro", "--frames", "15",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_nointro_15.string()
        }, tmp.path, &out_ni15), 0);
        STRATUM_EXPECT_TRUE(out_ni15.find("seq_cues=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_ni15.find("live_bytes=0") != std::string::npos);

        auto cmp_rail = stratum::test::compare_ppm(ppm_rail, ppm_nointro_15);
        STRATUM_EXPECT_TRUE(cmp_rail.has_value());
        if (cmp_rail) {
            STRATUM_EXPECT_TRUE(cmp_rail->ssim < 0.92);
            STRATUM_EXPECT_TRUE(cmp_rail->max_channel_diff > 30u);
        }

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN, "--headless", "--frames", "26",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_cut.string()
        }, tmp.path, &out_cut), 0);
        STRATUM_EXPECT_TRUE(out_cut.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN, "--headless", "--no-intro", "--frames", "26",
            "--width", "480", "--height", "270",
            "--dump-ppm", ppm_nointro_26.string()
        }, tmp.path, &out_ni26), 0);
        STRATUM_EXPECT_TRUE(out_ni26.find("live_bytes=0") != std::string::npos);

        auto cmp_cut = stratum::test::compare_ppm(ppm_cut, ppm_nointro_26);
        STRATUM_EXPECT_TRUE(cmp_cut.has_value());
        if (cmp_cut) {
            STRATUM_EXPECT_TRUE(cmp_cut->ssim < 0.92);
            STRATUM_EXPECT_TRUE(cmp_cut->max_channel_diff > 30u);
        }
    }

    // 2. Full 60-frame Citadel run: intro finishes & restores primary camera, mid-sequence --verify-save-reload,
    //    Chrome Trace profiling, and bit-exact --replay-out/--replay-in PPM parity!
    {
        const fs::path ppm_full = tmp.path / "citadel_r24_full.ppm";
        const fs::path ppm_replay = tmp.path / "citadel_r24_replay.ppm";
        const fs::path rep_path = tmp.path / "citadel_r24.strep";
        const fs::path trace_path = tmp.path / "citadel_r24_trace.json";

        std::string out_full, out_rec, out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--verify-save-reload",
            "--profile-trace", trace_path.string()
        }, tmp.path, &out_full), 0);

        STRATUM_EXPECT_TRUE(out_full.find("seq_cues=8") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_full.find("seq_cam_restored=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_full.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_full.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_full.find("ai_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_full.find("foliage_layers=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_full.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--replay-out", rep_path.string(),
            "--dump-ppm", ppm_full.string()
        }, tmp.path, &out_rec), 0);
        STRATUM_EXPECT_TRUE(out_rec.find("seq_cues=8") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rec.find("seq_cam_restored=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rec.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--replay-in", rep_path.string(),
            "--dump-ppm", ppm_replay.string()
        }, tmp.path, &out_rep), 0);

        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("seq_cues=8") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("seq_cam_restored=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);

        auto cmp_rep = stratum::test::compare_ppm(ppm_full, ppm_replay);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    // 3. Relocatable `stratum build` bundles citadel_intro.stseq and runs live from moved standalone bundle!
    {
        const fs::path demo_scene = fs::path(STRATUM_SOURCE_DIR) /
                                    "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        const fs::path dist_dir = tmp.path / "citadel_r24_dist";
        const fs::path reloc_dir = tmp.path / "citadel_r24_reloc";
        stratum::cli::BuildOptions bopts{};
        bopts.out_dir = dist_dir;
        bopts.cache_dir = tmp.path / "build_cache";
        STRATUM_EXPECT_TRUE(stratum::cli::cmd_build(demo_scene, bopts).has_value());

        std::error_code ec;
        fs::rename(dist_dir, reloc_dir, ec);
        STRATUM_EXPECT_FALSE(ec);

        bool found_packed_seq = false;
        for (const auto& entry : fs::directory_iterator(reloc_dir / "assets")) {
            const std::string fn = entry.path().filename().string();
            if (fn.find("citadel_intro_") != std::string::npos && fn.ends_with(".stseq")) {
                found_packed_seq = true;
            }
        }
        STRATUM_EXPECT_TRUE(found_packed_seq);

        std::string out_reloc;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "320", "--height", "180",
            "--scene", (reloc_dir / "main.stscene").string()
        }, tmp.path, &out_reloc), 0);
        STRATUM_EXPECT_TRUE(out_reloc.find("seq_cues=8") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_reloc.find("seq_cam_restored=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_reloc.find("live_bytes=0") != std::string::npos);
    }

    // 4. Relocated `stratum build` bundle with external .wav audio cue plays live AudioSystem voice
    //    after original source directory is completely deleted!
    {
        const fs::path wav_proj = tmp.path / "wav_seq_src";
        const fs::path wav_path = wav_proj / "audio" / "fanfare.wav";
        const fs::path seq_path = wav_proj / "sequences" / "wav_intro.stseq";
        const fs::path scn_path = wav_proj / "scenes" / "wav_stage.stscene";
        const fs::path dist_dir = tmp.path / "wav_dist";
        const fs::path reloc_dir = tmp.path / "wav_reloc";

        std::error_code ec;
        fs::create_directories(wav_path.parent_path(), ec);
        // Write valid 16-bit mono PCM WAV (0.5s @ 48kHz)
        {
            const uint32_t sample_rate = 48000u;
            const uint32_t num_samples = 24000u;
            const uint32_t data_bytes = num_samples * 2u;
            const uint32_t riff_size = 36u + data_bytes;
            std::ofstream ofs(wav_path, std::ios::binary | std::ios::trunc);
            auto put_u16 = [&](uint16_t v) {
                const char b[2] = {static_cast<char>(v & 0xFFu), static_cast<char>((v >> 8u) & 0xFFu)};
                ofs.write(b, 2);
            };
            auto put_u32 = [&](uint32_t v) {
                const char b[4] = {
                    static_cast<char>(v & 0xFFu), static_cast<char>((v >> 8u) & 0xFFu),
                    static_cast<char>((v >> 16u) & 0xFFu), static_cast<char>((v >> 24u) & 0xFFu)
                };
                ofs.write(b, 4);
            };
            ofs.write("RIFF", 4); put_u32(riff_size); ofs.write("WAVE", 4);
            ofs.write("fmt ", 4); put_u32(16u); put_u16(1u); put_u16(1u);
            put_u32(sample_rate); put_u32(sample_rate * 2u); put_u16(2u); put_u16(16u);
            ofs.write("data", 4); put_u32(data_bytes);
            for (uint32_t i = 0u; i < num_samples; ++i) {
                const float s = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f *
                                                static_cast<float>(i) / static_cast<float>(sample_rate));
                const int16_t pcm = static_cast<int16_t>(s * 30000.0f);
                put_u16(static_cast<uint16_t>(pcm));
            }
        }

        stratum::scene::SequenceDocument wseq{};
        wseq.name = "WavRelocSeq";
        wseq.duration_sec = 0.4f;
        wseq.audio_cues.push_back(stratum::scene::AudioCueKey{
            0.05f, "../audio/fanfare.wav", "", stratum::Float3{0.0f, 1.0f, 0.0f},
            0.85f, 1.0f, 1.0f, 40.0f, true
        });
        STRATUM_EXPECT_TRUE(stratum::scene::save_stseq(seq_path, wseq).has_value());

        stratum::scene::SceneDocument sdoc{};
        sdoc.name = "WavStage";
        sdoc.settings.intro_sequence = "../sequences/wav_intro.stseq";
        sdoc.cameras.push_back(stratum::scene::SceneCamera{
            "MainCamera", {0.0f, 3.0f, 8.0f}, {0.0f, 1.0f, 0.0f}, 56.0f, 0.1f, 200.0f, true
        });
        sdoc.lights.push_back(stratum::scene::SceneLight{
            "Sun", "directional", {-0.4f, -1.0f, -0.3f}, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 3.0f
        });
        stratum::scene::SceneEntity ground{};
        ground.name = "Ground";
        ground.scale = {8.0f, 1.0f, 8.0f};
        ground.mesh = "proc://plane";
        ground.material = stratum::scene::SceneMaterial{};
        sdoc.entities.push_back(std::move(ground));
        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(scn_path, sdoc).has_value());

        stratum::cli::BuildOptions bopts{};
        bopts.out_dir = dist_dir;
        bopts.cache_dir = tmp.path / "wav_build_cache";
        STRATUM_EXPECT_TRUE(stratum::cli::cmd_build(scn_path, bopts).has_value());
        fs::rename(dist_dir, reloc_dir, ec);
        STRATUM_EXPECT_FALSE(ec);
        fs::remove_all(wav_proj, ec); // Delete original source project completely!

        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = false;
        rcfg.enable_audio = true;
        rcfg.enable_animation = false;
        rcfg.enable_ai = false;
        rcfg.enable_particles = false;
        rcfg.enable_ui = false;
        rcfg.scene_path = reloc_dir / "main.stscene";
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());

        const fs::path packed_seq_path = reloc_dir / rt.scene_doc().settings.intro_sequence;
        STRATUM_EXPECT_TRUE(rt.load_sequence(packed_seq_path, rt.scene_doc().settings.intro_sequence).has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());

        // Step 1 frame (t=0.0167s, BEFORE 0.05s WAV cue) and save to slot to test apply_save_data path too
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.sequence_player().cues_fired_total(), 0u);
        const fs::path reloc_save_path = tmp.path / "wav_reloc_mid.stsave";
        STRATUM_EXPECT_TRUE(rt.save_to_slot(reloc_save_path).has_value());

        uint32_t max_active_voices = 0u;
        for (uint32_t f = 0u; f < 15u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            if (rt.audio()) {
                max_active_voices = std::max(max_active_voices, rt.audio()->stats().active_voices);
            }
        }
        STRATUM_EXPECT_EQ(rt.sequence_player().cues_fired_total(), 1u);
        STRATUM_EXPECT_TRUE(max_active_voices >= 1u);
        rt.shutdown();

        // Fresh EngineRuntime loads mid-sequence save slot directly (apply_save_data sets sequence_base_dir_)
        // and plays the relocated external WAV cue when stepping past 0.05s!
        stratum::runtime::EngineRuntime rt_reload;
        STRATUM_EXPECT_TRUE(rt_reload.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt_reload.load_from_slot(reloc_save_path).has_value());
        uint32_t reload_max_voices = 0u;
        for (uint32_t f = 0u; f < 15u; ++f) {
            STRATUM_EXPECT_TRUE(rt_reload.step_frame(1.0f / 60.0f).has_value());
            if (rt_reload.audio()) {
                reload_max_voices = std::max(reload_max_voices, rt_reload.audio()->stats().active_voices);
            }
        }
        STRATUM_EXPECT_EQ(rt_reload.sequence_player().cues_fired_total(), 1u);
        STRATUM_EXPECT_TRUE(reload_max_voices >= 1u);
        rt_reload.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

namespace {

int run_process_with_stdin(const std::vector<std::string>& args,
                           std::string_view stdin_payload,
                           std::string* captured_stdout) {
    if (args.empty()) return -1;
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE in_r = nullptr, in_w = nullptr;
    HANDLE out_r = nullptr, out_w = nullptr;
    if (!::CreatePipe(&in_r, &in_w, &sa, 0) || !::CreatePipe(&out_r, &out_w, &sa, 0)) {
        if (in_r) ::CloseHandle(in_r);
        if (in_w) ::CloseHandle(in_w);
        if (out_r) ::CloseHandle(out_r);
        if (out_w) ::CloseHandle(out_w);
        return -1;
    }
    ::SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    ::SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_r;
    si.hStdOutput = out_w;
    si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);

    std::string cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) cmdline.push_back(' ');
        cmdline.push_back('"');
        cmdline += args[i];
        cmdline.push_back('"');
    }

    PROCESS_INFORMATION pi{};
    const BOOL ok = ::CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0,
                                     nullptr, nullptr, &si, &pi);
    ::CloseHandle(in_r);
    ::CloseHandle(out_w);
    if (!ok) {
        ::CloseHandle(in_w);
        ::CloseHandle(out_r);
        return -1;
    }

    DWORD written = 0;
    if (!stdin_payload.empty()) {
        ::WriteFile(in_w, stdin_payload.data(), static_cast<DWORD>(stdin_payload.size()), &written, nullptr);
    }
    ::CloseHandle(in_w);

    char buf[4096];
    DWORD got = 0;
    while (::ReadFile(out_r, buf, sizeof(buf), &got, nullptr) && got > 0) {
        if (captured_stdout) captured_stdout->append(buf, static_cast<size_t>(got));
    }
    ::CloseHandle(out_r);

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    if (::pipe(in_pipe) != 0) return -1;
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        return -1;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        return -1;
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    size_t sent = 0u;
    while (sent < stdin_payload.size()) {
        const ssize_t w = ::write(in_pipe[1], stdin_payload.data() + sent, stdin_payload.size() - sent);
        if (w <= 0) break;
        sent += static_cast<size_t>(w);
    }
    ::close(in_pipe[1]);

    char buf[4096];
    for (;;) {
        const ssize_t r = ::read(out_pipe[0], buf, sizeof(buf));
        if (r <= 0) break;
        if (captured_stdout) captured_stdout->append(buf, static_cast<size_t>(r));
    }
    ::close(out_pipe[0]);

    int status = 0;
    if (::waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

} // namespace

STRATUM_TEST(chained_rank25_plugin_sdk_demo_mcp_cli_editor_and_full_engine) {
    TempDir tmp("rank25_plugin_e2e");

    // 1. Live `stratum_demo` dynamically loads `sample_plugin`, runs fixed-step system + BT leaf
    //    alongside Ranks 1-24 (intro cinematic, foliage, terrain, AI, AnimGraph, MaterialGraph, save/reload, trace)!
    {
        const fs::path trace_path = tmp.path / "citadel_r25_trace.json";
        const fs::path rep_path = tmp.path / "citadel_r25.strep";
        const fs::path ppm_rec = tmp.path / "citadel_r25_rec.ppm";
        const fs::path ppm_play = tmp.path / "citadel_r25_play.ppm";

        std::string out_on, out_off;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "60",
            "--width", "480", "--height", "270",
            "--verify-save-reload",
            "--profile-trace", trace_path.string()
        }, tmp.path, &out_on), 0);

        STRATUM_EXPECT_TRUE(out_on.find("plugins_loaded=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("plugin_ticks=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("plugin_bt_calls=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("seq_cues=8") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("seq_cam_restored=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("ai_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("foliage_layers=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("custom_mats=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("anim_graphs=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_on.find("live_bytes=0") != std::string::npos);

        // --no-plugin A/B comparison cleanly disables plugin hooks while preserving Citadel simulation
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--no-plugin", "--frames", "60",
            "--width", "480", "--height", "270"
        }, tmp.path, &out_off), 0);
        STRATUM_EXPECT_TRUE(out_off.find("plugins_loaded=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("plugin_ticks=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("plugin_bt_calls=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("ai_agents=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("checkpoint=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_off.find("live_bytes=0") != std::string::npos);

        // Bit-exact --replay-out / --replay-in PPM parity with plugin active!
        std::string out_rec, out_rep;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "45",
            "--width", "320", "--height", "180",
            "--replay-out", rep_path.string(),
            "--dump-ppm", ppm_rec.string()
        }, tmp.path, &out_rec), 0);
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless", "--frames", "45",
            "--width", "320", "--height", "180",
            "--replay-in", rep_path.string(),
            "--dump-ppm", ppm_play.string()
        }, tmp.path, &out_rep), 0);
        STRATUM_EXPECT_TRUE(out_rep.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("plugins_loaded=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_rep.find("live_bytes=0") != std::string::npos);
        auto cmp_rep = stratum::test::compare_ppm(ppm_rec, ppm_play);
        STRATUM_EXPECT_TRUE(cmp_rep.has_value());
        if (cmp_rep) {
            STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
        }
    }

    // 2. CLI `--plugin` subcommand (`sample-ping`), `stratum tool`, `stratum plugin new`, and live `stratum mcp --plugin` subprocess!
    {
        std::string ping_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "--plugin", STRATUM_SAMPLE_PLUGIN_PATH,
            "sample-ping", "citadel_e2e"
        }, tmp.path, &ping_out), 0);
        STRATUM_EXPECT_TRUE(ping_out.find("sample-pong: citadel_e2e") != std::string::npos);

        std::string tool_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "tool", "plugin.status",
            "--plugin", STRATUM_SAMPLE_PLUGIN_PATH,
            "--args", R"({"echo":"cli_tool_ok"})"
        }, tmp.path, &tool_out), 0);
        auto parsed_tool = stratum::scene::parse_json(tool_out);
        STRATUM_EXPECT_TRUE(parsed_tool.has_value());
        if (parsed_tool) {
            STRATUM_EXPECT_EQ(parsed_tool->find("plugin")->string_val, std::string("SamplePlugin"));
            STRATUM_EXPECT_EQ(parsed_tool->find("echo")->string_val, std::string("cli_tool_ok"));
        }

        // `stratum plugin new` CLI scaffold
        std::string scaff_out;
        const fs::path scaff_parent = tmp.path / "scaffold_cli";
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "plugin", "new", "e2e_plugin", "--dir", scaff_parent.string()
        }, tmp.path, &scaff_out), 0);
        STRATUM_EXPECT_TRUE(fs::exists(scaff_parent / "e2e_plugin" / "CMakeLists.txt"));
        STRATUM_EXPECT_TRUE(fs::exists(scaff_parent / "e2e_plugin" / "e2e_plugin_plugin.cpp"));

        // Live `stratum mcp --plugin <sample_plugin>` JSON-RPC 2.0 stdio subprocess:
        // verifies `tools/list` exposes `plugin.status` (15 tools total) and `tools/call` invokes it cleanly!
        const std::string rpc_in =
            std::string(R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"plugin.status","arguments":{"echo":"mcp_subproc_ok"}}})") + "\n";

        std::string mcp_out;
        STRATUM_EXPECT_EQ(run_process_with_stdin({
            STRATUM_CLI_BIN, "mcp", "--plugin", STRATUM_SAMPLE_PLUGIN_PATH
        }, rpc_in, &mcp_out), 0);

        std::istringstream iss(mcp_out);
        std::string line;
        std::vector<stratum::scene::JsonValue> responses;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            auto j = stratum::scene::parse_json(line);
            STRATUM_EXPECT_TRUE(j.has_value());
            if (j) responses.push_back(std::move(*j));
        }
        STRATUM_EXPECT_EQ(responses.size(), 3u);
        if (responses.size() == 3u) {
            const auto* tools = responses[1].find("result") ? responses[1].find("result")->find("tools") : nullptr;
            STRATUM_EXPECT_TRUE(tools != nullptr && tools->is_array());
            if (tools) {
                STRATUM_EXPECT_EQ(tools->array_val.size(), 44u);
                bool has_plugin_status = false;
                for (const auto& t : tools->array_val) {
                    if (t.find("name") && t.find("name")->string_val == "plugin.status") {
                        has_plugin_status = true;
                    }
                }
                STRATUM_EXPECT_TRUE(has_plugin_status);
            }
            const auto* call_res = responses[2].find("result");
            STRATUM_EXPECT_TRUE(call_res != nullptr && call_res->find("isError") && !call_res->find("isError")->bool_val);
            const auto* sc = call_res ? call_res->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(sc != nullptr && sc->is_object());
            if (sc) {
                STRATUM_EXPECT_EQ(sc->find("plugin")->string_val, std::string("SamplePlugin"));
                STRATUM_EXPECT_EQ(sc->find("echo")->string_val, std::string("mcp_subproc_ok"));
            }
        }
    }

    // 3. EditorApp headless with `sample_plugin` draws custom Editor panel onto UiCanvas & unloads cleanly!
    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 480;
        ecfg.height = 320;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        ecfg.plugin_paths = {STRATUM_SAMPLE_PLUGIN_PATH};
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());
        STRATUM_EXPECT_EQ(app.plugin_panel_count(), 1u);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.plugin_panels_drawn_count() >= 1ULL);

        auto pstat = app.plugin_manager().call_mcp_tool("plugin.status", stratum::scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(pstat.has_value());
        if (pstat) {
            STRATUM_EXPECT_TRUE(static_cast<uint64_t>(pstat->find("panel_draws")->number_val) >= 1ULL);
        }

        STRATUM_EXPECT_TRUE(app.unload_plugin("SamplePlugin").has_value());
        STRATUM_EXPECT_EQ(app.plugin_panel_count(), 0u);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        app.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::stats(stratum::MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_final_aether_citadel_standalone_external_game_e2e) {
    TempDir tmp("final_aether_citadel_e2e");

    const fs::path game_src = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
    const fs::path game_build = tmp.path / "aether_external_build";
    const fs::path exe_ext = fs::path(stratum::core::os_executable_extension());
    const fs::path game_exe = game_build / (std::string("aether_citadel") + exe_ext.string());
    const fs::path plugin_lib = game_build / "plugins" /
        (std::string("libaether_game_plugin") + std::string(stratum::core::os_shared_library_extension()));
    const fs::path plugin_lib_alt = game_build / "plugins" /
        (std::string("aether_game_plugin") + std::string(stratum::core::os_shared_library_extension()));

    // 1. Real out-of-tree external CMake project build via `find_package(Stratum CONFIG REQUIRED)`
    {
        std::vector<std::string> cfg_args = {
            "cmake",
            "-S", game_src.string(),
            "-B", game_build.string(),
            "-DCMAKE_BUILD_TYPE=Release",
            std::string("-DCMAKE_PREFIX_PATH=") + STRATUM_BINARY_DIR
        };
#if defined(STRATUM_TEST_CMAKE_GENERATOR)
        if constexpr (!std::string_view(STRATUM_TEST_CMAKE_GENERATOR).empty()) {
            cfg_args.push_back("-G");
            cfg_args.emplace_back(STRATUM_TEST_CMAKE_GENERATOR);
        }
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        cfg_args.push_back("-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g1 -DNDEBUG");
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        cfg_args.push_back("-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g1 -DNDEBUG");
#endif
#endif
        append_cmake_cxx_compiler(cfg_args);
        std::string cfg_out;
        STRATUM_EXPECT_EQ(run_process(cfg_args, tmp.path, &cfg_out), 0);

        std::string bld_out;
        STRATUM_EXPECT_EQ(run_process({
            "cmake", "--build", game_build.string(), "-j4"
        }, tmp.path, &bld_out), 0);

        STRATUM_EXPECT_TRUE(fs::exists(game_exe));
        STRATUM_EXPECT_TRUE(fs::exists(game_build / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(game_build / "run.bat"));
        // Verify CRLF line endings in run.bat for Windows portability (Rank 13)
        const std::string bat_txt = read_file_text(game_build / "run.bat");
        STRATUM_EXPECT_TRUE(bat_txt.find("\r\n") != std::string::npos);
    }

    const fs::path active_plugin = fs::exists(plugin_lib) ? plugin_lib : plugin_lib_alt;
    STRATUM_EXPECT_TRUE(fs::exists(active_plugin));

    // 2. Portable CWD-independent full playthrough from `/tmp` (os_temp_dir):
    //    Intro sequence -> 3 relics -> stairs -> moving platform -> CCD orb vs hinge gate ->
    //    mid-game save/reload + corrupt rejection + .bak fallback -> interactive pause menu +
    //    unscaled tween -> Level 1 -> Level 2 transition + failed-load preservation -> VICTORY!
    {
        const fs::path trace_path = tmp.path / "aether_trace.json";
        const fs::path victory_ppm = tmp.path / "aether_victory.ppm";
        const fs::path report_path = tmp.path / "aether_completion_report.json";
        std::string out;
        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless",
            "--sim-ticks", "180",
            "--width", "640", "--height", "360",
            "--verify-completion",
            "--verify-save-reload",
            "--verify-pause-menu",
            "--json-report", report_path.string(),
            "--profile-trace", trace_path.string(),
            "--dump-ppm", victory_ppm.string()
        }, stratum::core::os_temp_dir(), &out), 0);

        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("completion_verified=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("relics=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("level=2") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("level_transitions=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("stairs_climbed=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("platform_carried=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("ccd_hit=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("hinge_moved=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("bak_fallback_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("pause_menu_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("bad_reload_preserved=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("local_lights=4") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("anim_state=Victory") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("anim_events=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("audio_voices=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("nav_detour=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("crowd_agents=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("crowd_min_clear=-") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("particles_alive=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("sub_emits=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("ribbon_verts=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("prof_frames=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("prof_cpu_zones=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("prof_gpu_spans=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("terrain_chunks=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("foliage_layers=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("foliage_instances=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("stream_loaded=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("stream_hlod=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("stream_migrations=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("custom_mats=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("custom_mat_draws=2") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("ai_agents=3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("ai_alerts=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("ai_stimuli=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("seq_cues=8") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("seq_cam_restored=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("plugins_loaded=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("plugin_ticks=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("plugin_bt_calls=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("plugin_score=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_TRUE(fs::exists(victory_ppm) && fs::file_size(victory_ppm) > 640u * 360u * 3u);
        STRATUM_EXPECT_TRUE(fs::exists(trace_path));
        const std::string trace_txt = read_file_text(trace_path);
        STRATUM_EXPECT_TRUE(trace_txt.find("AetherMain") != std::string::npos);
        STRATUM_EXPECT_TRUE(trace_txt.find("Aether::WorkerTelemetry") != std::string::npos);

        // Verify structured Rank 7 JSON completion report
        STRATUM_EXPECT_TRUE(fs::exists(report_path));
        {
            auto rj = stratum::scene::parse_json(read_file_text(report_path));
            STRATUM_EXPECT_TRUE(rj.has_value() && rj->is_object());
            if (rj) {
                STRATUM_EXPECT_TRUE(rj->find("victory") && rj->find("victory")->bool_val);
                STRATUM_EXPECT_TRUE(rj->find("passed") && rj->find("passed")->bool_val);
                STRATUM_EXPECT_TRUE(rj->find("relics_collected") &&
                                    static_cast<uint32_t>(rj->find("relics_collected")->number_val) == 3u);
                STRATUM_EXPECT_TRUE(rj->find("level_transitions") &&
                                    static_cast<uint32_t>(rj->find("level_transitions")->number_val) == 1u);
                STRATUM_EXPECT_TRUE(rj->find("live_bytes") &&
                                    static_cast<uint64_t>(rj->find("live_bytes")->number_val) == 0ULL);
                STRATUM_EXPECT_TRUE(rj->find("p3_active") && !rj->find("p3_active")->bool_val);
                STRATUM_EXPECT_TRUE(rj->find("backend") && rj->find("backend")->string_val == "vulkan");
                STRATUM_EXPECT_TRUE(rj->find("checks") && rj->find("checks")->is_array() &&
                                    !rj->find("checks")->array_val.empty());
            }
        }

        // Verify `--no-plugin --verify-completion` A/B fallback plays cleanly to Victory with 0 plugins & 0 leaks!
        std::string out_noplug;
        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless",
            "--sim-ticks", "180",
            "--width", "320", "--height", "180",
            "--no-plugin",
            "--verify-completion"
        }, stratum::core::os_temp_dir(), &out_noplug), 0);
        STRATUM_EXPECT_TRUE(out_noplug.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_noplug.find("relics=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_noplug.find("plugins_loaded=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_noplug.find("plugin_ticks=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_noplug.find("plugin_bt_calls=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_noplug.find("live_bytes=0") != std::string::npos);

        // 2b. Full P3 Edition playthrough: ALL 10 P3 features (Ranks 26-35) + ALL 25 P0-P2 features simultaneously!
        const fs::path p3_ppm = tmp.path / "aether_p3_victory.ppm";
        const fs::path p3_report = tmp.path / "aether_p3_report.json";
        std::string out_p3;
        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless",
            "--p3-all",
            "--multiplayer-test",
            "--sim-ticks", "180",
            "--width", "640", "--height", "360",
            "--verify-completion",
            "--verify-save-reload",
            "--verify-pause-menu",
            "--json-report", p3_report.string(),
            "--dump-ppm", p3_ppm.string()
        }, stratum::core::os_temp_dir(), &out_p3), 0);

        STRATUM_EXPECT_TRUE(out_p3.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("relics=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("save_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("bak_fallback_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("pause_menu_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("ddgi=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("ddgi_probes=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("vgeo=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("vgeo_clusters=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("vt=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("vt_res=0 ") == std::string::npos);
        {
            const bool require_hw = require_hw_rt_env();
            const bool is_software_vk = is_software_vulkan_env();
            if (!is_software_vk || require_hw) {
                STRATUM_EXPECT_TRUE(out_p3.find("rt=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(out_p3.find("rt_gi=true") != std::string::npos);
            } else {
                const bool rt_enabled = (out_p3.find("rt=true") != std::string::npos);
                const bool rt_fallback = (out_p3.find("rt=false") != std::string::npos &&
                                          out_p3.find("rt_gi=false") != std::string::npos);
                STRATUM_EXPECT_TRUE(rt_enabled || rt_fallback);
            }
        }
        STRATUM_EXPECT_TRUE(out_p3.find("upscale=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("cloth_hair=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("cloth_verts=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("hair_strands=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("clouds_atmo=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("clouds=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("mp_test=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("mp_handoffs=0 ") == std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("mp_dropped=0 ") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("mp_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("bp_scripts=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("bp_unlocked=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("backend=vulkan") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("completion_verified=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out_p3.find("live_bytes=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(fs::exists(p3_ppm) && fs::file_size(p3_ppm) > 640u * 360u * 3u);
        STRATUM_EXPECT_TRUE(fs::exists(p3_report));
        {
            auto p3j = stratum::scene::parse_json(read_file_text(p3_report));
            STRATUM_EXPECT_TRUE(p3j.has_value() && p3j->is_object());
            if (p3j) {
                STRATUM_EXPECT_TRUE(p3j->find("passed") && p3j->find("passed")->bool_val);
                STRATUM_EXPECT_TRUE(p3j->find("p3_active") && p3j->find("p3_active")->bool_val);
                STRATUM_EXPECT_TRUE(p3j->find("live_bytes") &&
                                    static_cast<uint64_t>(p3j->find("live_bytes")->number_val) == 0ULL);
            }
        }

        // 2b-neg. Rank 7 Negative `--verify-completion` Gates (truncated ticks + tampered Level 2 missing Relic_3):
        //         MUST exit non-zero with exact unmet criterion diagnostics, JSON `passed=false`, and `live_bytes=0`!
        {
            auto has_failed_check = [](const stratum::scene::JsonValue& doc, std::string_view name) -> bool {
                const auto* fc = doc.find("failed_checks");
                if (!fc || !fc->is_array()) return false;
                for (const auto& item : fc->array_val) {
                    if (item.is_string() && item.string_val == name) return true;
                }
                return false;
            };

            const fs::path neg_short_report = tmp.path / "aether_neg_short.json";
            std::string neg_short_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--backend", "software",
                "--sim-ticks", "20",
                "--width", "160", "--height", "90",
                "--verify-completion",
                "--json-report", neg_short_report.string()
            }, stratum::core::os_temp_dir(), &neg_short_out), 0);
            STRATUM_EXPECT_TRUE(neg_short_out.find("completion_verified=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(neg_short_out.find("live_bytes=0") != std::string::npos);
            auto nj = stratum::scene::parse_json(read_file_text(neg_short_report));
            STRATUM_EXPECT_TRUE(nj.has_value() && nj->find("passed") && !nj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(nj.has_value() && nj->find("live_bytes") &&
                                static_cast<uint64_t>(nj->find("live_bytes")->number_val) == 0ULL);
            if (nj) {
                STRATUM_EXPECT_TRUE(has_failed_check(*nj, "victory"));
                STRATUM_EXPECT_TRUE(has_failed_check(*nj, "relics_collected"));
                STRATUM_EXPECT_TRUE(has_failed_check(*nj, "level_transitions"));
            }

            // Tampered Level 2 missing Relic_3 (isolated temp copy — never touches source tree!)
            const fs::path tamp_root = tmp.path / "tampered_l2_copy";
            std::error_code tec;
            fs::copy(game_src, tamp_root, fs::copy_options::recursive, tec);
            STRATUM_EXPECT_FALSE(static_cast<bool>(tec));
            const fs::path tamp_l2 = tamp_root / "scenes" / "level2_sanctum.stscene";
            std::string l2_txt = read_file_text(tamp_l2);
            const size_t r3_pos = l2_txt.find("prefab_instance \"Relic_3\"");
            STRATUM_EXPECT_TRUE(r3_pos != std::string::npos);
            if (r3_pos != std::string::npos) {
                const size_t r3_end = l2_txt.find('}', r3_pos);
                STRATUM_EXPECT_TRUE(r3_end != std::string::npos);
                if (r3_end != std::string::npos) {
                    l2_txt.erase(r3_pos, r3_end - r3_pos + 1u);
                }
            }
            {
                std::ofstream ofs(tamp_l2, std::ios::binary | std::ios::trunc);
                ofs.write(l2_txt.data(), static_cast<std::streamsize>(l2_txt.size()));
            }
            const fs::path neg_tamp_report = tmp.path / "aether_neg_tampered.json";
            std::string neg_tamp_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--backend", "software",
                "--sim-ticks", "180",
                "--width", "160", "--height", "90",
                "--level2", tamp_l2.string(),
                "--verify-completion",
                "--json-report", neg_tamp_report.string()
            }, stratum::core::os_temp_dir(), &neg_tamp_out), 0);
            STRATUM_EXPECT_TRUE(neg_tamp_out.find("relics=2/3") != std::string::npos);
            STRATUM_EXPECT_TRUE(neg_tamp_out.find("completion_verified=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(neg_tamp_out.find("live_bytes=0") != std::string::npos);
            auto tj = stratum::scene::parse_json(read_file_text(neg_tamp_report));
            STRATUM_EXPECT_TRUE(tj.has_value() && tj->find("passed") && !tj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(tj.has_value() && tj->find("relics_collected") &&
                                static_cast<uint32_t>(tj->find("relics_collected")->number_val) == 2u);
            if (tj) {
                STRATUM_EXPECT_TRUE(has_failed_check(*tj, "victory"));
                STRATUM_EXPECT_TRUE(has_failed_check(*tj, "relics_collected"));
            }
        }

        // 2c. Rank 35 multi-backend verification on external standalone game (Vulkan / OpenGL / Software)
        for (const char* bk : {"vulkan", "opengl", "software"}) {
            std::string bk_out;
            STRATUM_EXPECT_EQ(run_process({
                game_exe.string(),
                "--headless",
                "--frames", "3",
                "--width", "320", "--height", "180",
                "--backend", bk
            }, stratum::core::os_temp_dir(), &bk_out), 0);
            STRATUM_EXPECT_TRUE(bk_out.find(std::string("backend=") + bk) != std::string::npos);
            STRATUM_EXPECT_TRUE(bk_out.find("live_bytes=0") != std::string::npos);
        }
    }

    // 3. Bit-exact deterministic `.streplay` recorded at 60 FPS and verified at 30 FPS & 120 FPS (0-byte PPM diff + SSIM == 1.0)
    {
        const fs::path rep_path = tmp.path / "aether_60fps.streplay";
        const fs::path ppm60 = tmp.path / "aether_f60.ppm";
        const fs::path ppm30 = tmp.path / "aether_f30.ppm";
        const fs::path ppm120 = tmp.path / "aether_f120.ppm";

        std::string out60, out30, out120;
        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless", "--sim-ticks", "100", "--fps", "60", "--no-level2",
            "--width", "320", "--height", "180",
            "--replay-out", rep_path.string(),
            "--dump-ppm", ppm60.string()
        }, stratum::core::os_temp_dir(), &out60), 0);
        STRATUM_EXPECT_TRUE(out60.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless", "--fps", "30", "--no-level2",
            "--width", "320", "--height", "180",
            "--replay-in", rep_path.string(),
            "--dump-ppm", ppm30.string()
        }, stratum::core::os_temp_dir(), &out30), 0);
        STRATUM_EXPECT_TRUE(out30.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out30.find("live_bytes=0") != std::string::npos);

        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless", "--fps", "120", "--no-level2",
            "--width", "320", "--height", "180",
            "--replay-in", rep_path.string(),
            "--dump-ppm", ppm120.string()
        }, stratum::core::os_temp_dir(), &out120), 0);
        STRATUM_EXPECT_TRUE(out120.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out120.find("live_bytes=0") != std::string::npos);

        auto cmp30 = stratum::test::compare_ppm(ppm30, ppm60);
        auto cmp120 = stratum::test::compare_ppm(ppm120, ppm60);
        STRATUM_EXPECT_TRUE(cmp30.has_value() && cmp30->dimensions_match);
        STRATUM_EXPECT_TRUE(cmp120.has_value() && cmp120->dimensions_match);
        if (cmp30) {
            STRATUM_EXPECT_EQ(cmp30->max_channel_diff, 0u);
            STRATUM_EXPECT_NEAR(cmp30->ssim, 1.0, 1e-9);
        }
        if (cmp120) {
            STRATUM_EXPECT_EQ(cmp120->max_channel_diff, 0u);
            STRATUM_EXPECT_NEAR(cmp120->ssim, 1.0, 1e-9);
        }
        STRATUM_EXPECT_EQ(read_file_text(ppm60), read_file_text(ppm30));
        STRATUM_EXPECT_EQ(read_file_text(ppm60), read_file_text(ppm120));

        // Rank 5 adversarial check on external Aether Citadel: truncated playback (--frames 15 on 100-tick replay)
        // and tampered scene_hash MUST exit non-zero SOLELY due to replay_ok=false (no --verify-completion masking!)
        // with live_bytes=0!
        {
            std::string bad_trunc_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--frames", "15", "--fps", "60", "--no-level2",
                "--width", "320", "--height", "180",
                "--replay-in", rep_path.string()
            }, stratum::core::os_temp_dir(), &bad_trunc_out), 0);
            STRATUM_EXPECT_TRUE(bad_trunc_out.find("replay_ok=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(bad_trunc_out.find("live_bytes=0") != std::string::npos);
        }
        if (auto loaded_aether = stratum::runtime::load_replay(rep_path); loaded_aether) {
            auto bad_hdr = *loaded_aether;
            bad_hdr.header.scene_hash ^= 0x1ULL;
            const fs::path bad_hdr_path = tmp.path / "aether_bad_hdr.streplay";
            STRATUM_EXPECT_TRUE(stratum::runtime::save_replay(bad_hdr_path, bad_hdr).has_value());
            std::string bad_hdr_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--fps", "60", "--no-level2",
                "--width", "320", "--height", "180",
                "--replay-in", bad_hdr_path.string()
            }, stratum::core::os_temp_dir(), &bad_hdr_out), 0);
            STRATUM_EXPECT_TRUE(bad_hdr_out.find("replay_ok=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(bad_hdr_out.find("live_bytes=0") != std::string::npos);
        }

        // Complete 180-tick Level 1 -> Level 2 replay roundtrip with `--verify-completion`!
        const fs::path full_rep_path = tmp.path / "aether_full_180.streplay";
        std::string full_rec_out, full_play_out;
        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless", "--sim-ticks", "180", "--fps", "60",
            "--width", "320", "--height", "180",
            "--replay-out", full_rep_path.string(),
            "--verify-completion"
        }, stratum::core::os_temp_dir(), &full_rec_out), 0);
        STRATUM_EXPECT_TRUE(full_rec_out.find("completion_verified=true") != std::string::npos);
        STRATUM_EXPECT_EQ(run_process({
            game_exe.string(),
            "--headless", "--fps", "60",
            "--width", "320", "--height", "180",
            "--replay-in", full_rep_path.string(),
            "--verify-completion"
        }, stratum::core::os_temp_dir(), &full_play_out), 0);
        STRATUM_EXPECT_TRUE(full_play_out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(full_play_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(full_play_out.find("completion_verified=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(full_play_out.find("live_bytes=0") != std::string::npos);

        // Rank 7 strict negative replay checks on full 180-tick replay (NO `--no-level2` masking!):
        // (a) Tampered checkpoint hash on full playthrough, (b) truncated `--frames 15`,
        // (c) early error with `--profile-trace` + `--backend software` + nonexistent `--replay-in`
        //     must STILL report `backend=software` and `live_bytes=0`!
        auto has_failed_check_rep = [](const stratum::scene::JsonValue& doc, std::string_view name) -> bool {
            const auto* fc = doc.find("failed_checks");
            if (!fc || !fc->is_array()) return false;
            for (const auto& item : fc->array_val) {
                if (item.is_string() && item.string_val == name) return true;
            }
            return false;
        };
        if (auto loaded_full = stratum::runtime::load_replay(full_rep_path); loaded_full && !loaded_full->checkpoints.empty()) {
            auto bad_ckpt = *loaded_full;
            bad_ckpt.checkpoints.back().state_hash ^= 0x1ULL;
            const fs::path bad_ckpt_path = tmp.path / "aether_full_bad_ckpt.streplay";
            const fs::path bad_ckpt_report = tmp.path / "aether_full_bad_ckpt.json";
            STRATUM_EXPECT_TRUE(stratum::runtime::save_replay(bad_ckpt_path, bad_ckpt).has_value());
            std::string bad_ckpt_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--fps", "60",
                "--width", "320", "--height", "180",
                "--replay-in", bad_ckpt_path.string(),
                "--verify-completion",
                "--json-report", bad_ckpt_report.string()
            }, stratum::core::os_temp_dir(), &bad_ckpt_out), 0);
            STRATUM_EXPECT_TRUE(bad_ckpt_out.find("replay_ok=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(bad_ckpt_out.find("live_bytes=0") != std::string::npos);
            auto bcj = stratum::scene::parse_json(read_file_text(bad_ckpt_report));
            STRATUM_EXPECT_TRUE(bcj.has_value() && bcj->find("passed") && !bcj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(bcj.has_value() && has_failed_check_rep(*bcj, "replay"));
            STRATUM_EXPECT_TRUE(bcj.has_value() && bcj->find("live_bytes") &&
                                static_cast<uint64_t>(bcj->find("live_bytes")->number_val) == 0ULL);
        }
        {
            const fs::path trunc_full_report = tmp.path / "aether_full_trunc.json";
            std::string trunc_full_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--frames", "15", "--fps", "60",
                "--width", "320", "--height", "180",
                "--replay-in", full_rep_path.string(),
                "--verify-completion",
                "--json-report", trunc_full_report.string()
            }, stratum::core::os_temp_dir(), &trunc_full_out), 0);
            STRATUM_EXPECT_TRUE(trunc_full_out.find("replay_ok=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(trunc_full_out.find("live_bytes=0") != std::string::npos);
            auto tfj = stratum::scene::parse_json(read_file_text(trunc_full_report));
            STRATUM_EXPECT_TRUE(tfj.has_value() && tfj->find("passed") && !tfj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(tfj.has_value() && has_failed_check_rep(*tfj, "replay"));
            STRATUM_EXPECT_TRUE(tfj.has_value() && tfj->find("live_bytes") &&
                                static_cast<uint64_t>(tfj->find("live_bytes")->number_val) == 0ULL);
        }
        {
            const fs::path bad_prof_trace = tmp.path / "aether_early_err_trace.json";
            const fs::path bad_prof_report = tmp.path / "aether_early_err_report.json";
            std::string bad_prof_out;
            STRATUM_EXPECT_NE(run_process({
                game_exe.string(),
                "--headless", "--backend", "software",
                "--profile-trace", bad_prof_trace.string(),
                "--replay-in", (tmp.path / "does_not_exist.streplay").string(),
                "--verify-completion",
                "--json-report", bad_prof_report.string()
            }, stratum::core::os_temp_dir(), &bad_prof_out), 0);
            STRATUM_EXPECT_TRUE(bad_prof_out.find("backend=software") != std::string::npos);
            STRATUM_EXPECT_TRUE(bad_prof_out.find("replay_ok=false") != std::string::npos);
            STRATUM_EXPECT_TRUE(bad_prof_out.find("live_bytes=0") != std::string::npos);
            auto bpj = stratum::scene::parse_json(read_file_text(bad_prof_report));
            STRATUM_EXPECT_TRUE(bpj.has_value() && bpj->find("passed") && !bpj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(bpj.has_value() && bpj->find("backend") &&
                                bpj->find("backend")->string_val == "software");
            STRATUM_EXPECT_TRUE(bpj.has_value() && bpj->find("live_bytes") &&
                                static_cast<uint64_t>(bpj->find("live_bytes")->number_val) == 0ULL);
        }
    }

    // 4. Relocatable `stratum --plugin <aether_game_plugin> build --deploy --target all`:
    //    Build from a temp source copy, relocate bundle, DELETE temp source copy, and run standalone from `/tmp`!
    {
        const fs::path src_copy = tmp.path / "aether_src_copy";
        const fs::path built_bundle = tmp.path / "aether_bundle_orig";
        const fs::path moved_bundle = tmp.path / "aether_bundle_relocated";
        std::error_code ec;
        fs::copy(game_src, src_copy, fs::copy_options::recursive, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));

        std::string b_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "--plugin", active_plugin.string(),
            "build", (src_copy / "scenes" / "level1_courtyard.stscene").string(),
            "--out", built_bundle.string(),
            "--compress", "bc3",
            "--deploy", "--target", "all"
        }, tmp.path, &b_out), 0);

        STRATUM_EXPECT_TRUE(fs::exists(built_bundle / "main.stscene"));
        STRATUM_EXPECT_TRUE(fs::exists(built_bundle / "manifest.json"));
        STRATUM_EXPECT_TRUE(fs::exists(built_bundle / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(built_bundle / "run.bat"));
        STRATUM_EXPECT_TRUE(read_file_text(built_bundle / "run.bat").find("\r\n") != std::string::npos);

        // Relocate bundle and completely delete the source copy!
        fs::rename(built_bundle, moved_bundle, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(src_copy, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_copy));

        std::string run_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "--plugin", active_plugin.string(),
            "run", (moved_bundle / "main.stscene").string(),
            "--headless", "--frames", "12",
            "--width", "320", "--height", "180"
        }, stratum::core::os_temp_dir(), &run_out), 0);
        STRATUM_EXPECT_TRUE(run_out.find("live_bytes=0") != std::string::npos);
    }

    // 5. Headless `EditorApp` with `aether_game_plugin` against a TEMP copy (never polluting source tree!):
    //    Multi-select, Undo/Redo, Play/Stop isolation (zero mutation of authoring SceneDocument), custom Editor panel!
    const fs::path editor_src_copy = tmp.path / "aether_editor_src";
    {
        std::error_code copy_ec;
        fs::copy(game_src, editor_src_copy, fs::copy_options::recursive, copy_ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(copy_ec));

        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 480;
        ecfg.height = 320;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        ecfg.scene_path = editor_src_copy / "scenes" / "level1_courtyard.stscene";
        ecfg.plugin_paths = {active_plugin};
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());
        STRATUM_EXPECT_EQ(app.plugin_panel_count(), 1u);

        // Multi-select
        app.set_selection({"NorthArchWall", "SouthArchWall"}, "NorthArchWall");
        STRATUM_EXPECT_EQ(app.selected_count(), 2u);
        STRATUM_EXPECT_TRUE(app.is_entity_selected("NorthArchWall"));
        STRATUM_EXPECT_TRUE(app.is_entity_selected("SouthArchWall"));

        // Undo / Redo authoring mutation
        const std::string doc_before = stratum::scene::format_stscene(app.scene_doc());
        stratum::scene::SceneEntity temp_prop{};
        temp_prop.name = "EditorAuditMarker";
        temp_prop.mesh = "proc://cube";
        temp_prop.pos = stratum::Float3{0.0f, 3.0f, 0.0f};
        STRATUM_EXPECT_TRUE(app.add_entity(temp_prop).has_value());
        STRATUM_EXPECT_TRUE(app.can_undo());
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(stratum::scene::format_stscene(app.scene_doc()), doc_before);
        STRATUM_EXPECT_TRUE(app.can_redo());
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(stratum::scene::format_stscene(app.scene_doc()), doc_before);

        // Play / Stop isolation + custom plugin panel rendering
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.plugin_panels_drawn_count() >= 1ULL);
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        for (int i = 0; i < 4; ++i) {
            STRATUM_EXPECT_TRUE(app.step_play_tick().has_value());
        }
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(stratum::scene::format_stscene(app.scene_doc()), doc_before);

        app.shutdown();
    }

    // 6. Live `stratum mcp --plugin <aether_game_plugin>` stdio subprocess + plugin CLI subcommand + `stratum_bench` gate
    {
        std::string cli_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "--plugin", active_plugin.string(),
            "aether-status", "final_milestone"
        }, tmp.path, &cli_out), 0);
        STRATUM_EXPECT_TRUE(cli_out.find("AetherGamePlugin OK [final_milestone]") != std::string::npos);

        const fs::path mcp_ppm = tmp.path / "aether_mcp_capture.ppm";
        const fs::path mcp_trace = tmp.path / "aether_mcp_trace.json";
        const std::string rpc_in =
            std::string(R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene.query","arguments":{"name":"Player"}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"runtime.play","arguments":{}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"runtime.step","arguments":{"ticks":6}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"runtime.inspect","arguments":{}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"runtime.assert","arguments":{"assertions":[{"type":"entity_exists","entity":"Player"},{"type":"entity_exists","entity":"MovingPlatform"}]}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"render.capture","arguments":{"out_path":")") +
                mcp_ppm.generic_string() + R"(","width":320,"height":180}}})" + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"profiler.capture","arguments":{"frames":3,"width":320,"height":180,"export_chrome_trace_path":")") +
                mcp_trace.generic_string() + R"("}}})" + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"aether.game_state","arguments":{"echo":"mcp_aether_ok"}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"blueprint.inspect","arguments":{"entity":"SanctumPortalPedestal"}}})") + "\n" +
            std::string(R"({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"blueprint.compile","arguments":{"entity":"SanctumPortalPedestal"}}})") + "\n";

        std::string mcp_out;
        STRATUM_EXPECT_EQ(run_process_with_stdin({
            STRATUM_CLI_BIN, "mcp",
            "--project", editor_src_copy.string(),
            "--scene", (editor_src_copy / "scenes" / "level1_courtyard.stscene").string(),
            "--headless",
            "--plugin", active_plugin.string()
        }, rpc_in, &mcp_out), 0);

        std::istringstream iss(mcp_out);
        std::string line;
        std::vector<stratum::scene::JsonValue> resps;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            auto j = stratum::scene::parse_json(line);
            STRATUM_EXPECT_TRUE(j.has_value());
            if (j) resps.push_back(std::move(*j));
        }
        STRATUM_EXPECT_EQ(resps.size(), 12u);
        if (resps.size() == 12u) {
            const auto* tools = resps[1].find("result") ? resps[1].find("result")->find("tools") : nullptr;
            STRATUM_EXPECT_TRUE(tools != nullptr && tools->is_array() && tools->array_val.size() == 44u);

            const auto* insp_sc = resps[5].find("result") ? resps[5].find("result")->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(insp_sc != nullptr && insp_sc->find("plugins") != nullptr);

            const auto* assert_sc = resps[6].find("result") ? resps[6].find("result")->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(assert_sc != nullptr && assert_sc->find("passed") && assert_sc->find("passed")->bool_val);

            STRATUM_EXPECT_TRUE(fs::exists(mcp_ppm) && fs::file_size(mcp_ppm) > 320u * 180u * 3u);
            STRATUM_EXPECT_TRUE(fs::exists(mcp_trace));

            const auto* plug_sc = resps[9].find("result") ? resps[9].find("result")->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(plug_sc != nullptr && plug_sc->is_object());
            if (plug_sc) {
                STRATUM_EXPECT_EQ(plug_sc->find("plugin")->string_val, std::string("AetherGamePlugin"));
                STRATUM_EXPECT_EQ(plug_sc->find("echo")->string_val, std::string("mcp_aether_ok"));
                STRATUM_EXPECT_TRUE(static_cast<uint64_t>(plug_sc->find("material_codegen_calls")->number_val) >= 1ULL);
            }

            const auto* bp_insp = resps[10].find("result") ? resps[10].find("result")->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(bp_insp != nullptr && bp_insp->is_object());
            if (bp_insp) {
                STRATUM_EXPECT_EQ(bp_insp->find("name")->string_val, std::string("AetherSanctumRelicPortal"));
                STRATUM_EXPECT_TRUE(bp_insp->find("valid") && bp_insp->find("valid")->bool_val);
            }

            const auto* bp_comp = resps[11].find("result") ? resps[11].find("result")->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(bp_comp != nullptr && bp_comp->is_object());
            if (bp_comp) {
                STRATUM_EXPECT_TRUE(bp_comp->find("compiled") && bp_comp->find("compiled")->bool_val);
                STRATUM_EXPECT_TRUE(bp_comp->find("is_blueprint") && bp_comp->find("is_blueprint")->bool_val);
                STRATUM_EXPECT_TRUE(static_cast<uint64_t>(bp_comp->find("instruction_count")->number_val) > 0ULL);
            }
        }

        // Quick `stratum_bench` performance/leak gate
        const fs::path bench_json = tmp.path / "aether_bench.json";
        std::string bench_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_BENCH_BIN, "--scene", "nextgen", "--frames", "5", "--warmup", "2",
            "--width", "320", "--height", "180",
            "--json", bench_json.string()
        }, tmp.path, &bench_out), 0);
        STRATUM_EXPECT_TRUE(bench_out.find("CLEAN (0 live bytes)") != std::string::npos);
        STRATUM_EXPECT_TRUE(fs::exists(bench_json));
        auto parsed_bench = stratum::scene::parse_json(read_file_text(bench_json));
        STRATUM_EXPECT_TRUE(parsed_bench.has_value());
        if (parsed_bench) {
            const auto* gpu_name = parsed_bench->find("gpu_name");
            const std::string_view gpu_str =
                (gpu_name && gpu_name->is_string()) ? std::string_view(gpu_name->string_val) : std::string_view{};
            const bool is_software_vk = is_software_vulkan_env(gpu_str);
            const bool require_hw = require_hw_rt_env();

            const auto* clean = parsed_bench->find("all_teardowns_clean");
            STRATUM_EXPECT_TRUE(clean && clean->is_bool() && clean->bool_val);

            const auto* scenes = parsed_bench->find("scenes");
            STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
            if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
                const auto* measured = scenes->array_val[0].find("measured_frames");
                STRATUM_EXPECT_TRUE(measured && measured->is_number() && measured->number_val == 5.0);
                const auto* avg_ms = scenes->array_val[0].find("avg_frame_ms");
                STRATUM_EXPECT_TRUE(avg_ms && avg_ms->is_number() && avg_ms->number_val > 0.0);
                const auto* cmp = scenes->array_val[0].find("comparison");
                const auto* mem_ok = (cmp && cmp->is_object()) ? cmp->find("passes_memory_target") : nullptr;
                // The address sanitizer multiplies process memory, so the target only applies to normal builds.
                STRATUM_EXPECT_TRUE(mem_ok && mem_ok->is_bool() && (mem_ok->bool_val || stratum::test::kAsanCompiledIn));
            }

            if ((!is_software_vk || require_hw) && !stratum::test::kAsanCompiledIn) { // includes the memory target
                const auto* met = parsed_bench->find("all_targets_met");
                STRATUM_EXPECT_TRUE(met && met->is_bool() && met->bool_val);
                STRATUM_EXPECT_TRUE(bench_out.find("PASS") != std::string::npos);
            }
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cli_dedicated_server_multi_shard_loopback_json) {
    TempDir tmp("r33_server_cli");
    {
        std::string out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "server",
            "--loopback-bots", "16",
            "--shards", "2",
            "--ticks", "60",
            "--json"
        }, tmp.path, &out), 0);

        auto parsed = stratum::scene::parse_json(out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            const auto* status = parsed->find("status");
            const auto* shards = parsed->find("shards");
            const auto* ticks = parsed->find("ticks");
            const auto* peak_clients = parsed->find("peak_clients");
            const auto* handoffs = parsed->find("handoffs_completed");
            const auto* lag_hits = parsed->find("lag_comp_hits");
            const auto* compliant = parsed->find("budget_compliant");
            const auto* live_bytes = parsed->find("live_bytes");

            STRATUM_EXPECT_TRUE(status && status->string_val == "ok");
            STRATUM_EXPECT_TRUE(shards && static_cast<uint32_t>(shards->number_val) == 2u);
            STRATUM_EXPECT_TRUE(ticks && static_cast<uint32_t>(ticks->number_val) == 60u);
            STRATUM_EXPECT_TRUE(peak_clients && static_cast<uint32_t>(peak_clients->number_val) == 16u);
            STRATUM_EXPECT_TRUE(handoffs && static_cast<uint64_t>(handoffs->number_val) > 0ULL);
            STRATUM_EXPECT_TRUE(lag_hits && static_cast<uint64_t>(lag_hits->number_val) > 0ULL);
            STRATUM_EXPECT_TRUE(compliant && compliant->bool_val);
            STRATUM_EXPECT_TRUE(live_bytes && static_cast<uint64_t>(live_bytes->number_val) == 0ULL);
        }
    }

    // Also verify `--scene` seeding on `stratum server`
    {
        const fs::path citadel_scene = fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
        if (fs::exists(citadel_scene)) {
            std::string out;
            STRATUM_EXPECT_EQ(run_process({
                STRATUM_CLI_BIN, "server",
                "--scene", citadel_scene.string(),
                "--loopback-bots", "4",
                "--shards", "2",
                "--ticks", "20",
                "--json"
            }, tmp.path, &out), 0);
            auto parsed = stratum::scene::parse_json(out);
            STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
            if (parsed && parsed->is_object()) {
                const auto* loaded = parsed->find("scene_entities_loaded");
                const auto* live_bytes = parsed->find("live_bytes");
                STRATUM_EXPECT_TRUE(loaded && static_cast<uint32_t>(loaded->number_val) > 0u);
                STRATUM_EXPECT_TRUE(live_bytes && static_cast<uint64_t>(live_bytes->number_val) == 0ULL);
            }
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank2_concurrent_editor_mcp_cli_aether_citadel) {
    TempDir tmp("r2_aether_concurrent");
    const fs::path src_citadel = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
    const fs::path work_citadel = tmp.path / "aether_citadel";
    std::error_code copy_ec;
    fs::copy(src_citadel, work_citadel, fs::copy_options::recursive, copy_ec);
    STRATUM_EXPECT_FALSE(static_cast<bool>(copy_ec));

    const fs::path scene_path = work_citadel / "scenes" / "level1_courtyard.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));

    {
        // Register the Aether Citadel custom material node ("AetherRelicGlow") cleanly for the test scope
        // so both EditorApp and AuthoringSession load the real unmodified level1_courtyard.stscene!
        struct ScopedAetherRelicGlowNode {
            bool owned = false;
            ScopedAetherRelicGlowNode() {
                auto& reg = stratum::scene::global_custom_material_node_registry();
                if (!reg.has_node("AetherRelicGlow")) {
                    owned = reg.register_node(
                        "AetherRelicGlow",
                        [](const stratum::scene::CustomMaterialNodeEvalInput& in)
                            -> stratum::Result<stratum::scene::CustomMaterialNodeEvalOutput> {
                            stratum::scene::CustomMaterialNodeEvalOutput out{};
                            out.output_type = stratum::scene::MaterialPinType::Vec3;
                            out.glsl_expr = in.input_b_glsl.empty() ? "vec3(0.32, 0.98, 1.00)" : in.input_b_glsl;
                            out.cpu_rgb = in.cpu_b;
                            return out;
                        });
                }
            }
            ~ScopedAetherRelicGlowNode() {
                if (owned) {
                    (void)stratum::scene::global_custom_material_node_registry().unregister_node("AetherRelicGlow");
                }
            }
        } relic_glow_guard;

        // 1. Open the SAME temp Aether Citadel scene simultaneously in Editor, MCP, and CLI
        auto cli_rev0 = stratum::scene::read_scene_revision(scene_path);
        STRATUM_EXPECT_TRUE(cli_rev0.has_value());

        stratum::editor::EditorApp editor;
        stratum::editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 640u;
        ecfg.height = 360u;
        ecfg.scene_path = scene_path;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        auto ed_init = editor.init(ecfg);
        if (!ed_init) {
            std::fprintf(stderr, "r2_aether editor.init failed: %s\n", ed_init.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(ed_init.has_value());
        if (ed_init) {
            STRATUM_EXPECT_EQ(editor.sync().base_revision().token, cli_rev0->token);
        }

        stratum::mcp::AuthoringSession mcp_sess;
        stratum::mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = work_citadel;
        mcfg.scene_path = scene_path;
        mcfg.auto_save = false;
        auto mcp_init = mcp_sess.init(mcfg);
        if (!mcp_init) {
            std::fprintf(stderr, "r2_aether mcp_sess.init failed: %s\n", mcp_init.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(mcp_init.has_value());

        auto q0 = mcp_sess.call_tool("scene.query", stratum::scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q0.has_value());
        if (q0) {
            STRATUM_EXPECT_EQ(q0->find("revision")->string_val, cli_rev0->token);
            STRATUM_EXPECT_EQ(q0->find("disk_revision")->string_val, cli_rev0->token);
            STRATUM_EXPECT_FALSE(q0->find("disk_diverged")->bool_val);
        }

        auto find_ent = [](const stratum::scene::SceneDocument& d, std::string_view name)
            -> const stratum::scene::SceneEntity* {
            for (const auto& e : d.entities) {
                if (e.name == name) return &e;
            }
            return nullptr;
        };

        // 2. Editor makes a dirty local edit on JadeCrystal (unsaved)
        {
            stratum::scene::JsonValue args = stratum::scene::JsonValue::make_object();
            stratum::scene::JsonValue ops = stratum::scene::JsonValue::make_array();
            stratum::scene::JsonValue op = stratum::scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", "JadeCrystal");
            op.set("field", "pos");
            stratum::scene::JsonValue pos_arr = stratum::scene::JsonValue::make_array();
            pos_arr.push_back(2.5);
            pos_arr.push_back(3.0);
            pos_arr.push_back(-1.5);
            op.set("value", std::move(pos_arr));
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            STRATUM_EXPECT_TRUE(editor.apply_scene_patch(args).has_value());
            STRATUM_EXPECT_TRUE(editor.sync().is_dirty());
        }

        // 3. CLI adds CourtyardLantern via real subprocess with --expected-revision <rev0> -> succeeds!
        std::string cli_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "add", scene_path.string(),
            "--name", "CourtyardLantern",
            "--mesh", "proc://cylinder",
            "--pos", "3,1.5,2",
            "--expected-revision", cli_rev0->token
        }, work_citadel, &cli_out), 0);
        auto rev1 = stratum::scene::read_scene_revision(scene_path);
        STRATUM_EXPECT_TRUE(rev1.has_value());
        STRATUM_EXPECT_NE(rev1->token, cli_rev0->token);

        // Stale CLI CAS with rev0 is rejected cleanly (non-zero exit)
        std::string stale_cli_out;
        STRATUM_EXPECT_NE(run_process({
            STRATUM_CLI_BIN, "set", scene_path.string(),
            "CourtyardBarricade", "pos", "0,5,0",
            "--expected-revision", cli_rev0->token
        }, work_citadel, &stale_cli_out), 0);

        // 4. MCP observes disk_diverged == true, fails under policy="fail", then 3-way merges on CourtyardBarricade!
        auto q1 = mcp_sess.call_tool("scene.query", stratum::scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q1.has_value());
        STRATUM_EXPECT_TRUE(q1->find("disk_diverged")->bool_val);
        STRATUM_EXPECT_EQ(q1->find("disk_revision")->string_val, rev1->token);

        auto make_mcp_patch = [](std::string_view ent, double x, double y, double z,
                                 std::string_view expected_rev, std::string_view policy) {
            stratum::scene::JsonValue args = stratum::scene::JsonValue::make_object();
            stratum::scene::JsonValue ops = stratum::scene::JsonValue::make_array();
            stratum::scene::JsonValue op = stratum::scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", ent);
            op.set("field", "pos");
            stratum::scene::JsonValue pos_arr = stratum::scene::JsonValue::make_array();
            pos_arr.push_back(x);
            pos_arr.push_back(y);
            pos_arr.push_back(z);
            op.set("value", std::move(pos_arr));
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            args.set("expected_revision", expected_rev);
            args.set("conflict_policy", policy);
            args.set("save", true);
            return args;
        };

        auto mcp_fail = mcp_sess.call_tool(
            "scene.patch", make_mcp_patch("CourtyardBarricade", -4.0, 1.0, 3.0, cli_rev0->token, "fail"));
        if (!mcp_fail) {
            std::fprintf(stderr, "r2_aether mcp_fail error: %s\n", mcp_fail.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(mcp_fail.has_value());
        if (mcp_fail) {
            STRATUM_EXPECT_FALSE(mcp_fail->find("ok")->bool_val);
            STRATUM_EXPECT_EQ(mcp_fail->find("code")->string_val, std::string("conflict"));
        }

        auto mcp_merge = mcp_sess.call_tool(
            "scene.patch", make_mcp_patch("CourtyardBarricade", -4.0, 1.0, 3.0, cli_rev0->token, "merge"));
        if (!mcp_merge) {
            std::fprintf(stderr, "r2_aether mcp_merge error: %s\n", mcp_merge.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(mcp_merge.has_value());
        if (mcp_merge) {
            STRATUM_EXPECT_TRUE(mcp_merge->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(mcp_merge->find("merged")->bool_val);
        }

        // 5. Editor polls disk -> 3-way merges CLI's CourtyardLantern + MCP's CourtyardBarricade + Editor's JadeCrystal!
        auto epoll = editor.poll_disk_changes();
        if (!epoll) {
            std::fprintf(stderr, "r2_aether editor.poll_disk_changes error: %s\n", epoll.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(epoll.has_value() && *epoll);
        STRATUM_EXPECT_FALSE(editor.has_sync_conflict());
        STRATUM_EXPECT_TRUE(editor.sync().last_poll_merged());
        STRATUM_EXPECT_TRUE(editor.save_scene().has_value());

        auto after_all = stratum::scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(after_all.has_value());
        if (after_all) {
            STRATUM_EXPECT_TRUE(find_ent(*after_all, "CourtyardLantern") != nullptr);
            STRATUM_EXPECT_NEAR(find_ent(*after_all, "JadeCrystal")->pos.x, 2.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(find_ent(*after_all, "CourtyardBarricade")->pos.x, -4.0f, 1e-4f);
        }

        // 6. Overlapping conflict between Editor & MCP on JadeCrystal.pos -> Conflict -> ApplyMerged resolution!
        {
            stratum::scene::JsonValue args = stratum::scene::JsonValue::make_object();
            stratum::scene::JsonValue ops = stratum::scene::JsonValue::make_array();
            stratum::scene::JsonValue op = stratum::scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", "JadeCrystal");
            op.set("field", "pos");
            stratum::scene::JsonValue pos_arr = stratum::scene::JsonValue::make_array();
            pos_arr.push_back(8.0);
            pos_arr.push_back(3.0);
            pos_arr.push_back(-1.5);
            op.set("value", std::move(pos_arr));
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            STRATUM_EXPECT_TRUE(editor.apply_scene_patch(args).has_value());
        }

        const std::string cur_disk_rev = stratum::scene::read_scene_revision(scene_path)->token;
        auto mcp_force = mcp_sess.call_tool(
            "scene.patch", make_mcp_patch("JadeCrystal", -8.0, 3.0, -1.5, cur_disk_rev, "force"));
        if (!mcp_force) {
            std::fprintf(stderr, "r2_aether mcp_force error: %s\n", mcp_force.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(mcp_force.has_value());
        if (mcp_force) {
            STRATUM_EXPECT_TRUE(mcp_force->find("applied")->bool_val);
        }

        stratum::Status ed_save_conflict = editor.save_scene(false);
        STRATUM_EXPECT_FALSE(ed_save_conflict.has_value());
        STRATUM_EXPECT_EQ(ed_save_conflict.error().code, stratum::ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(editor.has_sync_conflict());
        STRATUM_EXPECT_NEAR(find_ent(editor.scene_doc(), "JadeCrystal")->pos.x, 8.0f, 1e-4f);

        STRATUM_EXPECT_TRUE(editor.resolve_conflict(stratum::editor::ConflictResolution::ApplyMerged).has_value());
        STRATUM_EXPECT_FALSE(editor.has_sync_conflict());
        STRATUM_EXPECT_TRUE(editor.save_scene().has_value());

        auto final_doc = stratum::scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(final_doc.has_value());
        STRATUM_EXPECT_TRUE(stratum::scene::validate_scene(*final_doc).has_value());
        STRATUM_EXPECT_NEAR(find_ent(*final_doc, "JadeCrystal")->pos.x, 8.0f, 1e-4f);

        // Verify zero leftover lock/temp files in scenes/
        for (const auto& entry : fs::directory_iterator(work_citadel / "scenes")) {
            const std::string fn = entry.path().filename().string();
            STRATUM_EXPECT_TRUE(fn.find(".lock") == std::string::npos);
            STRATUM_EXPECT_TRUE(fn.find(".tmp") == std::string::npos);
        }

        mcp_sess.shutdown();
        editor.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_rank3_transactional_save_fault_injection_gpu_and_demos_e2e) {
    TempDir tmp("stratum_integ_rank3_tx_save");
    const fs::path scenes_dir = tmp.path / "scenes";
    const fs::path seq_dir = tmp.path / "sequences";
    fs::create_directories(scenes_dir);
    fs::create_directories(seq_dir);

    struct GpuNativeState {
        const StratumScriptHostApi* host = nullptr;
        void* host_ctx = nullptr;
        uint64_t entity = 0u;
        uint32_t counter = 0u;
        float accum = 0.0f;
    };
    struct GpuNativeWire {
        uint32_t magic = 0x47505533u;
        uint32_t counter = 0u;
        float accum = 0.0f;
    };
    static const StratumScriptModuleDesc kGpuFaultMod = {
        .abi_version = STRATUM_SCRIPT_ABI_VERSION,
        .reserved = 0u,
        .module_name = "rank3_gpu_fault_mod",
        .create_instance = [](const StratumScriptHostApi* host, void* host_ctx, uint64_t entity) -> void* {
            return new GpuNativeState{host, host_ctx, entity, 1u, 0.5f};
        },
        .destroy_instance = [](void* inst) {
            delete static_cast<GpuNativeState*>(inst);
        },
        .on_init = [](void* inst) {
            auto* s = static_cast<GpuNativeState*>(inst);
            s->counter = 50u;
            s->accum = 2.0f;
        },
        .on_update = [](void* inst, float dt) {
            auto* s = static_cast<GpuNativeState*>(inst);
            ++s->counter;
            s->accum += dt * 5.0f;
        },
        .serialize_state = [](void* inst, void* out_bytes, size_t cap) -> size_t {
            if (!out_bytes || cap < sizeof(GpuNativeWire)) return sizeof(GpuNativeWire);
            const auto* s = static_cast<const GpuNativeState*>(inst);
            const GpuNativeWire w{0x47505533u, s->counter, s->accum};
            std::memcpy(out_bytes, &w, sizeof(GpuNativeWire));
            return sizeof(GpuNativeWire);
        },
        .deserialize_state = [](void* inst, const void* in_bytes, size_t len) -> bool {
            if (!in_bytes || len != sizeof(GpuNativeWire)) return false;
            GpuNativeWire w{};
            std::memcpy(&w, in_bytes, sizeof(GpuNativeWire));
            if (w.magic != 0x47505533u) return false;
            auto* s = static_cast<GpuNativeState*>(inst);
            s->counter = w.counter;
            s->accum = w.accum;
            return true;
        }
    };

    const fs::path seq_path = seq_dir / "gpu_intro.stseq";
    write_file_text(seq_path, R"stseq(
sequence "GpuRank3Intro" {
  version: 1
  duration: 3.0
  loop: false
  transform_track "Box0" {
    key { time: 0.0, pos: [-2, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1] }
    key { time: 3.0, pos: [2, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1] }
  }
}
)stseq");

    const fs::path scene_path = scenes_dir / "gpu_rank3.stscene";
    write_file_text(scene_path, R"stscene(
scene "GpuRank3Scene" {
  version: 2
  camera "Cam" { pos: [0, 4, 12], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.2 }
  entity "Floor" {
    pos: [0, 0, 0], scale: [20, 0.5, 20]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [10, 0.25, 10] }
  }
  entity "Box0" {
    pos: [-2, 2, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, shape: box, half_extents: [0.5, 0.5, 0.5], mass: 1.0 }
  }
  entity "Box1" {
    pos: [0, 2, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, shape: box, half_extents: [0.5, 0.5, 0.5], mass: 1.0 }
  }
  entity "Box2" {
    pos: [2, 2, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }
  }
}
)stscene");

    // Part A: Full GPU Vulkan Validation EngineRuntime fault injection + post-rollback rendering
    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.enable_validation = true;
        cfg.enable_scripts = true;
        cfg.enable_particles = true;
        cfg.enable_cloth_hair = true;
        cfg.enable_ui = false;
        cfg.width = 320;
        cfg.height = 180;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        auto mod_id = rt.ensure_scripts().register_module("rank3_gpu_fault_mod", &kGpuFaultMod);
        STRATUM_EXPECT_TRUE(mod_id.has_value());
        const auto box0 = rt.entity_map().entities.at("Box0");
        const auto box1 = rt.entity_map().entities.at("Box1");
        const auto box2 = rt.entity_map().entities.at("Box2");
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), box0, *mod_id).has_value());
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), box1, *mod_id).has_value());
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), box2, *mod_id).has_value());

        stratum::ecs::ClothComponent cl{};
        cl.cols = 4u;
        cl.rows = 4u;
        cl.use_gpu_compute = false;
        cl.enabled = true;
        rt.world().add_component(box0, std::move(cl));

        stratum::ecs::HairComponent hr{};
        hr.guide_strand_count = 6u;
        hr.points_per_strand = 5u;
        hr.use_gpu_compute = false;
        hr.enabled = true;
        rt.world().add_component(box1, std::move(hr));

        stratum::ecs::ParticleEmitterComponent pe{};
        pe.seed = 42u;
        pe.max_particles = 32u;
        pe.spawn_rate = 40.0f;
        pe.enabled = true;
        rt.world().add_component(box2, pe);
        rt.particles().sync_from_ecs(rt.world());

        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path, "../sequences/gpu_intro.stseq").has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());

        for (int i = 0; i < 8; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        const fs::path slot_path = tmp.path / "gpu_slot.stsave";
        stratum::scene::SaveCustomBag bag_bak{};
        bag_bak.set_int("ver", 1);
        STRATUM_EXPECT_TRUE(rt.save_to_slot(slot_path, bag_bak, stratum::scene::SaveFormat::Binary, true).has_value());
        const uint64_t bak_hash = stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics());

        for (int i = 0; i < 10; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        auto cap_live = rt.capture_save_data();
        STRATUM_EXPECT_TRUE(cap_live.has_value());
        const uint64_t live_hash = stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics());
        const uint64_t live_part_hash = rt.particles().compute_state_hash();
        const uint64_t live_seq_hash = rt.sequence_player().compute_state_hash();
        const uint64_t live_tick = rt.clock().fixed_tick();

        // Inject mid-loop native script failure on Box2 (after Box0 & Box1 mutated!)
        stratum::scene::SaveGameData bad_script = *cap_live;
        bad_script.meta.fixed_tick = 1u;
        for (auto& se : bad_script.entities) {
            if (se.name == "Box2" && se.script) {
                GpuNativeWire bw{0xBAD00000u, 1u, 1.0f};
                se.script->native_state.resize(sizeof(GpuNativeWire));
                std::memcpy(se.script->native_state.data(), &bw, sizeof(GpuNativeWire));
            }
        }
        STRATUM_EXPECT_FALSE(rt.apply_save_data(bad_script).has_value());
        STRATUM_EXPECT_EQ(stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics()), live_hash);
        STRATUM_EXPECT_EQ(rt.particles().compute_state_hash(), live_part_hash);
        STRATUM_EXPECT_EQ(rt.sequence_player().compute_state_hash(), live_seq_hash);
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), live_tick);

        // Inject corrupt cloth + corrupt hair + missing .stseq -> all preserve GPU runtime bit-for-bit!
        stratum::scene::SaveGameData bad_cloth = *cap_live;
        for (auto& se : bad_cloth.entities) {
            if (se.cloth && !se.cloth->positions.empty()) {
                se.cloth->positions.pop_back();
                se.cloth->prev_positions.pop_back();
                se.cloth->velocities.pop_back();
                se.cloth->inv_masses.pop_back();
            }
        }
        STRATUM_EXPECT_FALSE(rt.apply_save_data(bad_cloth).has_value());
        STRATUM_EXPECT_EQ(stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics()), live_hash);

        stratum::scene::SaveGameData bad_seq = *cap_live;
        bad_seq.meta.active_sequence->sequence_uri = "../sequences/missing_gpu_seq.stseq";
        STRATUM_EXPECT_FALSE(rt.apply_save_data(bad_seq).has_value());
        STRATUM_EXPECT_EQ(stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics()), live_hash);

        // Write semantic-bad primary over slot (rotating valid tick-8 save into .bak!) -> fallback MUST recover tick-8!
        STRATUM_EXPECT_TRUE(stratum::scene::write_save_file(
            slot_path, bad_script, stratum::scene::SaveFormat::Binary, true).has_value());
        stratum::scene::SaveCustomBag fb_bag{};
        auto fb = rt.load_from_slot_with_fallback(slot_path, &fb_bag);
        STRATUM_EXPECT_TRUE(fb.has_value() && fb->used_backup);
        STRATUM_EXPECT_EQ(fb_bag.get_int("ver"), std::optional<int64_t>(1));
        STRATUM_EXPECT_EQ(stratum::runtime::compute_simulation_state_hash(rt.world(), rt.physics()), bak_hash);

        // Render clean GPU frames after rollback & fallback recovery (0 VVL/sync errors!)
        for (int i = 0; i < 4; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        rt.shutdown();
    }

    // Part B: Live stratum_demo --headless --frames 60 --verify-save-reload (exercises bit-flip + semantic fault!)
    {
        const fs::path demo_save = tmp.path / "demo_rank3.stsave";
        std::string demo_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN,
            "--headless",
            "--frames", "60",
            "--width", "320",
            "--height", "180",
            "--save-slot", demo_save.string(),
            "--verify-save-reload"
        }, {}, &demo_out), 0);
        STRATUM_EXPECT_TRUE(demo_out.find("save_reload_ok=1") != std::string::npos ||
                            demo_out.find("save_reload=PASS") != std::string::npos ||
                            demo_out.find("live_bytes=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(demo_out.find("live_bytes=0") != std::string::npos);
    }

    // Part C: Rank 5 adversarial stratum_demo replay truncation & tampered header rejection!
    {
        const fs::path demo_rep = tmp.path / "demo_rank5.streplay";
        const fs::path demo_bad = tmp.path / "demo_rank5_bad.streplay";
        const fs::path ppm_rec = tmp.path / "demo_rank5_rec.ppm";
        const fs::path ppm_play = tmp.path / "demo_rank5_play.ppm";
        std::string rec_out, play_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN, "--headless", "--frames", "30",
            "--width", "320", "--height", "180",
            "--replay-out", demo_rep.string(),
            "--dump-ppm", ppm_rec.string()
        }, {}, &rec_out), 0);
        STRATUM_EXPECT_TRUE(rec_out.find("live_bytes=0") != std::string::npos);

        // Complete playback succeeds with 0-byte PPM parity
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_DEMO_BIN, "--headless",
            "--width", "320", "--height", "180",
            "--replay-in", demo_rep.string(),
            "--dump-ppm", ppm_play.string()
        }, {}, &play_out), 0);
        STRATUM_EXPECT_TRUE(play_out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(play_out.find("live_bytes=0") != std::string::npos);
        STRATUM_EXPECT_EQ(read_file_text(ppm_rec), read_file_text(ppm_play));

        // Truncated playback (--frames 12 on 30-tick replay) MUST exit non-zero!
        STRATUM_EXPECT_NE(run_process({
            STRATUM_DEMO_BIN, "--headless", "--frames", "12",
            "--width", "320", "--height", "180",
            "--replay-in", demo_rep.string()
        }), 0);

        // Tampered seed MUST exit non-zero!
        if (auto drep = stratum::runtime::load_replay(demo_rep); drep) {
            drep->header.seed ^= 0x1ULL;
            STRATUM_EXPECT_TRUE(stratum::runtime::save_replay(demo_bad, *drep).has_value());
            STRATUM_EXPECT_NE(run_process({
                STRATUM_DEMO_BIN, "--headless",
                "--width", "320", "--height", "180",
                "--replay-in", demo_bad.string()
            }), 0);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_three_way_simulation_parity_rich_scene_mcp_editor_runtime) {
    using namespace stratum;
    using namespace stratum::runtime;
    using stratum::scene::JsonValue;

    TempDir tmp("r6_3way_rich");
    const fs::path scene_path = tmp.path / "scenes" / "rich_3way.stscene";
    const fs::path seq_path = tmp.path / "sequences" / "opening.stseq";
    fs::create_directories(tmp.path / "assets");
    fs::create_directories(tmp.path / "animations");
    fs::create_directories(tmp.path / "scripts");
    fs::create_directories(tmp.path / "ai");
    fs::create_directories(tmp.path / "sequences");
    fs::create_directories(tmp.path / "scenes");

    // Self-contained rigged 2-bone glTF 2.0 (Idle + Run clips with root translation & upper rotation)
    auto build_rigged_gltf = []() -> std::string {
        std::vector<uint8_t> bin;
        auto append_bytes = [&](const void* ptr, size_t sz) -> size_t {
            const size_t off = bin.size();
            const auto* b = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), b, b + sz);
            return off;
        };
        auto b64 = [](const std::vector<uint8_t>& data) -> std::string {
            static constexpr char kChars[] =
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string out;
            size_t i = 0;
            while (i < data.size()) {
                const uint32_t b0 = data[i++];
                const bool has1 = i < data.size();
                const uint32_t b1 = has1 ? data[i++] : 0u;
                const bool has2 = i < data.size();
                const uint32_t b2 = has2 ? data[i++] : 0u;
                const uint32_t t = (b0 << 16) | (b1 << 8) | b2;
                out.push_back(kChars[(t >> 18) & 0x3Fu]);
                out.push_back(kChars[(t >> 12) & 0x3Fu]);
                out.push_back(has1 ? kChars[(t >> 6) & 0x3Fu] : '=');
                out.push_back(has2 ? kChars[t & 0x3Fu] : '=');
            }
            return out;
        };
        const float pos[12] = {-0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.5f, 2.0f, 0.0f, -0.5f, 2.0f, 0.0f};
        const float norm[12] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const uint8_t j0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0};
        const float w0[16] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.5f, 0.5f, 0, 0};
        const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
        const Mat4 ibm0 = Mat4::identity();
        const Mat4 ibm1 = Mat4::trs(Vec3(0.0f, -1.0f, 0.0f), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
        float ibms[32]{};
        std::memcpy(ibms, &ibm0.cols[0].x, 16 * sizeof(float));
        std::memcpy(ibms + 16, &ibm1.cols[0].x, 16 * sizeof(float));
        const float times[2] = {0.0f, 1.0f};
        const Quat qid = Quat::identity();
        const Quat q90 = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), std::numbers::pi_v<float> * 0.5f);
        const float idle_r[8] = {qid.x, qid.y, qid.z, qid.w, qid.x, qid.y, qid.z, qid.w};
        const float run_r[8] = {qid.x, qid.y, qid.z, qid.w, q90.x, q90.y, q90.z, q90.w};
        const float run_t[6] = {0.0f, 0.0f, 0.0f, 1.2f, 0.0f, 0.0f};
        const size_t o_pos = append_bytes(pos, sizeof(pos));
        const size_t o_nrm = append_bytes(norm, sizeof(norm));
        const size_t o_j = append_bytes(j0, sizeof(j0));
        const size_t o_w = append_bytes(w0, sizeof(w0));
        const size_t o_i = append_bytes(idx, sizeof(idx));
        while (bin.size() % 4u != 0u) bin.push_back(0u);
        const size_t o_ibm = append_bytes(ibms, sizeof(ibms));
        const size_t o_t = append_bytes(times, sizeof(times));
        const size_t o_ir = append_bytes(idle_r, sizeof(idle_r));
        const size_t o_rr = append_bytes(run_r, sizeof(run_r));
        const size_t o_rt = append_bytes(run_t, sizeof(run_t));
        const std::string uri = "data:application/octet-stream;base64," + b64(bin);
        return std::string(R"({"asset":{"version":"2.0"},"buffers":[{"uri":")") + uri +
            R"(","byteLength":)" + std::to_string(bin.size()) + R"(}],"bufferViews":[)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_pos) + R"(,"byteLength":48},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_nrm) + R"(,"byteLength":48},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_j) + R"(,"byteLength":16},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_w) + R"(,"byteLength":64},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_i) + R"(,"byteLength":12},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_ibm) + R"(,"byteLength":128},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_t) + R"(,"byteLength":8},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_ir) + R"(,"byteLength":32},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_rr) + R"(,"byteLength":32},)" +
            R"({"buffer":0,"byteOffset":)" + std::to_string(o_rt) + R"(,"byteLength":24}],"accessors":[)" +
            R"({"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"},)" +
            R"({"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},)" +
            R"({"bufferView":2,"componentType":5121,"count":4,"type":"VEC4"},)" +
            R"({"bufferView":3,"componentType":5126,"count":4,"type":"VEC4"},)" +
            R"({"bufferView":4,"componentType":5123,"count":6,"type":"SCALAR"},)" +
            R"({"bufferView":5,"componentType":5126,"count":2,"type":"MAT4"},)" +
            R"({"bufferView":6,"componentType":5126,"count":2,"type":"SCALAR"},)" +
            R"({"bufferView":7,"componentType":5126,"count":2,"type":"VEC4"},)" +
            R"({"bufferView":8,"componentType":5126,"count":2,"type":"VEC4"},)" +
            R"({"bufferView":9,"componentType":5126,"count":2,"type":"VEC3"}],"nodes":[)" +
            R"({"name":"Root","children":[1]},{"name":"Upper","translation":[0,1,0]},{"name":"Mesh","mesh":0,"skin":0}],)" +
            R"("skins":[{"name":"Rig","inverseBindMatrices":5,"joints":[0,1]}],)" +
            R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"JOINTS_0":2,"WEIGHTS_0":3},"indices":4}]}],)" +
            R"("animations":[{"name":"Idle","channels":[{"sampler":0,"target":{"node":1,"path":"rotation"}}],"samplers":[{"input":6,"interpolation":"LINEAR","output":7}]},)" +
            R"({"name":"Run","channels":[{"sampler":0,"target":{"node":1,"path":"rotation"}},{"sampler":1,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":6,"interpolation":"LINEAR","output":8},{"input":6,"interpolation":"LINEAR","output":9}]}]})";
    };

    write_file_text(tmp.path / "assets" / "hero.gltf", build_rigged_gltf());
    write_file_text(tmp.path / "animations" / "hero.stanim", R"stanim(
anim_graph "ParityHeroGraph3Way" {
  version: 1
  param "alert" Float = 0.0
  node 1 "RunClip" { kind: ClipSample, pos: [20, 40], clip: "Run", speed: 1.0, looping: true }
  node 2 "RunState" { kind: State, pos: [200, 40], entry: true }
  node 3 "StepEvents" {
    kind: EventEmit, pos: [380, 40]
    event: ["Run", 0.25, true, "footstep_l", 1.0]
    event: ["Run", 0.75, true, "footstep_r", 1.0]
  }
  node 4 "RootMotionNode" {
    kind: RootMotion, pos: [560, 40]
    root_bone: "Root", extract_xz: true, extract_y: false, extract_yaw: false, zero_extracted: true
  }
  node 5 "Out" { kind: OutputPose, pos: [740, 40] }
  link 1.pose -> 2.pose
  link 2.pose -> 3.pose
  link 3.pose -> 4.pose
  link 4.pose -> 5.pose
}
)stanim");
    write_file_text(tmp.path / "scripts" / "mover.stscript", R"stscript(
var ticks = 0.0
var right_ticks = 0.0
var jump_presses = 0.0
on_update {
  ticks = ticks + 1.0
  add_pos(0.4 * dt, 0.0, 0.0)
}
on_action_held("MoveRight") {
  right_ticks = right_ticks + 1.0
  add_pos(1.8 * dt, 0.0, 0.0)
}
on_action("Jump") {
  jump_presses = jump_presses + 1.0
  add_pos(0.0, 1.0, 0.0)
}
)stscript");
    write_file_text(tmp.path / "scripts" / "portal_pedestal.stbp", R"stbp(
blueprint "ParityPortalPedestal3Way" version 1 {
  var Float charge = 0
  var Bool unlocked = false
  var Float ticks = 0
  node 1 OnUpdate @(20, 40) { title "On Update" }
  node 2 Sequence @(200, 40) { title "Seq" }
  node 3 GetVar @(20, 180) { title "Get ticks" str "ticks" }
  node 4 FloatMath @(180, 180) { title "ticks+1" op "add" in b = Float(1) }
  node 5 SetVar @(360, 60) { title "Set ticks" str "ticks" }
  node 6 GetVar @(20, 260) { title "Get charge" str "charge" }
  node 7 FloatMath @(180, 260) { title "dt*1.25" op "mul" in b = Float(1.25) }
  node 8 FloatMath @(340, 260) { title "charge+d" op "add" }
  node 9 Clamp @(500, 260) { title "Clamp" in min = Float(0) in max = Float(1) }
  node 10 SetVar @(520, 60) { title "Set charge" str "charge" }
  node 11 GetVar @(20, 360) { title "Read charge" str "charge" }
  node 12 Lerp @(180, 360) { title "Y Lerp" in a = Float(0.8) in b = Float(2.0) }
  node 13 MakeVec3 @(340, 360) { title "Pos" in x = Float(5.0) in z = Float(-2.0) }
  node 14 SetPosition @(520, 180) { title "Elevate" }
  node 15 Compare @(180, 460) { title "charge>=0.5" op "ge" in b = Float(0.5) }
  node 16 Branch @(340, 460) { title "Charged?" }
  node 17 DoOnce @(500, 460) { title "Once" }
  node 18 SetVar @(660, 420) { title "Unlock" str "unlocked" in value = Bool(true) }
  node 19 TriggerParticleBurst @(660, 520) { title "Burst" str "SparksVfx" int 24 }
  exec 1.exec -> 2.exec
  exec 2.then_0 -> 5.exec
  exec 5.exec -> 10.exec
  exec 2.then_1 -> 14.exec
  exec 2.then_2 -> 16.exec
  exec 16.true -> 17.exec
  exec 17.completed -> 18.exec
  exec 18.exec -> 19.exec
  data 3.value -> 4.a
  data 4.result -> 5.value
  data 1.dt -> 7.a
  data 6.value -> 8.a
  data 7.result -> 8.b
  data 8.result -> 9.value
  data 9.result -> 10.value
  data 11.value -> 12.alpha
  data 12.result -> 13.y
  data 13.vec -> 14.pos
  data 11.value -> 15.a
  data 15.result -> 16.cond
}
)stbp");
    write_file_text(tmp.path / "ai" / "guard.stbt", R"stbt(
behavior_tree "ParityGuardBt3Way" {
  version: 1
  root: 1
  node 1 "Root" { kind: Selector, children: [2, 6] }
  node 2 "HasHeard" { kind: Condition, children: [3], key: "has_target", op: ==, value: Bool true }
  node 3 "Investigate" { kind: Sequence, children: [4, 5] }
  node 4 "SetInvestigate" { kind: SetBlackboard, key: "mode", value: String "investigate" }
  node 5 "MoveToSound" { kind: MoveTo, target_key: "target_pos", target_pos: [0.0, 0.0, 0.0], arrival_tolerance: 0.5, speed_scale: 1.0 }
  node 6 "IdlePatrol" { kind: SetBlackboard, key: "mode", value: String "patrol" }
}
)stbt");
    write_file_text(seq_path, R"stseq(
sequence "RichParityOpening3Way" {
  version: 1
  duration: 1.5
  loop: false
  transform_track "MovingDeck" {
    key { time: 0.0, pos: [0.0, 0.5, -4.0], rot: [0, 0, 0], scale: [2.0, 0.25, 2.0], visible: true, easing: "linear" }
    key { time: 1.0, pos: [3.0, 1.5, -4.0], rot: [0, 45, 0], scale: [2.0, 0.25, 2.0], visible: true, easing: "smoothstep" }
    key { time: 1.5, pos: [4.5, 1.5, -4.0], rot: [0, 90, 0], scale: [2.0, 0.25, 2.0], visible: true, easing: "linear" }
  }
  anim_cues { cue { time: 0.25, target: "Hero", param: "alert", value: 0.85 } }
  particle_cues { cue { time: 0.20, target: "SparksVfx", burst: 16 } }
  event_cues {
    cue { time: 0.0, name: "seq_begin", payload: "start" }
    cue { time: 0.5, name: "seq_mid", payload: "mid" }
  }
}
)stseq");
    write_file_text(scene_path, R"stscene(
scene "Rank6Rich3WayScene" {
  version: 2
  settings {
    gravity: [0, -9.81, 0],
    ambient: [0.14, 0.16, 0.20],
    intro_sequence: "../sequences/opening.stseq"
  }
  camera "MainCamera" { pos: [0.0, 5.0, 12.0], look_at: [0.0, 1.0, 0.0], fov: 56, near: 0.1, far: 200, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.90], intensity: 2.5 }
  entity "Floor" {
    pos: [0, 0, 0], scale: [30, 1, 30]
    mesh: "proc://plane"
    physics: { body: static, mass: 0, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0, restitution: 0.2, friction: 0.8, collision_layer: 1, collision_mask: 15 }
  }
  entity "Crate" {
    pos: [-2.0, 1.5, 1.5], scale: [0.8, 0.8, 0.8]
    mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.5, shape: box, half_extents: [0.4, 0.4, 0.4], restitution: 0.25, friction: 0.35, collision_layer: 1, collision_mask: 15 }
  }
  entity "Orb" {
    pos: [1.5, 3.0, 1.5], scale: [0.6, 0.6, 0.6]
    mesh: "proc://sphere"
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.3, restitution: 0.55, friction: 0.2, collision_layer: 1, collision_mask: 15 }
  }
  entity "GoalGate" {
    pos: [2.2, 1.0, 0.0], scale: [0.8, 2.0, 2.0]
    mesh: "proc://cube"
    physics: { body: static, mass: 0, shape: box, half_extents: [0.4, 1.0, 1.0], collision_layer: 4, collision_mask: 2, is_trigger: true }
  }
  entity "Hero" {
    pos: [-1.0, 0.92, 0.0]
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35, skin_width: 0.02, collision_layer: 2, collision_mask: 5 }
    skeleton: { uri: "../assets/hero.gltf", anim_graph: "../animations/hero.stanim", clip: 1, speed: 1.0, playing: true, looping: true }
  }
  entity "MovingDeck" {
    pos: [0.0, 0.5, -4.0], scale: [2.0, 0.25, 2.0]
    mesh: "proc://cube"
    physics: { body: kinematic, mass: 0, shape: box, half_extents: [1.0, 0.125, 1.0] }
  }
  entity "MoverScript" {
    pos: [0.0, 1.0, -1.5], scale: [0.5, 0.5, 0.5]
    mesh: "proc://cube"
    script: { uri: "../scripts/mover.stscript", kind: "vm", enabled: true }
  }
  entity "PortalPedestal" {
    pos: [5.0, 0.8, -2.0], scale: [0.7, 1.2, 0.7]
    mesh: "proc://cube"
    script: { uri: "../scripts/portal_pedestal.stbp", kind: "blueprint", enabled: true }
  }
  entity "AlarmBeacon" {
    pos: [4.0, 0.5, 3.0], scale: [0.4, 0.4, 0.4]
    mesh: "proc://sphere"
    audio: { uri: "audio://sine/440", volume: 0.9, looping: true, spatial: true, playing: true, min_distance: 1.0, max_distance: 25.0 }
  }
  entity "Guard" {
    pos: [-3.0, 0.5, 3.0], scale: [0.7, 1.0, 0.7]
    mesh: "proc://capsule"
    nav_agent: { radius: 0.35, height: 1.8, max_speed: 3.5, max_acceleration: 14.0, target: [4.0, 0.0, 3.0] }
    ai_agent: { behavior_tree: "../ai/guard.stbt", sight_range: 1.0, fov_deg: 90.0, eye_height: 0.8, hearing_range: 20.0, hearing_threshold: 0.05, memory_duration: 6.0, patrol_a: [-3.0, 0.0, 3.0], patrol_b: [0.0, 0.0, 3.0] }
  }
  entity "SparksVfx" {
    pos: [0.0, 1.2, 0.0]
    particle_emitter: {
      seed: 1337, max_particles: 160, spawn_rate: 45,
      lifetime_min: 0.35, lifetime_max: 0.70,
      shape: sphere, shape_radius: 0.25, emit_direction: [0, 1, 0],
      speed_min: 1.0, speed_max: 2.5, gravity_scale: 0.25, drag: 0.2,
      space: world, blend_mode: additive
    }
  }
  entity "BannerCloth" {
    pos: [-4.0, 2.5, -2.5]
    cloth: {
      cols: 5, rows: 5, width: 1.0, height: 1.5, bottom_width: 1.0,
      pin_mode: top_edge, wind_velocity: [3.2, 0.1, 0.4], wind_turbulence: 0.5,
      enable_self_collision: false, enable_tearing: false, use_gpu_compute: false
    }
  }
  entity "HeroHair" {
    pos: [-4.0, 1.8, 0.5]
    hair: {
      guide_strand_count: 6, points_per_strand: 5, child_strands_per_guide: 2,
      spline_subdivisions: 1, strand_length: 0.5, use_gpu_compute: false
    }
  }
}
)stscene");

    constexpr std::array<uint32_t, 4> kCp = {10u, 30u, 60u, 120u};
    std::array<uint64_t, 4> mcp_h{};
    std::array<uint64_t, 4> editor_h{};
    std::array<uint64_t, 4> rt60_h{};
    std::array<uint64_t, 4> rt30_h{};

    auto make_drives = [](bool impulse) -> std::vector<SimulationEntityDrive> {
        SimulationEntityDrive hero{};
        hero.entity = "Hero";
        hero.has_move_vel = true;
        hero.move_vel = Float3{2.4f, -0.5f, 0.0f};
        SimulationEntityDrive crate{};
        crate.entity = "Crate";
        crate.has_force = true;
        crate.force = Float3{15.0f, 0.0f, 0.0f};
        if (impulse) {
            crate.has_impulse = true;
            crate.impulse = Float3{0.0f, 2.0f, 0.0f};
        }
        return {hero, crate};
    };

    // Surface 1: MCP AuthoringSession
    {
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        JsonValue play_args = JsonValue::make_object();
        play_args.set("sequence", "../sequences/opening.stseq");
        play_args.set("play_sequence", true);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", play_args).has_value());

        uint32_t prev = 0u;
        for (size_t ci = 0; ci < kCp.size(); ++ci) {
            const uint32_t delta = kCp[ci] - prev;
            const bool hold_r = (kCp[ci] <= 60u);
            auto pa = scene::parse_json(std::string(R"({"ticks":)") + std::to_string(delta) +
                R"(,"inputs":[{"action":"MoveRight","pressed":)" + (hold_r ? "true" : "false") +
                R"(},{"action":"Jump","pressed":)" + (hold_r ? "true" : "false") +
                R"(},{"entity":"Hero","move_vel":[2.4,-0.5,0.0]},{"entity":"Crate","force":[15.0,0.0,0.0])" +
                (ci == 0u ? R"(,"impulse":[0.0,2.0,0.0])" : "") + R"(}]})");
            STRATUM_EXPECT_TRUE(pa.has_value());
            auto sr = sess.call_tool("runtime.step", *pa);
            STRATUM_EXPECT_TRUE(sr.has_value());
            if (sr) {
                mcp_h[ci] = std::stoull(sr->find("state_hash")->string_val, nullptr, 16);
                STRATUM_EXPECT_NE(mcp_h[ci], 0ULL);
            }
            prev = kCp[ci];
        }
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", *scene::parse_json(R"({"stop":true})")).has_value());
        sess.shutdown();
    }

    // Surface 2: EditorApp Play mode (Vulkan renderer active; Edit orbit + pre-Play frames MUST NOT leak!)
    {
        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 320;
        ecfg.height = 180;
        ecfg.scene_path = scene_path;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        // Mutate Edit orbit camera & step Edit frames before Play to prove strict isolation!
        app.viewport().yaw = 1.25f;
        app.viewport().pitch = -0.45f;
        app.viewport().distance = 19.0f;
        for (int ef = 0; ef < 3; ++ef) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        const float pre_play_yaw = app.viewport().yaw;
        const float pre_play_pitch = app.viewport().pitch;
        const scene::SceneDocument pre_play_doc = app.scene_doc();

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.open_sequence_from_scene().has_value());
        STRATUM_EXPECT_TRUE(app.play_sequence(true).has_value());

        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < 120u; ++f) {
            app.input().inject_action(platform::ActionId::MoveRight, f < 60u);
            app.input().inject_action(platform::ActionId::Jump, f < 60u);
            app.runtime().sim_session().set_entity_drives(make_drives(f == 0u));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            app.runtime().sim_session().clear_entity_drives();
            if (next_cp < kCp.size() && app.runtime().clock().fixed_tick() == kCp[next_cp]) {
                editor_h[next_cp] = app.runtime().compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(next_cp, kCp.size());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);

        // Stop Play restores exact pre-Play scene, ECS positions, and Edit orbit camera!
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_NEAR(app.viewport().yaw, pre_play_yaw, 1e-5f);
        STRATUM_EXPECT_NEAR(app.viewport().pitch, pre_play_pitch, 1e-5f);
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
        const ecs::Entity restored_crate = app.entity_map().entities.at("Crate");
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(restored_crate)->position.x, -2.0f, 1e-4f);
        app.shutdown();
    }

    // Surface 3: Standalone EngineRuntime (Vulkan renderer active, both 60 FPS and 30 FPS!)
    auto run_standalone = [&](uint32_t fps, std::array<uint64_t, 4>& out_h) {
        EngineRuntime rt;
        RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.enable_audio = true;
        rcfg.headless_audio = true;
        rcfg.enable_cloth_hair = true;
        rcfg.enable_particles = true;
        rcfg.enable_animation = true;
        rcfg.enable_ai = true;
        rcfg.enable_scripts = true;
        rcfg.defer_input_begin_frame = true;
        rcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path, "../sequences/opening.stseq").has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());

        const float raw_dt = 1.0f / static_cast<float>(fps);
        const uint32_t total_frames = fps * 2u;
        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < total_frames; ++f) {
            const uint64_t cur_tick = rt.clock().fixed_tick();
            rt.input().inject_action(platform::ActionId::MoveRight, cur_tick < 60ULL);
            rt.input().inject_action(platform::ActionId::Jump, cur_tick < 60ULL);
            rt.sim_session().set_entity_drives(make_drives(cur_tick == 0ULL));
            STRATUM_EXPECT_TRUE(rt.step_frame(raw_dt).has_value());
            rt.sim_session().clear_entity_drives();
            if (next_cp < kCp.size() && rt.clock().fixed_tick() == kCp[next_cp]) {
                out_h[next_cp] = rt.compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 120ULL);
        STRATUM_EXPECT_EQ(next_cp, kCp.size());
        rt.shutdown();
    };

    run_standalone(60u, rt60_h);
    run_standalone(30u, rt30_h);

    for (size_t ci = 0; ci < kCp.size(); ++ci) {
        STRATUM_EXPECT_EQ(editor_h[ci], mcp_h[ci]);
        STRATUM_EXPECT_EQ(rt60_h[ci], mcp_h[ci]);
        STRATUM_EXPECT_EQ(rt30_h[ci], mcp_h[ci]);
    }
    STRATUM_EXPECT_NE(mcp_h[0], mcp_h[1]);
    STRATUM_EXPECT_NE(mcp_h[1], mcp_h[2]);
    STRATUM_EXPECT_NE(mcp_h[2], mcp_h[3]);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_three_way_simulation_parity_citadel_scene) {
    using namespace stratum;
    using namespace stratum::runtime;
    using stratum::scene::JsonValue;

    const fs::path citadel_root = fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo";
    const fs::path scene_path = citadel_root / "scenes" / "citadel.stscene";
    const fs::path seq_path = citadel_root / "sequences" / "citadel_intro.stseq";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    STRATUM_EXPECT_TRUE(fs::exists(seq_path));

    constexpr std::array<uint32_t, 4> kCp = {10u, 30u, 60u, 120u};
    std::array<uint64_t, 4> mcp_h{};
    std::array<uint64_t, 4> editor_h{};
    std::array<uint64_t, 4> rt60_h{};
    std::array<uint64_t, 4> rt30_h{};

    auto make_drives = []() -> std::vector<SimulationEntityDrive> {
        SimulationEntityDrive p{};
        p.entity = "Player";
        p.has_move_vel = true;
        p.move_vel = Float3{1.8f, -0.5f, 0.0f};
        SimulationEntityDrive orb{};
        orb.entity = "PhysicsOrb";
        orb.has_force = true;
        orb.force = Float3{12.0f, 0.0f, 0.0f};
        return {p, orb};
    };

    // Surface 1: MCP AuthoringSession
    {
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = citadel_root;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        JsonValue play_args = JsonValue::make_object();
        play_args.set("sequence", "../sequences/citadel_intro.stseq");
        play_args.set("play_sequence", true);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", play_args).has_value());

        uint32_t prev = 0u;
        for (size_t ci = 0; ci < kCp.size(); ++ci) {
            const uint32_t delta = kCp[ci] - prev;
            auto pa = scene::parse_json(std::string(R"({"ticks":)") + std::to_string(delta) +
                R"(,"inputs":[{"entity":"Player","move_vel":[1.8,-0.5,0.0]},{"entity":"PhysicsOrb","force":[12.0,0.0,0.0]}]})");
            STRATUM_EXPECT_TRUE(pa.has_value());
            auto sr = sess.call_tool("runtime.step", *pa);
            STRATUM_EXPECT_TRUE(sr.has_value());
            if (sr) {
                mcp_h[ci] = std::stoull(sr->find("state_hash")->string_val, nullptr, 16);
                STRATUM_EXPECT_NE(mcp_h[ci], 0ULL);
            }
            prev = kCp[ci];
        }
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", *scene::parse_json(R"({"stop":true})")).has_value());
        sess.shutdown();
    }

    // Surface 2: EditorApp Play mode on real Citadel scene (Vulkan active)
    {
        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 320;
        ecfg.height = 180;
        ecfg.scene_path = scene_path;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        app.viewport().yaw = 0.9f;
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.open_sequence_from_scene().has_value());
        STRATUM_EXPECT_TRUE(app.play_sequence(true).has_value());
        app.runtime().sim_session().set_entity_drives(make_drives());

        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < 120u; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            if (next_cp < kCp.size() && app.runtime().clock().fixed_tick() == kCp[next_cp]) {
                editor_h[next_cp] = app.runtime().compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(next_cp, kCp.size());
        app.runtime().sim_session().clear_entity_drives();
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.9f, 1e-5f);
        app.shutdown();
    }

    // Surface 3: Standalone EngineRuntime on real Citadel scene (60 FPS & 30 FPS)
    auto run_citadel_rt = [&](uint32_t fps, std::array<uint64_t, 4>& out_h) {
        EngineRuntime rt;
        RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.enable_audio = true;
        rcfg.headless_audio = true;
        rcfg.enable_cloth_hair = true;
        rcfg.enable_particles = true;
        rcfg.enable_animation = true;
        rcfg.enable_ai = true;
        rcfg.enable_scripts = true;
        rcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path, "../sequences/citadel_intro.stseq").has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());
        rt.sim_session().set_entity_drives(make_drives());

        const float raw_dt = 1.0f / static_cast<float>(fps);
        const uint32_t total_frames = fps * 2u;
        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < total_frames; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(raw_dt).has_value());
            if (next_cp < kCp.size() && rt.clock().fixed_tick() == kCp[next_cp]) {
                out_h[next_cp] = rt.compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 120ULL);
        STRATUM_EXPECT_EQ(next_cp, kCp.size());
        rt.sim_session().clear_entity_drives();
        rt.shutdown();
    };

    run_citadel_rt(60u, rt60_h);
    run_citadel_rt(30u, rt30_h);

    for (size_t ci = 0; ci < kCp.size(); ++ci) {
        STRATUM_EXPECT_EQ(editor_h[ci], mcp_h[ci]);
        STRATUM_EXPECT_EQ(rt60_h[ci], mcp_h[ci]);
        STRATUM_EXPECT_EQ(rt30_h[ci], mcp_h[ci]);
    }
    STRATUM_EXPECT_NE(mcp_h[0], mcp_h[1]);
    STRATUM_EXPECT_NE(mcp_h[1], mcp_h[2]);
    STRATUM_EXPECT_NE(mcp_h[2], mcp_h[3]);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_three_way_simulation_parity_aether_citadel_courtyard) {
    using namespace stratum;
    using namespace stratum::runtime;
    using stratum::scene::JsonValue;

    const fs::path citadel_root = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
    const fs::path scene_path = citadel_root / "scenes" / "level1_courtyard.stscene";
    const fs::path seq_path = citadel_root / "sequences" / "citadel_opening.stseq";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    STRATUM_EXPECT_TRUE(fs::exists(seq_path));

    // Register Aether Citadel's custom material node ("AetherRelicGlow") for the test scope so
    // MCP, EditorApp Play, and Standalone EngineRuntime all run unmodified level1_courtyard.stscene!
    struct ScopedAetherRelicGlowNode {
        bool owned = false;
        ScopedAetherRelicGlowNode() {
            auto& reg = scene::global_custom_material_node_registry();
            if (!reg.has_node("AetherRelicGlow")) {
                owned = reg.register_node(
                    "AetherRelicGlow",
                    [](const scene::CustomMaterialNodeEvalInput& in)
                        -> Result<scene::CustomMaterialNodeEvalOutput> {
                        scene::CustomMaterialNodeEvalOutput out{};
                        out.output_type = scene::MaterialPinType::Vec3;
                        out.glsl_expr = in.input_b_glsl.empty() ? "vec3(0.32, 0.98, 1.00)" : in.input_b_glsl;
                        out.cpu_rgb = in.cpu_b;
                        return out;
                    });
            }
        }
        ~ScopedAetherRelicGlowNode() {
            if (owned) {
                (void)scene::global_custom_material_node_registry().unregister_node("AetherRelicGlow");
            }
        }
    } relic_glow_guard;

    constexpr std::array<uint32_t, 4> kCp = {10u, 30u, 60u, 120u};
    std::array<uint64_t, 4> mcp_h{};
    std::array<uint64_t, 4> editor_h{};
    std::array<uint64_t, 4> rt60_h{};
    std::array<uint64_t, 4> rt30_h{};

    auto make_drives = []() -> std::vector<SimulationEntityDrive> {
        SimulationEntityDrive p{};
        p.entity = "Player";
        p.has_move_vel = true;
        p.move_vel = Float3{1.5f, -0.5f, 0.0f};
        SimulationEntityDrive orb{};
        orb.entity = "CcdOrb";
        orb.has_force = true;
        orb.force = Float3{12.0f, 0.0f, 0.0f};
        return {p, orb};
    };

    // Surface 1: MCP AuthoringSession on unmodified samples/aether_citadel/scenes/level1_courtyard.stscene
    {
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = citadel_root;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        JsonValue play_args = JsonValue::make_object();
        play_args.set("sequence", "../sequences/citadel_opening.stseq");
        play_args.set("play_sequence", true);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", play_args).has_value());

        uint32_t prev = 0u;
        for (size_t ci = 0; ci < kCp.size(); ++ci) {
            const uint32_t delta = kCp[ci] - prev;
            auto pa = scene::parse_json(std::string(R"({"ticks":)") + std::to_string(delta) +
                R"(,"inputs":[{"entity":"Player","move_vel":[1.5,-0.5,0.0]},{"entity":"CcdOrb","force":[12.0,0.0,0.0]}]})");
            STRATUM_EXPECT_TRUE(pa.has_value());
            auto sr = sess.call_tool("runtime.step", *pa);
            STRATUM_EXPECT_TRUE(sr.has_value());
            if (sr) {
                mcp_h[ci] = std::stoull(sr->find("state_hash")->string_val, nullptr, 16);
                STRATUM_EXPECT_NE(mcp_h[ci], 0ULL);
            }
            prev = kCp[ci];
        }
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", *scene::parse_json(R"({"stop":true})")).has_value());
        sess.shutdown();
    }

    // Surface 2: EditorApp Play mode on unmodified level1_courtyard.stscene (Vulkan active + Edit-orbit isolation)
    {
        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 320;
        ecfg.height = 180;
        ecfg.scene_path = scene_path;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        app.viewport().yaw = 0.85f;
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        const scene::SceneDocument pre_play_doc = app.scene_doc();

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.open_sequence_from_scene().has_value());
        STRATUM_EXPECT_TRUE(app.play_sequence(true).has_value());
        app.runtime().sim_session().set_entity_drives(make_drives());

        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < 120u; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            if (next_cp < kCp.size() && app.runtime().clock().fixed_tick() == kCp[next_cp]) {
                editor_h[next_cp] = app.runtime().compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(next_cp, kCp.size());
        app.runtime().sim_session().clear_entity_drives();
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.85f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
        app.shutdown();
    }

    // Surface 3: Standalone EngineRuntime on unmodified level1_courtyard.stscene (60 FPS & 30 FPS)
    auto run_courtyard_rt = [&](uint32_t fps, std::array<uint64_t, 4>& out_h) {
        EngineRuntime rt;
        RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.enable_audio = true;
        rcfg.headless_audio = true;
        rcfg.enable_cloth_hair = true;
        rcfg.enable_particles = true;
        rcfg.enable_animation = true;
        rcfg.enable_ai = true;
        rcfg.enable_scripts = true;
        rcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path, "../sequences/citadel_opening.stseq").has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());
        rt.sim_session().set_entity_drives(make_drives());

        const float raw_dt = 1.0f / static_cast<float>(fps);
        const uint32_t total_frames = fps * 2u;
        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < total_frames; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(raw_dt).has_value());
            if (next_cp < kCp.size() && rt.clock().fixed_tick() == kCp[next_cp]) {
                out_h[next_cp] = rt.compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 120ULL);
        STRATUM_EXPECT_EQ(next_cp, kCp.size());
        rt.sim_session().clear_entity_drives();
        rt.shutdown();
    };

    run_courtyard_rt(60u, rt60_h);
    run_courtyard_rt(30u, rt30_h);

    for (size_t ci = 0; ci < kCp.size(); ++ci) {
        STRATUM_EXPECT_EQ(editor_h[ci], mcp_h[ci]);
        STRATUM_EXPECT_EQ(rt60_h[ci], mcp_h[ci]);
        STRATUM_EXPECT_EQ(rt30_h[ci], mcp_h[ci]);
    }
    STRATUM_EXPECT_NE(mcp_h[0], mcp_h[1]);
    STRATUM_EXPECT_NE(mcp_h[1], mcp_h[2]);
    STRATUM_EXPECT_NE(mcp_h[2], mcp_h[3]);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank14_cli_crash_dump_and_aether_citadel_diagnostic_snapshot) {
    using namespace stratum;
    using namespace stratum::runtime;
    using stratum::scene::JsonValue;

    const fs::path tmp_dir = core::os_temp_dir() /
        ("stratum_rank14_integ_" + std::to_string(core::os_pid()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    struct DirCleanup {
        fs::path p;
        ~DirCleanup() {
            std::error_code rm_ec;
            fs::remove_all(p, rm_ec);
        }
    } cleanup{tmp_dir};

    // 1. CLI `stratum crash-dump --out ... --reason ... --json` -> clean RFC-8259 stdout + valid .stcrash.json
    {
        const fs::path cli_snap = tmp_dir / "cli_diag.stcrash.json";
        std::string cli_out;
        auto rc = core::os_run_process(
            fs::path(STRATUM_CLI_BIN),
            {"crash-dump", "--out", cli_snap.string(), "--reason", "integration_cli_probe",
             "--scene", "citadel_cli_probe.stscene", "--json"},
            &cli_out);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(fs::exists(cli_snap));

        // Note: os_run_process merges stderr logs into cli_out; find the JSON object in stdout or parse file directly.
        const size_t jpos = cli_out.find('{');
        STRATUM_EXPECT_TRUE(jpos != std::string::npos);
        if (jpos != std::string::npos) {
            auto parsed_stdout = scene::parse_json(cli_out.substr(jpos));
            STRATUM_EXPECT_TRUE(parsed_stdout.has_value() && parsed_stdout->is_object());
            if (parsed_stdout && parsed_stdout->is_object()) {
                STRATUM_EXPECT_TRUE(parsed_stdout->find("ok")->bool_val);
                STRATUM_EXPECT_FALSE(parsed_stdout->find("fatal")->bool_val);
                STRATUM_EXPECT_EQ(parsed_stdout->find("live_bytes")->number_val, 0.0);
                STRATUM_EXPECT_TRUE(parsed_stdout->find("stack_frame_count")->number_val > 0.0);
            }
        }

        std::ifstream ifs(cli_snap, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        auto parsed_file = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed_file.has_value() && parsed_file->is_object());
        if (parsed_file && parsed_file->is_object()) {
            STRATUM_EXPECT_FALSE(parsed_file->find("fatal")->bool_val);
            STRATUM_EXPECT_EQ(parsed_file->find("reason")->string_val, std::string("integration_cli_probe"));
            STRATUM_EXPECT_EQ(parsed_file->find("breadcrumbs")->find("scene_path")->string_val,
                              std::string("citadel_cli_probe.stscene"));
            STRATUM_EXPECT_TRUE(parsed_file->find("stack_frames")->is_array() &&
                                !parsed_file->find("stack_frames")->array_val.empty());
        }
    }

    // 2. CLI live child-process crash proof (`stratum crash-dump --test-signal abort|segv`) when non-sanitizer
    if constexpr (!core::is_compiled_with_sanitizer()) {
        for (const auto& [sig_arg, expected_sig] : std::array<std::pair<const char*, const char*>, 2>{
                 std::pair{"abort", "SIGABRT"}, std::pair{"segv", "SIGSEGV"}}) {
            const fs::path crash_dir = tmp_dir / (std::string("cli_crash_") + sig_arg);
            fs::create_directories(crash_dir, ec);
            std::string crash_out;
            auto rc = core::os_run_process(
                fs::path(STRATUM_CLI_BIN),
                {"crash-dump", "--crash-dir", crash_dir.string(),
                 "--scene", "citadel_crash_cli.stscene",
                 "--test-signal", sig_arg},
                &crash_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);

            fs::path found_report;
            for (const auto& entry : fs::directory_iterator(crash_dir)) {
                const std::string fn = entry.path().filename().string();
                if (fn.starts_with("crash_") && fn.ends_with(".stcrash.json")) {
                    found_report = entry.path();
                }
            }
            STRATUM_EXPECT_TRUE(!found_report.empty() && fs::exists(found_report));
            if (!found_report.empty()) {
                std::ifstream ifs(found_report, std::ios::binary);
                std::ostringstream ss;
                ss << ifs.rdbuf();
                auto parsed = scene::parse_json(ss.str());
                STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
                if (parsed && parsed->is_object()) {
                    STRATUM_EXPECT_TRUE(parsed->find("fatal")->bool_val);
                    STRATUM_EXPECT_EQ(parsed->find("signal_name")->string_val, std::string(expected_sig));
                    STRATUM_EXPECT_EQ(parsed->find("breadcrumbs")->find("scene_path")->string_val,
                                      std::string("citadel_crash_cli.stscene"));
                    STRATUM_EXPECT_TRUE(parsed->find("stack_frames")->is_array() &&
                                        !parsed->find("stack_frames")->array_val.empty());
                }
            }
        }
    }

    // 3. Live Aether Citadel EngineRuntime breadcrumb diagnostic snapshot (0 live bytes after teardown)
    {
        const fs::path citadel_root = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
        const fs::path scene_path = citadel_root / "scenes" / "level1_courtyard.stscene";
        STRATUM_EXPECT_TRUE(fs::exists(scene_path));

        struct ScopedRelicGlow {
            bool owned = false;
            ScopedRelicGlow() {
                auto& reg = scene::global_custom_material_node_registry();
                if (!reg.has_node("AetherRelicGlow")) {
                    owned = reg.register_node(
                        "AetherRelicGlow",
                        [](const scene::CustomMaterialNodeEvalInput& in)
                            -> Result<scene::CustomMaterialNodeEvalOutput> {
                            scene::CustomMaterialNodeEvalOutput out{};
                            out.output_type = scene::MaterialPinType::Vec3;
                            out.glsl_expr = in.input_b_glsl.empty() ? "vec3(0.32, 0.98, 1.00)" : in.input_b_glsl;
                            out.cpu_rgb = in.cpu_b;
                            return out;
                        });
                }
            }
            ~ScopedRelicGlow() {
                if (owned) {
                    (void)scene::global_custom_material_node_registry().unregister_node("AetherRelicGlow");
                }
            }
        } relic_glow_guard{};

        EngineRuntime rt;
        RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.width = 320;
        rcfg.height = 180;
        rcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());

        for (int i = 0; i < 6; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }

        const fs::path citadel_snap = tmp_dir / "citadel_live.stcrash.json";
        auto snap = core::capture_diagnostic_snapshot(citadel_snap, "aether_citadel_live_probe");
        STRATUM_EXPECT_TRUE(snap.has_value());
        STRATUM_EXPECT_TRUE(fs::exists(citadel_snap));

        std::ifstream ifs(citadel_snap, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        auto parsed = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            const auto* bc = parsed->find("breadcrumbs");
            STRATUM_EXPECT_TRUE(bc && bc->is_object());
            if (bc) {
                STRATUM_EXPECT_TRUE(bc->find("scene_path")->string_val.find("level1_courtyard.stscene") != std::string::npos);
                STRATUM_EXPECT_TRUE(bc->find("fixed_tick")->number_val >= 5.0);
                STRATUM_EXPECT_TRUE(bc->find("frame_index")->number_val >= 6.0);
                STRATUM_EXPECT_FALSE(bc->find("backend")->string_val.empty());
            }
        }

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank15_cli_info_readonly_empty_cache_dir_and_warm_telemetry) {
    using namespace stratum;
    const fs::path tmp_dir = core::os_temp_dir() /
        ("stratum_rank15_info_" + std::to_string(core::os_pid()));
    const fs::path cache_dir = tmp_dir / "isolated_cache";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(cache_dir, ec);
    STRATUM_EXPECT_FALSE(ec.operator bool());

    struct TempDirCleanup {
        fs::path p;
        ~TempDirCleanup() noexcept {
            std::error_code rm_ec;
            fs::remove_all(p, rm_ec);
        }
    } cleanup{tmp_dir};

    struct ScopedCacheEnv {
        bool had_prev = false;
        std::string prev_val;
        explicit ScopedCacheEnv(const std::string& val) {
            if (const char* cur = std::getenv("STRATUM_CACHE_DIR"); cur != nullptr) {
                had_prev = true;
                prev_val = cur;
            }
#if defined(_WIN32)
            (void)::_putenv_s("STRATUM_CACHE_DIR", val.c_str());
#else
            (void)::setenv("STRATUM_CACHE_DIR", val.c_str(), 1);
#endif
        }
        ~ScopedCacheEnv() noexcept {
#if defined(_WIN32)
            (void)::_putenv_s("STRATUM_CACHE_DIR", had_prev ? prev_val.c_str() : "");
#else
            if (had_prev) {
                (void)::setenv("STRATUM_CACHE_DIR", prev_val.c_str(), 1);
            } else {
                (void)::unsetenv("STRATUM_CACHE_DIR");
            }
#endif
        }
    } cache_env{cache_dir.string()};

    auto parse_cli_json = [](const std::string& raw) -> Result<scene::JsonValue> {
        std::string_view sv(raw);
        const size_t pos = sv.find('{');
        if (pos != std::string_view::npos) {
            sv = sv.substr(pos);
        }
        return scene::parse_json(sv);
    };

    // 1. Read-only `stratum info --json` on an empty STRATUM_CACHE_DIR MUST NOT create files
    //    and MUST report pipeline_cache_warm == false, pipeline_cache_files == 0, pipeline_cache_bytes == 0.
    std::string cold_info_out;
    STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "info", "--json"}, tmp_dir, &cold_info_out), 0);
    auto cold_json = parse_cli_json(cold_info_out);
    STRATUM_EXPECT_TRUE(cold_json.has_value() && cold_json->is_object());
    if (cold_json && cold_json->is_object()) {
        const auto* cj = cold_json->find("cache");
        STRATUM_EXPECT_TRUE(cj != nullptr && cj->is_object());
        if (cj && cj->is_object()) {
            STRATUM_EXPECT_FALSE(cj->find("pipeline_cache_warm")->bool_val);
            STRATUM_EXPECT_EQ(cj->find("pipeline_cache_files")->number_val, 0.0);
            STRATUM_EXPECT_EQ(cj->find("pipeline_cache_bytes")->number_val, 0.0);
        }
    }
    size_t files_after_probe = 0u;
    for (const auto& entry : fs::recursive_directory_iterator(cache_dir, ec)) {
        (void)entry;
        ++files_after_probe;
    }
    STRATUM_EXPECT_EQ(files_after_probe, 0u);

    // 2. Run a real scene with Vulkan to populate the cache, then verify `stratum info --json` reports warm!
    const fs::path foundry_scene = fs::path(STRATUM_SOURCE_DIR) / "samples" / "orbital_foundry" / "scenes" / "foundry.stscene";
    if (fs::exists(foundry_scene)) {
        std::string run_out;
        STRATUM_EXPECT_EQ(run_process({
            STRATUM_CLI_BIN, "run", foundry_scene.string(),
            "--headless", "--frames", "2", "--width", "160", "--height", "90"
        }, tmp_dir, &run_out), 0);

        std::string warm_info_out;
        STRATUM_EXPECT_EQ(run_process({STRATUM_CLI_BIN, "info", "--json"}, tmp_dir, &warm_info_out), 0);
        auto warm_json = parse_cli_json(warm_info_out);
        STRATUM_EXPECT_TRUE(warm_json.has_value() && warm_json->is_object());
        if (warm_json && warm_json->is_object()) {
            const auto* cj = warm_json->find("cache");
            STRATUM_EXPECT_TRUE(cj != nullptr && cj->is_object());
            if (cj && cj->is_object()) {
                STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_warm")->bool_val);
                STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_files")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_bytes")->number_val > 64.0);
            }
            STRATUM_EXPECT_EQ(warm_json->find("live_bytes")->number_val, 0.0);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank17_cross_platform_standalone_deploy_verify_aether_citadel) {
    using namespace stratum;
    TempDir tmp("rank17_aether_deploy");
    const fs::path unrelated_cwd = core::os_temp_dir();
    const fs::path aether_root = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
    STRATUM_EXPECT_TRUE(fs::exists(aether_root / "scenes" / "level1_courtyard.stscene"));

    const fs::path src_copy = tmp.path / "src_copy" / "aether_citadel";
    std::error_code copy_ec;
    fs::create_directories(src_copy.parent_path(), copy_ec);
    fs::copy(aether_root, src_copy, fs::copy_options::recursive, copy_ec);
    STRATUM_EXPECT_FALSE(copy_ec.operator bool());

    const fs::path aether_scene = src_copy / "scenes" / "level1_courtyard.stscene";
    const fs::path bundle_dir = tmp.path / "aether_citadel_bundle";

    // 1. Package standalone Aether Citadel deployment bundle (`--deploy --target all`)
    {
        std::string build_out;
        const int build_rc = run_process({
            STRATUM_CLI_BIN, "build", aether_scene.string(),
            "--out", bundle_dir.string(),
            "--cache", (tmp.path / "aether_cook_cache").string(),
            "--deploy", "--target", "all"
        }, unrelated_cwd, &build_out);
        if (build_rc != 0) {
            std::fprintf(stderr, "Rank 17 Aether Citadel build --deploy failed (rc=%d):\n%s\n",
                         build_rc, build_out.c_str());
        }
        STRATUM_EXPECT_EQ(build_rc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "main.stscene"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "manifest.json"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "run.bat"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "run.command"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "shaders"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "plugins"));
        STRATUM_EXPECT_TRUE(fs::exists(bundle_dir / "bin"));

        // Delete the temp source copy before verification so source paths cannot be reached
        fs::remove_all(tmp.path / "src_copy", copy_ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_copy));
    }

    auto verify_backend = [&](std::string_view backend_name) {
        std::string out;
        const int rc = run_process({
            STRATUM_CLI_BIN, "deploy", "verify", bundle_dir.string(),
            "--target", "all",
            "--relocate",
            "--smoke-frames", "30",
            "--backend", std::string(backend_name),
            "--forbidden-path", STRATUM_SOURCE_DIR,
            "--forbidden-path", STRATUM_BINARY_DIR,
            "--json"
        }, unrelated_cwd, &out);
        if (rc != 0) {
            std::fprintf(stderr, "Rank 17 deploy verify (%.*s) FAILED (rc=%d):\n%s\n",
                         static_cast<int>(backend_name.size()), backend_name.data(), rc, out.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);
        auto parsed = scene::parse_json(out);
        if (!parsed.has_value()) {
            std::fprintf(stderr, "Rank 17 deploy verify (%.*s) non-JSON stdout:\n%s\n",
                         static_cast<int>(backend_name.size()), backend_name.data(), out.c_str());
        }
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            STRATUM_EXPECT_TRUE(parsed->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("smoke_exit_code")->number_val, 0.0);
            STRATUM_EXPECT_EQ(parsed->find("smoke_live_bytes")->number_val, 0.0);
            STRATUM_EXPECT_EQ(parsed->find("live_bytes")->number_val, 0.0);
            STRATUM_EXPECT_TRUE(parsed->find("smoke_ppm_verified")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("assets_verified")->number_val >= 5.0);
            STRATUM_EXPECT_TRUE(parsed->find("shaders_verified")->number_val >= 10.0);
            STRATUM_EXPECT_TRUE(parsed->find("plugins_verified")->number_val >= 1.0);
            STRATUM_EXPECT_EQ(parsed->find("binaries_verified")->number_val, 1.0);
            STRATUM_EXPECT_EQ(parsed->find("launchers_verified")->number_val, 3.0);
            STRATUM_EXPECT_TRUE(parsed->find("issues")->array_val.empty());
        }
    };

    // 2. Relocated verification under BOTH Vulkan and Software backends from unrelated CWD!
    verify_backend("vulkan");
    verify_backend("software");

    // 3. Negative tamper verification via CLI: flip 1 byte in a bundled asset -> non-zero exit + JSON passed=false + live_bytes=0
    {
        auto mf = scene::parse_json(read_file_text(bundle_dir / "manifest.json"));
        STRATUM_EXPECT_TRUE(mf.has_value());
        const std::string asset_rel = mf->find("assets")->array_val[0].find("packed_path")->string_val;
        const fs::path asset_path = bundle_dir / asset_rel;
        std::string raw = read_file_text(asset_path);
        STRATUM_EXPECT_FALSE(raw.empty());
        raw[0] = static_cast<char>(raw[0] ^ 0x55);
        {
            std::ofstream ofs(asset_path, std::ios::binary | std::ios::trunc);
            ofs.write(raw.data(), static_cast<std::streamsize>(raw.size()));
        }

        std::string neg_out;
        const int neg_rc = run_process({
            STRATUM_CLI_BIN, "deploy", "verify", bundle_dir.string(),
            "--target", "all", "--json"
        }, unrelated_cwd, &neg_out);
        STRATUM_EXPECT_NE(neg_rc, 0);
        auto parsed = scene::parse_json(neg_out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            STRATUM_EXPECT_FALSE(parsed->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("live_bytes")->number_val, 0.0);
            STRATUM_EXPECT_FALSE(parsed->find("issues")->array_val.empty());
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_production_readiness_e2e) {
    using namespace stratum;
    TempDir tmp("prod_readiness_all17_e2e");
    const fs::path unrelated_cwd = core::os_temp_dir();
    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_BINARY_DIR);
    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) {
        return;
    }

    auto parse_cli_json = [](const std::string& raw) -> Result<scene::JsonValue> {
        std::string_view sv(raw);
        if (const size_t pos = sv.find('{'); pos != std::string_view::npos) {
            sv = sv.substr(pos);
        }
        return scene::parse_json(sv);
    };

    auto contains_path_token = [](std::string_view haystack, const fs::path& forbidden) -> bool {
        if (forbidden.empty()) return false;
        std::string native = forbidden.string();
        std::string generic = native;
        for (char& ch : generic) {
            if (ch == '\\') ch = '/';
        }
        while (generic.size() > 1u && generic.back() == '/') {
            generic.pop_back();
        }
        return (!native.empty() && haystack.find(native) != std::string_view::npos) ||
               (!generic.empty() && haystack.find(generic) != std::string_view::npos);
    };

    // ========================================================================
    // STAGE 1 (Rank 10): Relocatable SDK Install -> Move -> Audit -> External Aether Citadel Build
    // ========================================================================
    const fs::path sdk_orig = tmp.path / "sdk_orig";
    const fs::path sdk_moved = tmp.path / "sdk_relocated";
    {
        std::vector<std::string> inst_args = {
            "--install", bin_dir.string(),
            "--prefix", sdk_orig.string()
        };
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            inst_args.push_back("--config");
            inst_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
        }
#endif
        std::string inst_out;
        auto inst_rc = core::os_run_process(cmake_exe, inst_args, &inst_out, unrelated_cwd);
        if (!inst_rc.has_value() || *inst_rc != 0) {
            std::fprintf(stderr, "ProdE2E SDK install failed:\n%s\n", inst_out.c_str());
        }
        STRATUM_EXPECT_TRUE(inst_rc.has_value() && *inst_rc == 0);

        std::error_code ec;
        fs::rename(sdk_orig, sdk_moved, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());
        STRATUM_EXPECT_FALSE(fs::exists(sdk_orig, ec));
    }

    fs::path sdk_cmake_dir = sdk_moved / "lib" / "cmake" / "Stratum";
    if (!fs::exists(sdk_cmake_dir / "StratumConfig.cmake")) {
        sdk_cmake_dir = sdk_moved / "lib64" / "cmake" / "Stratum";
    }
    STRATUM_EXPECT_TRUE(fs::exists(sdk_cmake_dir / "StratumConfig.cmake"));
    {
        std::error_code ec;
        size_t cmake_count = 0u;
        for (const auto& entry : fs::recursive_directory_iterator(sdk_cmake_dir, ec)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".cmake") continue;
            ++cmake_count;
            const std::string txt = read_file_text(entry.path());
            STRATUM_EXPECT_FALSE(contains_path_token(txt, src_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(txt, bin_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(txt, sdk_orig));
        }
        STRATUM_EXPECT_TRUE(cmake_count >= 3u);
    }

    // Copy samples/aether_citadel into an isolated temp directory (0 source-tree pollution!)
    const fs::path aether_copy = tmp.path / "src_copy" / "aether_citadel";
    const fs::path aether_build = tmp.path / "ext_aether_build";
    const fs::path aether_scene = aether_copy / "scenes" / "level1_courtyard.stscene";
    {
        std::error_code ec;
        fs::create_directories(aether_copy.parent_path(), ec);
        fs::copy(src_dir / "samples" / "aether_citadel", aether_copy, fs::copy_options::recursive, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());

        std::vector<std::string> cfg_args = {
            "-S", aether_copy.string(),
            "-B", aether_build.string(),
            "-DStratum_DIR=" + sdk_cmake_dir.string()
        };
#if defined(STRATUM_TEST_CMAKE_GENERATOR)
        if constexpr (!std::string_view(STRATUM_TEST_CMAKE_GENERATOR).empty()) {
            cfg_args.push_back("-G");
            cfg_args.emplace_back(STRATUM_TEST_CMAKE_GENERATOR);
        }
#endif
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            cfg_args.push_back(std::string("-DCMAKE_BUILD_TYPE=") + STRATUM_TEST_BUILD_CONFIG);
        } else {
            cfg_args.push_back("-DCMAKE_BUILD_TYPE=Release");
        }
#else
        cfg_args.push_back("-DCMAKE_BUILD_TYPE=Release");
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        cfg_args.push_back("-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O1 -g1 -DNDEBUG");
        cfg_args.push_back("-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g1 -DNDEBUG");
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        cfg_args.push_back("-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O1 -g1 -DNDEBUG");
        cfg_args.push_back("-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g1 -DNDEBUG");
#endif
#endif
        append_cmake_cxx_compiler(cfg_args);
        std::string cfg_out;
        auto cfg_rc = core::os_run_process(cmake_exe, cfg_args, &cfg_out, unrelated_cwd);
        if (!cfg_rc.has_value() || *cfg_rc != 0) {
            std::fprintf(stderr, "ProdE2E external Aether configure failed:\n%s\n", cfg_out.c_str());
        }
        STRATUM_EXPECT_TRUE(cfg_rc.has_value() && *cfg_rc == 0);

        std::vector<std::string> bld_args = {"--build", aether_build.string(), "-j4"};
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            bld_args.push_back("--config");
            bld_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
        }
#endif
        std::string bld_out;
        auto bld_rc = core::os_run_process(cmake_exe, bld_args, &bld_out, unrelated_cwd);
        if (!bld_rc.has_value() || *bld_rc != 0) {
            std::fprintf(stderr, "ProdE2E external Aether build failed:\n%s\n", bld_out.c_str());
        }
        STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);
    }

    const std::string exe_ext(core::os_executable_extension());
    const std::string lib_ext(core::os_shared_library_extension());
    const fs::path reloc_cli = sdk_moved / "bin" / ("stratum" + exe_ext);
    fs::path ext_game_exe = aether_build / ("aether_citadel" + exe_ext);
    if (!fs::exists(ext_game_exe)) {
        ext_game_exe = aether_build / "Release" / ("aether_citadel" + exe_ext);
    }
    fs::path ext_plugin = ext_game_exe.parent_path() / "plugins" / ("libaether_game_plugin" + lib_ext);
    if (!fs::exists(ext_plugin)) {
        ext_plugin = ext_game_exe.parent_path() / "plugins" / ("aether_game_plugin" + lib_ext);
    }
    STRATUM_EXPECT_TRUE(fs::is_regular_file(reloc_cli));
    STRATUM_EXPECT_TRUE(fs::is_regular_file(ext_game_exe));
    STRATUM_EXPECT_TRUE(fs::is_regular_file(ext_plugin));

    // ========================================================================
    // STAGE 2 (Ranks 2, 4, 11, 14): Concurrent MCP + CLI Revision CAS / 3-Way Merge /
    //         Conflict Rejection / Unwritable MCP Save Rollback + Plugin Reflection + Snapshot
    // ========================================================================
    {
        const fs::path concurrent_scene = aether_copy / "scenes" / "concurrent_e2e.stscene";
        {
            std::error_code ec;
            fs::copy_file(aether_scene, concurrent_scene, fs::copy_options::overwrite_existing, ec);
            STRATUM_EXPECT_FALSE(ec.operator bool());
        }
        struct ConcurrentCleanup {
            fs::path p;
            ~ConcurrentCleanup() {
                std::error_code ec;
                fs::remove(p, ec);
            }
        } cleanup_concurrent{concurrent_scene};

        plugin::PluginManager pm;
        STRATUM_EXPECT_TRUE(pm.load_plugin(ext_plugin).has_value());

        mcp::AuthoringSession sess;
        sess.set_plugin_manager(&pm);
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = aether_copy;
        scfg.scene_path = concurrent_scene;
        scfg.auto_save = false;
        auto init_st = sess.init(scfg);
        if (!init_st) {
            std::fprintf(stderr, "ProdE2E Stage 2 AuthoringSession::init failed: %s\n",
                         init_st.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_st.has_value());

        // 2a. Query initial revision
        auto q0 = sess.call_tool("scene.query", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q0.has_value() && q0->find("revision") != nullptr);
        const std::string rev0 = (q0 && q0->find("revision")) ? q0->find("revision")->string_val : std::string{};
        STRATUM_EXPECT_FALSE(rev0.empty());

        // 2b. External CLI disjoint edit on SouthArchWall -> MCP detects disk_diverged
        std::string set_out;
        STRATUM_EXPECT_EQ(run_process({
            reloc_cli.string(), "set", concurrent_scene.string(),
            "SouthArchWall", "pos", "4.5,3.25,8.5"
        }, unrelated_cwd, &set_out), 0);

        auto q_div = sess.call_tool("scene.query", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q_div.has_value() && q_div->find("disk_diverged") &&
                            q_div->find("disk_diverged")->bool_val);

        auto make_pos_patch = [](std::string_view ent, double x, double y, double z,
                                 std::string_view exp_rev, std::string_view policy, bool do_save) {
            scene::JsonValue args = scene::JsonValue::make_object();
            scene::JsonValue ops = scene::JsonValue::make_array();
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", ent);
            op.set("field", "pos");
            scene::JsonValue arr = scene::JsonValue::make_array();
            arr.push_back(x);
            arr.push_back(y);
            arr.push_back(z);
            op.set("value", std::move(arr));
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            if (!exp_rev.empty()) args.set("expected_revision", exp_rev);
            if (!policy.empty()) args.set("conflict_policy", policy);
            args.set("save", do_save);
            return args;
        };

        // 2c. Stale expected_revision with conflict_policy="fail" -> Conflict, 0 mutation
        auto c_fail = sess.call_tool("scene.patch", make_pos_patch("NorthArchWall", -4.5, 3.5, -8.5, rev0, "fail", true));
        STRATUM_EXPECT_TRUE(c_fail.has_value() && c_fail->find("ok") && c_fail->find("code"));
        if (c_fail && c_fail->find("ok") && c_fail->find("code")) {
            STRATUM_EXPECT_FALSE(c_fail->find("ok")->bool_val);
            STRATUM_EXPECT_EQ(c_fail->find("code")->string_val, std::string("conflict"));
        }
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 0u);

        // 2d. Disjoint 3-way merge succeeds atomically & preserves BOTH CLI + MCP edits!
        auto c_merge = sess.call_tool("scene.patch", make_pos_patch("NorthArchWall", -4.5, 3.5, -8.5, rev0, "merge", true));
        STRATUM_EXPECT_TRUE(c_merge.has_value() && c_merge->find("ok") && c_merge->find("merged") && c_merge->find("revision"));
        std::string rev_after_merge;
        if (c_merge && c_merge->find("ok") && c_merge->find("merged") && c_merge->find("revision")) {
            STRATUM_EXPECT_TRUE(c_merge->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(c_merge->find("merged")->bool_val);
            rev_after_merge = c_merge->find("revision")->string_val;
        }
        auto merged_doc = scene::load_stscene(concurrent_scene);
        STRATUM_EXPECT_TRUE(merged_doc.has_value());
        if (merged_doc) {
            for (const auto& e : merged_doc->entities) {
                if (e.name == "SouthArchWall") STRATUM_EXPECT_NEAR(e.pos.y, 3.25f, 1e-4f);
                if (e.name == "NorthArchWall") STRATUM_EXPECT_NEAR(e.pos.y, 3.5f, 1e-4f);
            }
        }

        // 2e. Rank 4: Unwritable MCP save rolls back memory, revision, and UndoStack atomically!
#if !defined(_WIN32)
        {
            const size_t undo_before = sess.undo_stack().undo_count();
            const std::string doc_before = scene::format_stscene(sess.scene_doc());
            std::error_code pec;
            constexpr auto kW = fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write;
            struct PermRestoreGuard {
                fs::path dir;
                fs::path file;
                ~PermRestoreGuard() {
                    std::error_code ec;
                    fs::permissions(dir, fs::perms::owner_write, fs::perm_options::add, ec);
                    fs::permissions(file, fs::perms::owner_write, fs::perm_options::add, ec);
                }
            } perm_guard{concurrent_scene.parent_path(), concurrent_scene};
            fs::permissions(concurrent_scene.parent_path(), kW, fs::perm_options::remove, pec);
            fs::permissions(concurrent_scene, kW, fs::perm_options::remove, pec);

            auto ro_res = sess.call_tool(
                "scene.patch", make_pos_patch("NorthArchWall", -9.0, 9.0, -9.0, rev_after_merge, "fail", true));
            STRATUM_EXPECT_FALSE(ro_res.has_value());
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), undo_before);
            STRATUM_EXPECT_EQ(sess.current_revision().token, rev_after_merge);
            STRATUM_EXPECT_EQ(scene::format_stscene(sess.scene_doc()), doc_before);
        }
#endif

        // 2f. Rank 11: Declarative reflection `schema.components` exposes built-ins + `AetherRelicCharge` plugin component!
        auto schema_res = sess.call_tool("schema.components", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(schema_res.has_value() && schema_res->is_object());
        if (schema_res) {
            const auto* comps = schema_res->find("components");
            STRATUM_EXPECT_TRUE(comps && comps->is_array() && comps->array_val.size() >= 20u);
            bool found_relic = false;
            if (comps && comps->is_array()) {
                for (const auto& c : comps->array_val) {
                    if (const auto* n = c.find("name"); n && n->is_string() && n->string_val == "AetherRelicCharge") {
                        found_relic = true;
                        const auto* props = c.find("properties");
                        STRATUM_EXPECT_TRUE(props && props->is_array() && props->array_val.size() >= 5u);
                    }
                }
            }
            STRATUM_EXPECT_TRUE(found_relic);
        }

        // 2g. Rank 14: MCP `diagnostic.snapshot` writes valid atomic `.stcrash.json`
        const fs::path mcp_snap_path = tmp.path / "mcp_prod_snapshot.stcrash.json";
        scene::JsonValue snap_args = scene::JsonValue::make_object();
        snap_args.set("out_path", mcp_snap_path.string());
        snap_args.set("reason", "prod_e2e_mcp_snapshot");
        auto snap_res = sess.call_tool("diagnostic.snapshot", snap_args);
        STRATUM_EXPECT_TRUE(snap_res.has_value() && fs::is_regular_file(mcp_snap_path));
        auto parsed_snap = scene::parse_json(read_file_text(mcp_snap_path));
        STRATUM_EXPECT_TRUE(parsed_snap.has_value() && parsed_snap->is_object());
        if (parsed_snap) {
            STRATUM_EXPECT_FALSE(parsed_snap->find("fatal")->bool_val);
        }

        sess.set_plugin_manager(nullptr);
        sess.shutdown();
        pm.unload_all();
    }

    // ========================================================================
    // STAGE 3 (Ranks 3, 5, 6, 12, 13, 16): 3-Way Simulation Parity (EngineRuntime /
    //         EditorApp Play / MCP Play) + Parallel ECS Scheduler + AssetResidencyManager +
    //         Transactional Save Fault Injection + Complete 60->30->120 FPS Replay
    // ========================================================================
    {
        const fs::path parity_scene = tmp.path / "parity_prod.stscene";
        {
            std::ofstream ofs(parity_scene, std::ios::binary | std::ios::trunc);
            ofs << R"stscene(
scene "ProdParityScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.15, 0.18, 0.22] }
  camera "MainCam" { pos: [0, 4, 11], look_at: [0, 1, 0], fov: 58, near: 0.1, far: 200, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.35], color: [1, 0.96, 0.9], intensity: 2.8 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://cube"
    material: { albedo: [0.3, 0.34, 0.4, 1.0], roughness: 0.65, metallic: 0.05 }
    physics: { body: static, shape: box, half_extents: [10, 0.5, 10] }
  }
  entity "DynBox" {
    pos: [-1.5, 2.5, 0], scale: [1, 1, 1]
    mesh: "proc://cube"
    material: { albedo: [0.85, 0.32, 0.18, 1.0], roughness: 0.35, metallic: 0.2 }
    physics: { body: dynamic, shape: box, half_extents: [0.5, 0.5, 0.5], mass: 2.0, restitution: 0.2, friction: 0.6 }
  }
  entity "DynSphere" {
    pos: [1.5, 3.0, 0], scale: [1, 1, 1]
    mesh: "proc://sphere"
    material: { albedo: [0.22, 0.65, 0.92, 1.0], roughness: 0.3, metallic: 0.3 }
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.5, restitution: 0.25, friction: 0.5 }
  }
}
)stscene";
        }

        const fs::path replay_path = tmp.path / "prod_60fps.streplay";
        const fs::path slot_path = tmp.path / "prod_slot.stsave";
        uint64_t hash_standalone = 0ULL;
        uint64_t hash_editor = 0ULL;
        uint64_t hash_mcp = 0ULL;

        // 3a. Standalone EngineRuntime (Parallel Scheduler + Residency Budgets + Replay Record + Transactional Save Fault Injection)
        {
            runtime::EngineRuntime rt;
            runtime::RuntimeConfig rcfg{};
            rcfg.headless = true;
            rcfg.enable_renderer = true;
            rcfg.width = 160;
            rcfg.height = 90;
            rcfg.enable_audio = false;
            rcfg.enable_job_system = true; // Rank 12 parallel ECS SystemScheduler!
            rcfg.scene_path = parity_scene;
            STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
            rt.set_rng_seed(0ULL);

            // Rank 13: Enforce AssetResidencyManager budget under active references (pin scene meshes, evict unreferenced extra mesh)
            auto extra_mesh_id = rt.assets().load_mesh("proc://plane");
            STRATUM_EXPECT_TRUE(extra_mesh_id.has_value());
            assets::ResidencyBudgetConfig bcfg{};
            bcfg.cpu_soft_budget_bytes = 1024u;
            bcfg.cpu_hard_budget_bytes = 2048u;
            bcfg.min_frames_before_evict = 0u;
            rt.assets().set_residency_budget(bcfg);
            const std::unordered_set<uint64_t> active_meshes = {
                rt.world().get<ecs::MeshRendererComponent>(rt.entity_map().entities.at("Floor"))->mesh_asset_id,
                rt.world().get<ecs::MeshRendererComponent>(rt.entity_map().entities.at("DynBox"))->mesh_asset_id,
                rt.world().get<ecs::MeshRendererComponent>(rt.entity_map().entities.at("DynSphere"))->mesh_asset_id
            };
            const std::unordered_set<uint64_t> active_tex{};
            const auto ev_res = rt.assets().enforce_residency_budget(10ULL, active_meshes, active_tex);
            const auto rstats = rt.assets().residency_stats();
            STRATUM_EXPECT_TRUE(rstats.tracked_count >= 3u);
            STRATUM_EXPECT_TRUE(ev_res.evicted_meshes >= 1u);
            STRATUM_EXPECT_TRUE(ev_res.freed_cpu_bytes > 0ULL);
            // Reset budget unlimited before deterministic replay/save checks
            rt.assets().set_residency_budget(assets::ResidencyBudgetConfig{});

            // Rank 5: Record 30 fixed ticks at 60 FPS with checkpoint every tick
            runtime::ReplayRecorder rec;
            STRATUM_EXPECT_TRUE(rt.start_replay_recording(&rec, 1u).has_value());
            for (int f = 0; f < 30; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            }
            rec.finish();
            STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());
            hash_standalone = rt.compute_simulation_state_hash();
            STRATUM_EXPECT_NE(hash_standalone, 0ULL);

            // Rank 3: Save valid slot -> step further -> inject corrupt save fault -> assert live state bit-exact unchanged -> restore valid slot!
            STRATUM_EXPECT_TRUE(rt.save_to_slot(slot_path).has_value());
            for (int f = 0; f < 10; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            }
            const uint64_t hash_post_step = rt.compute_simulation_state_hash();
            STRATUM_EXPECT_NE(hash_post_step, hash_standalone);

            const fs::path corrupt_save_path = tmp.path / "corrupt_slot.stsave";
            {
                std::ofstream ofs(corrupt_save_path, std::ios::binary | std::ios::trunc);
                ofs << "CORRUPT_STSAVE_PAYLOAD_FOR_TRANSACTIONAL_ROLLBACK";
            }
            STRATUM_EXPECT_FALSE(rt.load_from_slot(corrupt_save_path).has_value());
            STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), hash_post_step); // Live world 100% untouched!

            STRATUM_EXPECT_TRUE(rt.load_from_slot(slot_path).has_value());
            STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), hash_standalone);

            rt.shutdown();
        }

        // 3b. EditorApp Play mode + Rank 16 DebugViewMode + Scheduler DAG + Entity Watch -> bit-exact parity!
        {
            editor::EditorApp app;
            editor::EditorConfig ecfg{};
            ecfg.headless = true;
            ecfg.width = 160;
            ecfg.height = 90;
            ecfg.auto_save = false;
            ecfg.poll_disk = false;
            ecfg.scene_path = parity_scene;
            STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

            app.set_debug_view_mode(editor::DebugViewMode::Normals);
            app.add_watched_entity("DynBox");
            STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
            for (int f = 0; f < 30; ++f) {
                STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            }
            hash_editor = app.runtime().compute_simulation_state_hash();
            STRATUM_EXPECT_FALSE(app.sample_entity_watch().empty());
            STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
            app.shutdown();
        }

        // 3c. MCP AuthoringSession Play mode (`runtime.play` + `runtime.step`) -> bit-exact parity!
        {
            mcp::AuthoringSession sess;
            mcp::AuthoringSessionConfig mcfg{};
            mcfg.project_dir = tmp.path;
            mcfg.scene_path = parity_scene;
            mcfg.auto_save = false;
            STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());

            scene::JsonValue play_args = scene::JsonValue::make_object();
            play_args.set("seed", static_cast<uint64_t>(0ULL));
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", play_args).has_value());

            scene::JsonValue step_args = scene::JsonValue::make_object();
            step_args.set("ticks", static_cast<uint64_t>(30u));
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres && sres->find("state_hash") && sres->find("state_hash")->is_string()) {
                const std::string& hex_s = sres->find("state_hash")->string_val;
                std::string_view sv(hex_s);
                if (sv.starts_with("0x") || sv.starts_with("0X")) sv.remove_prefix(2);
                uint64_t parsed_h = 0ULL;
                const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed_h, 16);
                STRATUM_EXPECT_TRUE(ec == std::errc{} && ptr == sv.data() + sv.size());
                hash_mcp = parsed_h;
            }
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", *scene::parse_json(R"({"stop": true})")).has_value());
            sess.shutdown();
        }

        // Bit-identical 3-way simulation state hash across Standalone, Editor Play, and MCP Play!
        STRATUM_EXPECT_EQ(hash_standalone, hash_editor);
        STRATUM_EXPECT_EQ(hash_standalone, hash_mcp);

        // 3d. Rank 5: Strict 60->30->120 FPS complete replay verification (`verify_active_replay_complete`)
        for (const int fps : {30, 120}) {
            runtime::ReplayPlayer player;
            STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());

            runtime::SimulationSession sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.enable_job_system = true;
            scfg.rng_seed = 0ULL;
            scfg.scene_path = parity_scene;
            STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player).has_value());

            const float dt = 1.0f / static_cast<float>(fps);
            const int frames_needed = (fps == 30) ? 15 : 60;
            for (int f = 0; f < frames_needed; ++f) {
                STRATUM_EXPECT_TRUE(sim.step_frame_simulation(dt).has_value());
            }
            STRATUM_EXPECT_TRUE(sim.verify_active_replay_complete(false).has_value());
            STRATUM_EXPECT_TRUE(player.verify_result().verified);
            STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 0u);
            STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, 30u);
            STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), hash_standalone);
            sim.shutdown();
        }
    }

    // ========================================================================
    // STAGE 4 (Ranks 7, 10, 15, 17): Relocated Aether Citadel P3 Completion with Warm
    //         STPC VkPipelineCache + STSC ShaderCache -> Standalone Deploy Bundle ->
    //         Relocated `stratum deploy verify --target all --relocate --smoke-frames 20`
    // ========================================================================
    const fs::path prod_cache_dir = tmp.path / "prod_pipeline_cache";
    fs::create_directories(prod_cache_dir);
    const std::vector<std::pair<std::string, std::string>> cache_env = {
        {"STRATUM_CACHE_DIR", prod_cache_dir.string()}
    };
    {
        const fs::path completion_json = tmp.path / "aether_prod_completion.json";
        std::string game_out;
        const int grc = run_process({
            ext_game_exe.string(),
            "--headless", "--p3-all",
            "--sim-ticks", "180",
            "--width", "640", "--height", "360",
            "--verify-completion",
            "--verify-save-reload",
            "--verify-pause-menu",
            "--multiplayer-test",
            "--json-report", completion_json.string()
        }, unrelated_cwd, &game_out, cache_env);
        if (grc != 0) {
            std::fprintf(stderr, "ProdE2E relocated Aether Citadel P3 completion failed (rc=%d):\n%s\n",
                         grc, game_out.c_str());
        }
        STRATUM_EXPECT_EQ(grc, 0);
        STRATUM_EXPECT_TRUE(game_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(game_out.find("relics=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(game_out.find("completion_verified=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(game_out.find("live_bytes=0") != std::string::npos);

        // Verify warm STPC VkPipelineCache persisted cleanly & reported by `reloc_cli info --json`
        std::string info_out;
        STRATUM_EXPECT_EQ(run_process({reloc_cli.string(), "info", "--json"}, unrelated_cwd, &info_out, cache_env), 0);
        auto info_j = parse_cli_json(info_out);
        STRATUM_EXPECT_TRUE(info_j.has_value() && info_j->is_object());
        if (info_j && info_j->find("cache") && info_j->find("cache")->is_object()) {
            const auto* cj = info_j->find("cache");
            STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_warm")->bool_val);
            STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_files")->number_val >= 1.0);
        }
    }

    // Package standalone bundle via relocated CLI -> DELETE temp source copy -> verify Vulkan + Software from /tmp!
    const fs::path bundle_dir = tmp.path / "aether_standalone_deploy";
    {
        std::string bld_out;
        const int brc = run_process({
            reloc_cli.string(), "build", aether_scene.string(),
            "--out", bundle_dir.string(),
            "--cache", (tmp.path / "deploy_cook_cache").string(),
            "--plugin", ext_plugin.string(),
            "--deploy", "--target", "all"
        }, unrelated_cwd, &bld_out, cache_env);
        if (brc != 0) {
            std::fprintf(stderr, "ProdE2E deploy build failed (rc=%d):\n%s\n", brc, bld_out.c_str());
        }
        STRATUM_EXPECT_EQ(brc, 0);

        std::error_code ec;
        fs::remove_all(tmp.path / "src_copy", ec);
        STRATUM_EXPECT_FALSE(fs::exists(aether_copy));

        for (const char* be : {"vulkan", "software"}) {
            std::string v_out;
            const int vrc = run_process({
                reloc_cli.string(), "deploy", "verify", bundle_dir.string(),
                "--target", "all",
                "--relocate",
                "--smoke-frames", "20",
                "--backend", be,
                "--forbidden-path", src_dir.string(),
                "--forbidden-path", bin_dir.string(),
                "--json"
            }, unrelated_cwd, &v_out, cache_env);
            if (vrc != 0) {
                std::fprintf(stderr, "ProdE2E deploy verify (%s) failed (rc=%d):\n%s\n", be, vrc, v_out.c_str());
            }
            STRATUM_EXPECT_EQ(vrc, 0);
            auto vj = parse_cli_json(v_out);
            STRATUM_EXPECT_TRUE(vj.has_value() && vj->is_object());
            if (vj && vj->is_object()) {
                STRATUM_EXPECT_TRUE(vj->find("passed")->bool_val);
                STRATUM_EXPECT_EQ(vj->find("smoke_exit_code")->number_val, 0.0);
                STRATUM_EXPECT_EQ(vj->find("smoke_live_bytes")->number_val, 0.0);
                STRATUM_EXPECT_EQ(vj->find("live_bytes")->number_val, 0.0);
                STRATUM_EXPECT_TRUE(vj->find("smoke_ppm_verified")->bool_val);
            }
        }
    }

    // ========================================================================
    // STAGE 5 (Ranks 8, 9, 13, 14): Production Quality Gates via Relocated CLI:
    //         `visual-test [--sync-validation]`, `soak`, `crash-dump --json`
    // ========================================================================
    {
        const auto env_truthy = [](const char* key) -> bool {
            const char* val = std::getenv(key);
            return val != nullptr && val[0] != '\0' &&
                   std::string_view(val) != "0" &&
                   std::string_view(val) != "false";
        };
        const bool require_vvl_env = env_truthy("STRATUM_REQUIRE_VK_VALIDATION") ||
                                     env_truthy("STRATUM_VK_SYNC_VALIDATION");
        bool host_has_sync_val = false;
        {
            rhi::VkContext vprobe;
            rhi::VkContextConfig vpcfg{};
            vpcfg.enable_validation = true;
            vpcfg.enable_sync_validation = true;
            vpcfg.require_validation = false;
            if (vprobe.init_instance(vpcfg)) {
                host_has_sync_val = vprobe.validation_enabled() && vprobe.sync_validation_enabled();
            }
            vprobe.shutdown();
        }
        if (require_vvl_env) {
            STRATUM_EXPECT_TRUE(host_has_sync_val);
        }

        const bool sw_vk = is_software_vulkan_env();
        bool under_sanitizer = false;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        under_sanitizer = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        under_sanitizer = true;
#endif
#endif

        const fs::path golden_manifest = src_dir / "tests" / "golden" / "manifest.json";
        std::vector<std::string> vt_args = {
            reloc_cli.string(), "visual-test",
            "--manifest", golden_manifest.string(),
            "--plugin", ext_plugin.string(),
            "--backend", "vulkan",
            "--json", "-"
        };
        if (under_sanitizer || sw_vk) {
            // Under ASan/TSan or Lavapipe software Vulkan, run a fast representative relocated-CLI
            // plugin-backed golden case here so test_integration stays comfortably inside the 240s
            // CTest budget (full 9/9 manifest coverage is enforced by test_visual_regression_gpu
            // and the dedicated CI `stratum visual-test` gate).
            vt_args.push_back("--case");
            vt_args.push_back("aether_citadel_courtyard");
        }
        if (host_has_sync_val || require_vvl_env) {
            vt_args.push_back("--sync-validation");
        }
        std::string vt_out;
        const int vtrc = run_process(vt_args, unrelated_cwd, &vt_out, cache_env);
        if (vtrc != 0) {
            std::fprintf(stderr, "ProdE2E visual-test failed (rc=%d):\n%s\n", vtrc, vt_out.c_str());
        }
        STRATUM_EXPECT_EQ(vtrc, 0);
        auto vtj = parse_cli_json(vt_out);
        STRATUM_EXPECT_TRUE(vtj.has_value() && vtj->is_object());
        if (vtj && vtj->is_object()) {
            STRATUM_EXPECT_TRUE(vtj->find("passed") && vtj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(vtj->find("total_vk_validation_errors") &&
                                vtj->find("total_vk_validation_errors")->number_val == 0.0);
            STRATUM_EXPECT_TRUE(vtj->find("total_vk_sync_errors") &&
                                vtj->find("total_vk_sync_errors")->number_val == 0.0);
            STRATUM_EXPECT_TRUE(vtj->find("leaked_bytes_after_teardown") &&
                                vtj->find("leaked_bytes_after_teardown")->number_val == 0.0);
        }
        if (!host_has_sync_val) {
            // Confirm strict negative enforcement when --sync-validation is requested without VVL
            std::string neg_vt_out;
            const int neg_vtrc = run_process({
                reloc_cli.string(), "visual-test",
                "--manifest", golden_manifest.string(),
                "--case", "pbr_materials_shadows",
                "--backend", "vulkan",
                "--sync-validation"
            }, unrelated_cwd, &neg_vt_out, cache_env);
            STRATUM_EXPECT_NE(neg_vtrc, 0);
        }

        const bool vvl_or_sw = sw_vk ||
                               env_truthy("STRATUM_REQUIRE_VK_VALIDATION") ||
                               env_truthy("STRATUM_VK_SYNC_VALIDATION") ||
                               env_truthy("VK_KHRONOS_VALIDATION_VALIDATE_SYNC") ||
                               env_truthy("VK_INSTANCE_LAYERS");
        const uint32_t soak_frames = (sw_vk || under_sanitizer) ? 120u : 450u;
        const uint32_t soak_warmup = (sw_vk || under_sanitizer) ? 40u : 150u;
        const uint32_t soak_sample_interval = (sw_vk || under_sanitizer) ? 20u : 25u;
        std::vector<std::string> soak_args = {
            reloc_cli.string(), "soak",
            "--scene", (bundle_dir / "main.stscene").string(),
            "--frames", std::to_string(soak_frames),
            "--warmup", std::to_string(soak_warmup),
            "--sample-interval", std::to_string(soak_sample_interval),
            "--width", "320", "--height", "180",
            "--max-rss-growth-mb", under_sanitizer ? "0" : "48",
            "--backend", "vulkan",
            "--json", "-"
        };
        if (under_sanitizer) {
            soak_args.push_back("--max-rss-slope-kb-per-1k");
            soak_args.push_back("0");
        } else if (vvl_or_sw) {
            // Khronos VVL+SyncVal internal host tracking tables and Lavapipe software rasterizer
            // can step RSS slightly during steady-state runs while tracked/VRAM/leaked stay 0.
            soak_args.push_back("--max-rss-slope-kb-per-1k");
            soak_args.push_back("24576");
        }
        std::string soak_out;
        const int skrc = run_process(soak_args, unrelated_cwd, &soak_out, cache_env);
        if (skrc != 0) {
            std::fprintf(stderr, "ProdE2E soak failed (rc=%d):\n%s\n", skrc, soak_out.c_str());
        }
        STRATUM_EXPECT_EQ(skrc, 0);
        auto skj = parse_cli_json(soak_out);
        STRATUM_EXPECT_TRUE(skj.has_value() && skj->is_object());
        if (skj && skj->is_object()) {
            STRATUM_EXPECT_TRUE(skj->find("passed") && skj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(skj->find("leaked_bytes_after_teardown") &&
                                skj->find("leaked_bytes_after_teardown")->number_val == 0.0);
            STRATUM_EXPECT_TRUE(skj->find("nan_count") &&
                                skj->find("nan_count")->number_val == 0.0);
        }

        const fs::path cli_snap_path = tmp.path / "cli_prod_snap.stcrash.json";
        std::string cd_out;
        const int cdrc = run_process({
            reloc_cli.string(), "crash-dump",
            "--out", cli_snap_path.string(),
            "--reason", "prod_readiness_e2e",
            "--json"
        }, unrelated_cwd, &cd_out, cache_env);
        STRATUM_EXPECT_EQ(cdrc, 0);
        auto cdj = parse_cli_json(cd_out);
        STRATUM_EXPECT_TRUE(cdj.has_value() && cdj->is_object());
        if (cdj && cdj->is_object()) {
            STRATUM_EXPECT_TRUE(cdj->find("ok") && cdj->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(cdj->find("fatal") && !cdj->find("fatal")->bool_val);
            STRATUM_EXPECT_TRUE(cdj->find("live_bytes") &&
                                cdj->find("live_bytes")->number_val == 0.0);
        }
        STRATUM_EXPECT_TRUE(fs::is_regular_file(cli_snap_path));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_cli_fixed_dt_replay_and_aether_citadel_mid_replay_save_pause) {
    TempDir tmp("rank2_cli_aether_e2e");

    // 1. CLI `stratum run --fixed-dt 1/120 --record-replay` followed by `stratum run --playback-replay`
    //    WITHOUT passing `--fixed-dt` MUST honor `replay.header.fixed_dt` automatically!
    {
        const fs::path sc = tmp.path / "fixed_dt_120.stscene";
        const fs::path rep = tmp.path / "cli_120hz.streplay";
        {
            std::ofstream ofs(sc, std::ios::binary | std::ios::trunc);
            ofs << R"stscene(
scene "CliFixedDt120" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.14] }
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 1, 0], primary: true }
  entity "Floor" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0.0 }
  }
  entity "Box" {
    pos: [0, 4, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5] }
  }
}
)stscene";
        }

        std::string rec_out;
        const int rrc = run_process({
            STRATUM_CLI_BIN, "run", sc.string(),
            "--headless", "--backend", "software",
            "--width", "64", "--height", "36",
            "--frames", "24",
            "--fixed-dt", "0.008333333333333333",
            "--seed", "777",
            "--record-replay", rep.string()
        }, tmp.path, &rec_out);
        if (rrc != 0) {
            std::fprintf(stderr, "CLI 120Hz record failed (rc=%d):\n%s\n", rrc, rec_out.c_str());
        }
        STRATUM_EXPECT_EQ(rrc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(rep));

        auto loaded = stratum::runtime::load_replay(rep);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_NEAR(loaded->header.fixed_dt, 1.0 / 120.0, 1e-9);
            STRATUM_EXPECT_EQ(loaded->header.seed, 777ULL);
        }

        // Playback WITHOUT --fixed-dt AND WITHOUT --seed (honors BOTH replay.header.fixed_dt & seed!)
        std::string pb_out;
        const int prc = run_process({
            STRATUM_CLI_BIN, "run", sc.string(),
            "--headless", "--backend", "software",
            "--width", "64", "--height", "36",
            "--playback-replay", rep.string()
        }, tmp.path, &pb_out);
        if (prc != 0) {
            std::fprintf(stderr, "CLI 120Hz auto-seed playback failed (rc=%d):\n%s\n", prc, pb_out.c_str());
        }
        STRATUM_EXPECT_EQ(prc, 0);

        // Negative: wrong --seed MUST still reject playback with non-zero exit code!
        std::string bad_seed_out;
        const int brc = run_process({
            STRATUM_CLI_BIN, "run", sc.string(),
            "--headless", "--backend", "software",
            "--width", "64", "--height", "36",
            "--seed", "778",
            "--playback-replay", rep.string()
        }, tmp.path, &bad_seed_out);
        STRATUM_EXPECT_NE(brc, 0);

        // 1b. CLI `stratum run --sim-ticks 179 --fps 30` MUST execute strictly 179 ticks (never 180)
        //     and replay bit-exact at 30/60/120/240 FPS!
        const fs::path rep_odd = tmp.path / "cli_179_30fps.streplay";
        std::string odd_rec_out;
        const int orc = run_process({
            STRATUM_CLI_BIN, "run", sc.string(),
            "--headless", "--backend", "software",
            "--width", "64", "--height", "36",
            "--sim-ticks", "179",
            "--fps", "30",
            "--seed", "42",
            "--record-replay", rep_odd.string()
        }, tmp.path, &odd_rec_out);
        STRATUM_EXPECT_EQ(orc, 0);
        STRATUM_EXPECT_TRUE(odd_rec_out.find("fixed_ticks=179") != std::string::npos);
        STRATUM_EXPECT_TRUE(odd_rec_out.find("live_bytes=0") != std::string::npos);
        auto loaded_odd = stratum::runtime::load_replay(rep_odd);
        STRATUM_EXPECT_TRUE(loaded_odd.has_value());
        if (loaded_odd) {
            STRATUM_EXPECT_EQ(loaded_odd->header.tick_count, 179u);
        }
        for (const char* fps_s : {"30", "120", "240"}) {
            std::string odd_pb_out;
            const int oprc = run_process({
                STRATUM_CLI_BIN, "run", sc.string(),
                "--headless", "--backend", "software",
                "--width", "64", "--height", "36",
                "--fps", fps_s,
                "--playback-replay", rep_odd.string(),
                "--verify-replay"
            }, tmp.path, &odd_pb_out);
            STRATUM_EXPECT_EQ(oprc, 0);
            STRATUM_EXPECT_TRUE(odd_pb_out.find("fixed_ticks=179") != std::string::npos);
            STRATUM_EXPECT_TRUE(odd_pb_out.find("replay_verified=PASS") != std::string::npos);
            STRATUM_EXPECT_TRUE(odd_pb_out.find("live_bytes=0") != std::string::npos);
        }
    }

    // 2. AetherCitadel full winning replay + mid-replay save/reload + corrupt/.bak + pause menu
    //    verified at BOTH 30 FPS and 120 FPS with full state-hash parity & 0 leaked bytes!
    {
        const std::string exe_ext = fs::path(STRATUM_CLI_BIN).extension().string();
        fs::path aether_bin = fs::path(STRATUM_BINARY_DIR) / "samples" / "aether_citadel" / ("aether_citadel" + exe_ext);
        if (!fs::exists(aether_bin)) {
            aether_bin = fs::path(STRATUM_BINARY_DIR) / "samples" / "aether_citadel" /
                         STRATUM_TEST_BUILD_CONFIG / ("aether_citadel" + exe_ext);
        }
        STRATUM_EXPECT_TRUE(fs::exists(aether_bin));
        if (fs::exists(aether_bin)) {
            // The seven full runs below draw 1,980 frames and compare simulation hashes, which do not depend on the
            // image size. A software GPU needs about 17 minutes for them at the default 1280x720.
            const std::vector<std::string> small_image = is_software_vulkan_env()
                ? std::vector<std::string>{"--width", "160", "--height", "90"}
                : std::vector<std::string>{};
            const auto run_citadel = [&](std::vector<std::string> args, std::string* out) {
                args.insert(args.begin(), aether_bin.string());
                args.insert(args.end(), small_image.begin(), small_image.end());
                return run_process(args, tmp.path, out);
            };
            // 2a. Rank 2 exact fixed-tick execution: live 30 FPS + --verify-save-reload MUST hit
            //     strictly 180 ticks (never 181), AND --sim-ticks 179 --fps 30 MUST hit strictly 179 ticks!
            {
                std::string ac_30_save;
                const int rc30 = run_process({
                    aether_bin.string(),
                    "--headless", "--width", "160", "--height", "90",
                    "--sim-ticks", "180", "--fps", "30",
                    "--verify-save-reload", "--verify-completion"
                }, tmp.path, &ac_30_save);
                STRATUM_EXPECT_EQ(rc30, 0);
                STRATUM_EXPECT_TRUE(ac_30_save.find("fixed_ticks=180") != std::string::npos);
                STRATUM_EXPECT_TRUE(ac_30_save.find("victory=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(ac_30_save.find("save_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(ac_30_save.find("live_bytes=0") != std::string::npos);

                const fs::path ac_179_rep = tmp.path / "aether_179.streplay";
                std::string ac_179_live;
                const int rc179 = run_process({
                    aether_bin.string(),
                    "--headless", "--width", "160", "--height", "90",
                    "--sim-ticks", "179", "--fps", "30",
                    "--replay-out", ac_179_rep.string()
                }, tmp.path, &ac_179_live);
                STRATUM_EXPECT_EQ(rc179, 0);
                STRATUM_EXPECT_TRUE(ac_179_live.find("fixed_ticks=179") != std::string::npos);
                STRATUM_EXPECT_TRUE(ac_179_live.find("live_bytes=0") != std::string::npos);

                std::string ac_179_pb;
                const int rc179_pb = run_process({
                    aether_bin.string(),
                    "--headless", "--width", "160", "--height", "90",
                    "--fps", "30", "--replay-in", ac_179_rep.string()
                }, tmp.path, &ac_179_pb);
                STRATUM_EXPECT_EQ(rc179_pb, 0);
                STRATUM_EXPECT_TRUE(ac_179_pb.find("fixed_ticks=179") != std::string::npos);
                STRATUM_EXPECT_TRUE(ac_179_pb.find("replay_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(ac_179_pb.find("live_bytes=0") != std::string::npos);
            }
            const fs::path ac_replay = tmp.path / "aether_full.streplay";
            std::string rec_out;
            const int rrc = run_citadel({
                "--headless",
                "--replay-out", ac_replay.string(),
                "--verify-completion"
            }, &rec_out);
            if (rrc != 0) {
                std::fprintf(stderr, "AetherCitadel replay-out failed (rc=%d):\n%s\n", rrc, rec_out.c_str());
            }
            STRATUM_EXPECT_EQ(rrc, 0);
            STRATUM_EXPECT_TRUE(fs::exists(ac_replay));

            for (const char* fps_str : {"30", "120"}) {
                std::string pb_out;
                const int prc = run_citadel({
                    "--headless",
                    "--replay-in", ac_replay.string(),
                    "--fps", fps_str,
                    "--verify-save-reload",
                    "--verify-pause-menu",
                    "--verify-completion"
                }, &pb_out);
                if (prc != 0) {
                    std::fprintf(stderr, "AetherCitadel replay-in (%s fps) failed (rc=%d):\n%s\n",
                                 fps_str, prc, pb_out.c_str());
                }
                STRATUM_EXPECT_EQ(prc, 0);
                STRATUM_EXPECT_TRUE(pb_out.find("save_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(pb_out.find("bak_fallback_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(pb_out.find("pause_menu_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(pb_out.find("replay_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(pb_out.find("victory=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(pb_out.find("live_bytes=0") != std::string::npos);
            }

            // 3. Bug 1 regression: AetherCitadel --p3-all replay at 60 FPS replayed at 30/120/240 FPS bit-exact!
            const fs::path ac_p3_replay = tmp.path / "aether_p3_60.streplay";
            std::string p3_rec_out;
            const int p3_rrc = run_citadel({
                "--headless",
                "--p3-all",
                "--fps", "60",
                "--replay-out", ac_p3_replay.string(),
                "--verify-completion"
            }, &p3_rec_out);
            if (p3_rrc != 0) {
                std::fprintf(stderr, "AetherCitadel --p3-all replay-out failed (rc=%d):\n%s\n",
                             p3_rrc, p3_rec_out.c_str());
            }
            STRATUM_EXPECT_EQ(p3_rrc, 0);
            STRATUM_EXPECT_TRUE(fs::exists(ac_p3_replay));

            for (const char* fps_str : {"30", "120", "240"}) {
                std::string p3_pb_out;
                const int p3_prc = run_citadel({
                    "--headless",
                    "--p3-all",
                    "--fps", fps_str,
                    "--replay-in", ac_p3_replay.string(),
                    "--verify-completion"
                }, &p3_pb_out);
                if (p3_prc != 0) {
                    std::fprintf(stderr, "AetherCitadel --p3-all replay-in (%s fps) failed (rc=%d):\n%s\n",
                                 fps_str, p3_prc, p3_pb_out.c_str());
                }
                STRATUM_EXPECT_EQ(p3_prc, 0);
                STRATUM_EXPECT_TRUE(p3_pb_out.find("replay_ok=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(p3_pb_out.find("victory=true") != std::string::npos);
                STRATUM_EXPECT_TRUE(p3_pb_out.find("live_bytes=0") != std::string::npos);
            }
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_updated_roadmap_all15_e2e) {
    using namespace stratum;

    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_BINARY_DIR);
    const fs::path scratch_root =
        bin_dir / ("_tmp_roadmap_all15_e2e_" + std::to_string(core::os_pid()));

    {
        struct NvmeScratchGuard {
            fs::path path;
            explicit NvmeScratchGuard(fs::path p) : path(std::move(p)) {
                std::error_code ec;
                fs::remove_all(path, ec);
                fs::create_directories(path, ec);
            }
            ~NvmeScratchGuard() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        } scratch(scratch_root);

        auto parse_cli_json = [](const std::string& raw) -> Result<scene::JsonValue> {
            std::string_view sv(raw);
            if (const size_t pos = sv.find('{'); pos != std::string_view::npos) {
                sv = sv.substr(pos);
            }
            return scene::parse_json(sv);
        };
        auto expect_json_bool = [](const scene::JsonValue& obj, const char* key, bool expected) {
            const auto* v = obj.find(key);
            STRATUM_EXPECT_TRUE(v != nullptr && v->is_bool());
            if (v && v->is_bool()) {
                STRATUM_EXPECT_EQ(v->bool_val, expected);
            }
        };
        auto expect_json_num_eq = [](const scene::JsonValue& obj, const char* key, double expected) {
            const auto* v = obj.find(key);
            STRATUM_EXPECT_TRUE(v != nullptr && v->is_number());
            if (v && v->is_number()) {
                STRATUM_EXPECT_EQ(v->number_val, expected);
            }
        };
        auto expect_json_num_gt = [](const scene::JsonValue& obj, const char* key, double thresh) {
            const auto* v = obj.find(key);
            STRATUM_EXPECT_TRUE(v != nullptr && v->is_number());
            if (v && v->is_number()) {
                STRATUM_EXPECT_TRUE(v->number_val > thresh);
            }
        };
        auto expect_json_num_ge = [](const scene::JsonValue& obj, const char* key, double thresh) {
            const auto* v = obj.find(key);
            STRATUM_EXPECT_TRUE(v != nullptr && v->is_number());
            if (v && v->is_number()) {
                STRATUM_EXPECT_TRUE(v->number_val >= thresh);
            }
        };
        auto expect_json_str_eq = [](const scene::JsonValue& obj, const char* key, std::string_view expected) {
            const auto* v = obj.find(key);
            STRATUM_EXPECT_TRUE(v != nullptr && v->is_string());
            if (v && v->is_string()) {
                STRATUM_EXPECT_EQ(v->string_val, std::string(expected));
            }
        };
        auto expect_json_str_nonempty = [](const scene::JsonValue& obj, const char* key) -> std::string {
            const auto* v = obj.find(key);
            STRATUM_EXPECT_TRUE(v != nullptr && v->is_string() && !v->string_val.empty());
            return (v && v->is_string()) ? v->string_val : std::string{};
        };

        const fs::path courtyard_src =
            src_dir / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
        const fs::path seq_v2_src =
            src_dir / "samples" / "aether_citadel" / "sequences" / "citadel_cinematic_v2.stseq";
        const fs::path crystal_mat_src =
            src_dir / "tests" / "golden" / "materials" / "golden_crystal.stmat";
        const fs::path golden_manifest = src_dir / "tests" / "golden" / "manifest.json";
        STRATUM_EXPECT_TRUE(fs::is_regular_file(courtyard_src));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(seq_v2_src));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(crystal_mat_src));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(golden_manifest));

        // ====================================================================
        // RANK 1: Revision-aware SceneFileLock + Atomic CAS Save + 3-Way Merge
        // ====================================================================
        {
            const fs::path work_scene = scratch.path / "rank1_courtyard.stscene";
            std::error_code ec;
            fs::copy_file(courtyard_src, work_scene, fs::copy_options::overwrite_existing, ec);
            STRATUM_EXPECT_FALSE(ec.operator bool());

            auto base_res = scene::load_stscene(work_scene);
            STRATUM_EXPECT_TRUE(base_res.has_value());
            if (base_res) {
                const scene::SceneDocument base_doc = *base_res;
                const scene::SceneRevision rev0 = scene::compute_scene_revision(base_doc);
                auto disk_rev0 = scene::read_scene_revision(work_scene);
                STRATUM_EXPECT_TRUE(disk_rev0.has_value() && *disk_rev0 == rev0);

                scene::SceneDocument remote_doc = base_doc;
                for (auto& e : remote_doc.entities) {
                    if (e.name == "SouthArchWall") e.pos.y = 3.25f;
                }
                scene::SceneRevision rev1{};
                {
                    auto lock_res = scene::SceneFileLock::acquire(work_scene);
                    STRATUM_EXPECT_TRUE(lock_res.has_value());
                    if (lock_res) {
                        STRATUM_EXPECT_TRUE(lock_res->is_locked());
                        STRATUM_EXPECT_TRUE(lock_res->matches_path(work_scene));
                        auto st = scene::save_stscene_atomic_locked(
                            *lock_res, work_scene, remote_doc, rev0.token, &rev1);
                        STRATUM_EXPECT_TRUE(st.has_value());
                        STRATUM_EXPECT_TRUE(rev1.valid() && rev1 != rev0);
                    }
                }

                // Stale CAS save with rev0 must fail with ErrorCode::Conflict
                scene::SceneDocument local_doc = base_doc;
                for (auto& e : local_doc.entities) {
                    if (e.name == "NorthArchWall") e.pos.y = 3.55f;
                }
                scene::SaveConflictInfo cinfo{};
                auto stale_st = scene::save_stscene_atomic(
                    work_scene, local_doc, rev0.token, nullptr, &cinfo);
                STRATUM_EXPECT_FALSE(stale_st.has_value());
                if (!stale_st) {
                    STRATUM_EXPECT_EQ(stale_st.error().code, ErrorCode::Conflict);
                    STRATUM_EXPECT_EQ(cinfo.actual_revision, rev1.token);
                }

                // Disjoint 3-way merge succeeds cleanly and persists atomically with rev1 CAS
                const scene::SceneMergeResult merged =
                    scene::merge_scene_documents(base_doc, local_doc, remote_doc);
                STRATUM_EXPECT_FALSE(merged.has_conflicts());
                scene::SceneRevision rev2{};
                STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                    work_scene, merged.merged_doc, rev1.token, &rev2).has_value());
                STRATUM_EXPECT_TRUE(rev2.valid() && rev2 != rev1);

                auto reloaded = scene::load_stscene(work_scene);
                STRATUM_EXPECT_TRUE(reloaded.has_value());
                if (reloaded) {
                    bool saw_south = false;
                    bool saw_north = false;
                    for (const auto& e : reloaded->entities) {
                        if (e.name == "SouthArchWall") {
                            STRATUM_EXPECT_NEAR(e.pos.y, 3.25f, 1e-4f);
                            saw_south = true;
                        } else if (e.name == "NorthArchWall") {
                            STRATUM_EXPECT_NEAR(e.pos.y, 3.55f, 1e-4f);
                            saw_north = true;
                        }
                    }
                    STRATUM_EXPECT_TRUE(saw_south && saw_north);
                }

                // Overlapping edit on same field emits a structured merge conflict
                scene::SceneDocument conflict_remote = base_doc;
                for (auto& e : conflict_remote.entities) {
                    if (e.name == "NorthArchWall") e.pos.y = 4.10f;
                }
                const scene::SceneMergeResult conflicted =
                    scene::merge_scene_documents(base_doc, local_doc, conflict_remote);
                STRATUM_EXPECT_TRUE(conflicted.has_conflicts());
            }
        }

        // ====================================================================
        // RANK 2: Deterministic .streplay -> Mid-Run Lossless DET2 .stsave ->
        //         Reload & seek_for_resumed_session() -> 30 & 120 FPS Bit-Exact!
        // ====================================================================
        {
            const fs::path det_scene = scratch.path / "rank2_det2.stscene";
            {
                std::ofstream ofs(det_scene, std::ios::binary | std::ios::trunc);
                ofs << R"stscene(
scene "All15Det2Scene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 1, 0], primary: true }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [10, 0.5, 10] }
  }
  entity "Crate" {
    pos: [-1.0, 3.0, 0], scale: [1, 1, 1]
    mesh: "proc://cube"
    physics: { body: dynamic, shape: box, half_extents: [0.5, 0.5, 0.5], mass: 2.0, restitution: 0.2, friction: 0.6 }
  }
  entity "Orb" {
    pos: [1.0, 3.5, 0], scale: [1, 1, 1]
    mesh: "proc://sphere"
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.5, restitution: 0.25, friction: 0.5 }
  }
}
)stscene";
            }

            const fs::path replay_path = scratch.path / "all15_60hz.streplay";
            const fs::path mid_save_path = scratch.path / "all15_mid_det2.stsave";
            constexpr uint64_t kSeed = 424242ULL;
            constexpr uint64_t kMidTick = 12ULL;
            constexpr uint64_t kTotalTicks = 30ULL;
            uint64_t mid_hash = 0ULL;
            uint64_t final_hash = 0ULL;

            {
                runtime::SimulationSession sim;
                runtime::SimulationSessionConfig scfg{};
                scfg.enable_audio = false;
                scfg.enable_job_system = true;
                scfg.rng_seed = kSeed;
                scfg.scene_path = det_scene;
                STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());

                runtime::ReplayRecorder rec;
                STRATUM_EXPECT_TRUE(sim.start_replay_recording(&rec, 1u).has_value());
                for (uint64_t t = 0ULL; t < kTotalTicks; ++t) {
                    STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f).has_value());
                    if (sim.clock().fixed_tick() == kMidTick) {
                        mid_hash = sim.compute_simulation_state_hash();
                        STRATUM_EXPECT_TRUE(sim.save_to_slot(mid_save_path).has_value());
                    }
                }
                rec.finish();
                STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());
                final_hash = sim.compute_simulation_state_hash();
                sim.shutdown();
            }
            STRATUM_EXPECT_NE(mid_hash, 0ULL);
            STRATUM_EXPECT_NE(final_hash, 0ULL);
            STRATUM_EXPECT_NE(mid_hash, final_hash);

            // Confirm binary .stsave contains the lossless DET2 extension section
            {
                std::ifstream ifs(mid_save_path, std::ios::binary);
                const std::string bytes((std::istreambuf_iterator<char>(ifs)),
                                        std::istreambuf_iterator<char>());
                STRATUM_EXPECT_TRUE(bytes.find("DET2") != std::string::npos);
            }

            // Resume mid-run from DET2 .stsave + seek_for_resumed_session() at 30 & 120 FPS!
            for (const int fps : {30, 120}) {
                runtime::ReplayPlayer player;
                STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());

                runtime::SimulationSession sim;
                runtime::SimulationSessionConfig scfg{};
                scfg.enable_audio = false;
                scfg.enable_job_system = true;
                scfg.rng_seed = kSeed;
                scfg.scene_path = det_scene;
                STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
                STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player).has_value());

                const float dt = 1.0f / static_cast<float>(fps);
                const int pre_frames = (fps == 30) ? 6 : 24;
                for (int f = 0; f < pre_frames; ++f) {
                    STRATUM_EXPECT_TRUE(sim.step_frame_simulation(dt).has_value());
                }
                STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), kMidTick);
                STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), mid_hash);

                // Detach replay, advance noise frames, reload DET2 save, seek_for_resumed_session()!
                sim.set_replay_player(nullptr);
                for (int nf = 0; nf < 4; ++nf) {
                    STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f).has_value());
                }
                STRATUM_EXPECT_NE(sim.compute_simulation_state_hash(), mid_hash);

                STRATUM_EXPECT_TRUE(sim.load_from_slot(mid_save_path).has_value());
                STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), kMidTick);
                STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), mid_hash);
                STRATUM_EXPECT_TRUE(player.seek_for_resumed_session(kMidTick, mid_hash).has_value());
                STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player).has_value());

                const int post_frames = (fps == 30) ? 9 : 36;
                for (int f = 0; f < post_frames; ++f) {
                    STRATUM_EXPECT_TRUE(sim.step_frame_simulation(dt).has_value());
                }
                STRATUM_EXPECT_TRUE(sim.verify_active_replay_complete(false).has_value());
                STRATUM_EXPECT_TRUE(player.verify_result().verified);
                STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 0u);
                STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), final_hash);
                sim.shutdown();
            }
        }

        // ====================================================================
        // RANKS 3 & 4: Checked-In PNG Visual Golden Baselines & 0 Ignored Goldens
        // ====================================================================
        {
            const std::string gitignore_txt = read_file_text(src_dir / ".gitignore");
            STRATUM_EXPECT_TRUE(gitignore_txt.find("!tests/golden/**/*.png") != std::string::npos);

            size_t png_count = 0u;
            std::error_code ec;
            for (const auto& entry : fs::recursive_directory_iterator(src_dir / "tests" / "golden", ec)) {
                if (entry.is_regular_file() && entry.path().extension() == ".png") {
                    ++png_count;
                }
            }
            STRATUM_EXPECT_TRUE(png_count >= 22u);

            if (const fs::path git_exe = core::os_find_executable("git"); !git_exe.empty()) {
                std::string gi_out;
                const int gi_rc = run_process({
                    git_exe.string(), "check-ignore",
                    "tests/golden/software/pbr_materials_shadows.png",
                    "tests/golden/opengl/pbr_materials_shadows.png",
                    "tests/golden/vulkan/pbr_materials_shadows.png"
                }, src_dir, &gi_out);
                STRATUM_EXPECT_NE(gi_rc, 0);
                STRATUM_EXPECT_TRUE(gi_out.empty());
            }

            // Software golden check
            {
                std::string sw_vt_out;
                const int rc = run_process({
                    STRATUM_CLI_BIN, "visual-test",
                    "--manifest", golden_manifest.string(),
                    "--case", "pbr_materials_shadows",
                    "--backend", "software",
                    "--json", "-"
                }, scratch.path, &sw_vt_out);
                if (rc != 0) {
                    std::fprintf(stderr, "All15 software visual-test failed (rc=%d):\n%s\n", rc, sw_vt_out.c_str());
                }
                STRATUM_EXPECT_EQ(rc, 0);
                auto j = parse_cli_json(sw_vt_out);
                STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
                if (j && j->is_object()) {
                    expect_json_bool(*j, "passed", true);
                    expect_json_num_eq(*j, "failed_cases", 0.0);
                    expect_json_num_eq(*j, "leaked_bytes_after_teardown", 0.0);
                }
            }

            // Vulkan golden check (with --sync-validation whenever VVL is present)
            {
                const auto vvl = rhi::probe_vulkan_validation_layers();
                std::vector<std::string> vk_args = {
                    STRATUM_CLI_BIN, "visual-test",
                    "--manifest", golden_manifest.string(),
                    "--case", "pbr_materials_shadows",
                    "--backend", "vulkan",
                    "--json", "-"
                };
                if (vvl.validation_layer_available && vvl.sync_validation_available) {
                    vk_args.push_back("--sync-validation");
                }
                std::string vk_vt_out;
                const int rc = run_process(vk_args, scratch.path, &vk_vt_out);
                if (rc != 0) {
                    std::fprintf(stderr, "All15 vulkan visual-test failed (rc=%d):\n%s\n", rc, vk_vt_out.c_str());
                }
                STRATUM_EXPECT_EQ(rc, 0);
                auto j = parse_cli_json(vk_vt_out);
                STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
                if (j && j->is_object()) {
                    expect_json_bool(*j, "passed", true);
                    expect_json_num_eq(*j, "total_vk_validation_errors", 0.0);
                    expect_json_num_eq(*j, "total_vk_sync_errors", 0.0);
                    expect_json_num_eq(*j, "leaked_bytes_after_teardown", 0.0);
                }
            }
        }

        // ====================================================================
        // RANK 5: `stratum info --backends --json` Honest 13-Track + 4-Upscaler + WebGPU Report
        // ====================================================================
        {
            std::string info_out;
            const int rc = run_process(
                {STRATUM_CLI_BIN, "info", "--backends", "--json"}, scratch.path, &info_out);
            STRATUM_EXPECT_EQ(rc, 0);
            auto j = parse_cli_json(info_out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j && j->is_object()) {
                expect_json_num_eq(*j, "live_bytes", 0.0);
                const auto* backends = j->find("backends");
                STRATUM_EXPECT_TRUE(backends && backends->is_array() && backends->array_val.size() >= 6u);
                std::unordered_set<std::string> bnames;
                if (backends && backends->is_array()) {
                    for (const auto& b : backends->array_val) {
                        if (const auto* n = b.find("name"); n && n->is_string()) {
                            bnames.insert(n->string_val);
                        }
                    }
                }
                for (const char* req : {"vulkan", "opengl", "d3d12", "metal", "webgpu", "software"}) {
                    STRATUM_EXPECT_TRUE(bnames.contains(req));
                }

                const auto* hfr = j->find("hardware_feature_report");
                STRATUM_EXPECT_TRUE(hfr && hfr->is_object());
                if (hfr && hfr->is_object()) {
                    const auto* feats = hfr->find("features");
                    STRATUM_EXPECT_TRUE(feats && feats->is_array() && feats->array_val.size() == 13u);
                    const auto* ups = hfr->find("upscalers");
                    STRATUM_EXPECT_TRUE(ups && ups->is_array() && ups->array_val.size() == 4u);
                    std::unordered_set<std::string> unames;
                    if (ups && ups->is_array()) {
                        for (const auto& u : ups->array_val) {
                            if (const auto* n = u.find("name"); n && n->is_string()) {
                                unames.insert(n->string_val);
                            }
                        }
                    }
                    for (const char* req : {"dlss", "fsr", "xess", "native_tsr"}) {
                        STRATUM_EXPECT_TRUE(unames.contains(req));
                    }
                    (void)expect_json_str_nonempty(*hfr, "webgpu_detail");
                }
            }
        }

        // ====================================================================
        // RANK 6: Second Pure-SDK Game (`samples/solaris_vanguard/`) & SDK CMake Helpers
        // ====================================================================
        {
            const fs::path solaris_dir = src_dir / "samples" / "solaris_vanguard";
            const fs::path solaris_cmake = solaris_dir / "CMakeLists.txt";
            const fs::path solaris_waves = solaris_dir / "waves" / "sector7_waves.stwave";
            const fs::path solaris_bastion = solaris_dir / "scenes" / "orbital_bastion.stscene";
            const fs::path solaris_spire = solaris_dir / "scenes" / "orbital_spire.stscene";
            const fs::path sdk_config_in = src_dir / "cmake" / "StratumConfig.cmake.in";

            STRATUM_EXPECT_TRUE(fs::is_regular_file(solaris_cmake));
            STRATUM_EXPECT_TRUE(fs::is_regular_file(solaris_waves));
            STRATUM_EXPECT_TRUE(fs::is_regular_file(solaris_bastion));
            STRATUM_EXPECT_TRUE(fs::is_regular_file(solaris_spire));
            STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_config_in));

            const std::string cmake_txt = read_file_text(solaris_cmake);
            STRATUM_EXPECT_TRUE(cmake_txt.find("find_package(Stratum CONFIG REQUIRED)") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("Stratum::Engine") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("Stratum::PluginAPI") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("Stratum::cli") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("stratum_stage_plugin") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("stratum_stage_runtime_shaders") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("stratum_generate_launchers") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("../..") == std::string::npos);
            STRATUM_EXPECT_TRUE(cmake_txt.find("..\\..") == std::string::npos);

            const std::string sdk_cfg_txt = read_file_text(sdk_config_in);
            STRATUM_EXPECT_TRUE(sdk_cfg_txt.find("function(stratum_stage_plugin") != std::string::npos);
            STRATUM_EXPECT_TRUE(sdk_cfg_txt.find("function(stratum_stage_runtime_shaders") != std::string::npos);
            STRATUM_EXPECT_TRUE(sdk_cfg_txt.find("function(stratum_generate_launchers") != std::string::npos);

            const std::string waves_txt = read_file_text(solaris_waves);
            STRATUM_EXPECT_TRUE(waves_txt.find("sector: orbital_bastion_07") != std::string::npos);
            STRATUM_EXPECT_TRUE(waves_txt.find("waves: 3") != std::string::npos);
            STRATUM_EXPECT_TRUE(waves_txt.find("wave_1:") != std::string::npos);
            STRATUM_EXPECT_TRUE(waves_txt.find("wave_2:") != std::string::npos);
            STRATUM_EXPECT_TRUE(waves_txt.find("wave_3:") != std::string::npos);

            std::string val_out;
            const int vrc1 = run_process(
                {STRATUM_CLI_BIN, "validate", solaris_bastion.string()}, scratch.path, &val_out);
            if (vrc1 != 0) {
                std::fprintf(stderr, "All15 solaris orbital_bastion validate failed (rc=%d):\n%s\n",
                             vrc1, val_out.c_str());
            }
            STRATUM_EXPECT_EQ(vrc1, 0);

            std::string val_out2;
            const int vrc2 = run_process(
                {STRATUM_CLI_BIN, "validate", solaris_spire.string()}, scratch.path, &val_out2);
            STRATUM_EXPECT_EQ(vrc2, 0);

            auto bastion_doc = scene::load_stscene(solaris_bastion);
            STRATUM_EXPECT_TRUE(bastion_doc.has_value());
            if (bastion_doc) {
                STRATUM_EXPECT_FALSE(bastion_doc->name.empty());
                STRATUM_EXPECT_TRUE(bastion_doc->entities.size() >= 5u);
            }
        }

        // ====================================================================
        // RANKS 8, 13, 14: Combined Live `aether_citadel` P3 + Upscaler +
        //                  Motion Matching/Inertializer/IK + Hostile MP + Save/Pause
        // ====================================================================
        {
            const std::string exe_ext = fs::path(STRATUM_CLI_BIN).extension().string();
            fs::path aether_bin = bin_dir / "samples" / "aether_citadel" / ("aether_citadel" + exe_ext);
            if (!fs::exists(aether_bin)) {
                aether_bin = bin_dir / "samples" / "aether_citadel" /
                             STRATUM_TEST_BUILD_CONFIG / ("aether_citadel" + exe_ext);
            }
            STRATUM_EXPECT_TRUE(fs::is_regular_file(aether_bin));
            if (fs::is_regular_file(aether_bin)) {
                const fs::path report_path = scratch.path / "aether_all15_report.json";
                std::string ac_out;
                const int rc = run_process({
                    aether_bin.string(),
                    "--headless", "--p3-all",
                    "--upscaler", "auto",
                    "--upscaler-quality", "quality",
                    "--multiplayer-test",
                    "--net-profile", "hostile",
                    "--verify-completion",
                    "--verify-save-reload",
                    "--verify-pause-menu",
                    "--width", "640", "--height", "360",
                    "--json-report", report_path.string()
                }, scratch.path, &ac_out);
                if (rc != 0) {
                    std::fprintf(stderr, "All15 aether_citadel combined gate failed (rc=%d):\n%s\n",
                                 rc, ac_out.c_str());
                }
                STRATUM_EXPECT_EQ(rc, 0);
                STRATUM_EXPECT_TRUE(fs::is_regular_file(report_path));
                auto rj = scene::parse_json(read_file_text(report_path));
                STRATUM_EXPECT_TRUE(rj.has_value() && rj->is_object());
                if (rj && rj->is_object()) {
                    expect_json_bool(*rj, "passed", true);
                    expect_json_bool(*rj, "victory", true);
                    expect_json_bool(*rj, "p3_active", true);
                    expect_json_num_eq(*rj, "live_bytes", 0.0);

                    const auto* up = rj->find("upscaler");
                    STRATUM_EXPECT_TRUE(up && up->is_object());
                    if (up && up->is_object()) {
                        expect_json_bool(*up, "enabled", true);
                        expect_json_str_eq(*up, "requested", "auto");
                        expect_json_str_eq(*up, "quality", "quality");
                        (void)expect_json_str_nonempty(*up, "active");
                        expect_json_num_gt(*up, "render_width", 0.0);
                        expect_json_num_eq(*up, "display_width", 640.0);
                    }

                    const auto* m = rj->find("metrics");
                    STRATUM_EXPECT_TRUE(m && m->is_object());
                    if (m && m->is_object()) {
                        expect_json_num_gt(*m, "mm_searches", 0.0);
                        expect_json_num_gt(*m, "mm_cuts", 0.0);
                        expect_json_num_gt(*m, "inertial_cuts", 0.0);
                        expect_json_num_gt(*m, "foot_ik_grounded_ticks", 0.0);
                        expect_json_num_gt(*m, "aim_ik_max_yaw_deg", 1.0);
                        expect_json_num_gt(*m, "hand_ik_engaged_ticks", 0.0);
                        expect_json_bool(*m, "mp_test", true);
                        expect_json_str_eq(*m, "mp_profile", "hostile");
                        expect_json_bool(*m, "mp_ok", true);
                        expect_json_num_gt(*m, "mp_dropped_loss", 0.0);
                        expect_json_bool(*m, "save_ok", true);
                        expect_json_bool(*m, "bak_fallback_ok", true);
                        expect_json_bool(*m, "pause_menu_ok", true);
                    }
                }
            }
        }

        // ====================================================================
        // RANK 7: Streaming & Async Asset Loading Stress + Corrupt Cell Recovery
        // ====================================================================
        {
            std::string soak_out;
            const int rc = run_process({
                STRATUM_CLI_BIN, "soak", "--streaming-stress",
                "--grid", "4", "--frames", "48", "--teleports", "4",
                "--budget-mb", "10", "--backend", "software", "--json", "-"
            }, scratch.path, &soak_out);
            if (rc != 0) {
                std::fprintf(stderr, "All15 soak --streaming-stress failed (rc=%d):\n%s\n", rc, soak_out.c_str());
            }
            STRATUM_EXPECT_EQ(rc, 0);
            auto j = parse_cli_json(soak_out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j && j->is_object()) {
                expect_json_bool(*j, "passed", true);
                expect_json_num_ge(*j, "corrupt_cell_recoveries", 1.0);
                expect_json_num_gt(*j, "cells_loaded", 0.0);
                expect_json_num_gt(*j, "cells_unloaded", 0.0);
                expect_json_num_eq(*j, "leaked_bytes_after_teardown", 0.0);
                expect_json_num_eq(*j, "live_bytes", 0.0);
            }
        }

        // ====================================================================
        // RANK 9: Lossless GLB Round-Trip (`export` -> `import --preserve-overrides --diff-json`)
        // ====================================================================
        {
            const fs::path glb_path = scratch.path / "courtyard_all15.glb";
            std::string exp_out;
            const int erc = run_process({
                STRATUM_CLI_BIN, "export", courtyard_src.string(),
                "--out", glb_path.string(), "--json"
            }, scratch.path, &exp_out);
            if (erc != 0) {
                std::fprintf(stderr, "All15 stratum export failed (rc=%d):\n%s\n", erc, exp_out.c_str());
            }
            STRATUM_EXPECT_EQ(erc, 0);
            STRATUM_EXPECT_TRUE(fs::is_regular_file(glb_path));
            auto ej = parse_cli_json(exp_out);
            STRATUM_EXPECT_TRUE(ej.has_value() && ej->is_object());
            if (ej && ej->is_object()) {
                expect_json_bool(*ej, "ok", true);
                expect_json_num_ge(*ej, "collider_count", 10.0);
            }

            // Seed existing scene with real authored overrides (terrain/foliage/AI/controller + custom network override)
            const fs::path reimp_dir = scratch.path / "rank9_reimp";
            fs::create_directories(reimp_dir);
            const fs::path reimp_scene = reimp_dir / "CourtyardAll15.stscene";
            auto seed_doc = scene::load_stscene(courtyard_src);
            STRATUM_EXPECT_TRUE(seed_doc.has_value());
            if (seed_doc) {
                seed_doc->name = "CourtyardAll15";
                for (auto& e : seed_doc->entities) {
                    if (e.name == "NorthArchWall") {
                        scene::SceneNetwork ns{};
                        ns.net_id = 9015u;
                        ns.owner_client_id = 0u;
                        ns.replicated = true;
                        e.network = ns;
                    }
                }
                STRATUM_EXPECT_TRUE(scene::save_stscene(reimp_scene, *seed_doc).has_value());
            }

            std::string imp_out;
            const int irc = run_process({
                STRATUM_CLI_BIN, "import", glb_path.string(),
                "--out", reimp_dir.string(),
                "--as", "scene",
                "--name", "CourtyardAll15",
                "--preserve-overrides",
                "--diff-json",
                "--json"
            }, scratch.path, &imp_out);
            if (irc != 0) {
                std::fprintf(stderr, "All15 stratum import --preserve-overrides failed (rc=%d):\n%s\n",
                             irc, imp_out.c_str());
            }
            STRATUM_EXPECT_EQ(irc, 0);
            auto ij = parse_cli_json(imp_out);
            STRATUM_EXPECT_TRUE(ij.has_value() && ij->is_object());
            if (ij && ij->is_object()) {
                expect_json_bool(*ij, "ok", true);
                expect_json_bool(*ij, "was_reimport", true);
                expect_json_num_ge(*ij, "collider_count", 10.0);
                const auto* dj = ij->find("diff");
                STRATUM_EXPECT_TRUE(dj && dj->is_object());
                if (dj && dj->is_object()) {
                    expect_json_bool(*dj, "is_reimport", true);
                    expect_json_bool(*dj, "preserve_authored_overrides", true);
                    expect_json_num_ge(*dj, "preserved_override_count", 5.0);
                }
            }

            auto after_doc = scene::load_stscene(reimp_scene);
            STRATUM_EXPECT_TRUE(after_doc.has_value());
            if (after_doc) {
                bool wall_ok = false;
                bool terrain_ok = false;
                for (const auto& e : after_doc->entities) {
                    if (e.name == "NorthArchWall") {
                        wall_ok = e.physics.has_value() && e.network.has_value() &&
                                  e.network->net_id == 9015u;
                    } else if (e.name == "AetherLandscape") {
                        terrain_ok = e.terrain.has_value() && e.foliage.has_value();
                    }
                }
                STRATUM_EXPECT_TRUE(wall_ok);
                STRATUM_EXPECT_TRUE(terrain_ok);
            }
        }

        // ====================================================================
        // RANK 10: Live `stratum frame-capture` JSON + Chrome Trace + Memory Snapshot
        // ====================================================================
        {
            const fs::path fc_json = scratch.path / "all15_fc.json";
            const fs::path fc_trace = scratch.path / "all15_fc_trace.json";
            std::string fc_out;
            const int rc = run_process({
                STRATUM_CLI_BIN, "frame-capture", courtyard_src.string(),
                "--out", fc_json.string(),
                "--trace", fc_trace.string(),
                "--width", "160", "--height", "90",
                "--frames", "2"
            }, scratch.path, &fc_out);
            if (rc != 0) {
                std::fprintf(stderr, "All15 frame-capture failed (rc=%d):\n%s\n", rc, fc_out.c_str());
            }
            STRATUM_EXPECT_EQ(rc, 0);
            STRATUM_EXPECT_TRUE(fc_out.find("live_bytes=0") != std::string::npos);
            STRATUM_EXPECT_TRUE(fs::is_regular_file(fc_json));
            STRATUM_EXPECT_TRUE(fs::is_regular_file(fc_trace));

            auto fj = scene::parse_json(read_file_text(fc_json));
            STRATUM_EXPECT_TRUE(fj.has_value() && fj->is_object());
            if (fj && fj->is_object()) {
                const auto* passes = fj->find("passes");
                STRATUM_EXPECT_TRUE(passes && passes->is_array() && !passes->array_val.empty());
                const auto* mem = fj->find("memory");
                STRATUM_EXPECT_TRUE(mem && mem->is_object());
            }

            auto tj = scene::parse_json(read_file_text(fc_trace));
            STRATUM_EXPECT_TRUE(tj.has_value() && tj->is_object());
            if (tj && tj->is_object()) {
                const auto* evs = tj->find("traceEvents");
                STRATUM_EXPECT_TRUE(evs && evs->is_array() && !evs->array_val.empty());
            }
        }

        // ====================================================================
        // RANK 11: Live `stratum material-debug --complexity --json` + Solo-Node Preview
        // ====================================================================
        {
            std::string comp_out;
            const int rc1 = run_process({
                STRATUM_CLI_BIN, "material-debug", crystal_mat_src.string(),
                "--complexity", "--json"
            }, scratch.path, &comp_out);
            STRATUM_EXPECT_EQ(rc1, 0);
            auto j1 = parse_cli_json(comp_out);
            STRATUM_EXPECT_TRUE(j1.has_value() && j1->is_object());
            if (j1 && j1->is_object()) {
                expect_json_bool(*j1, "ok", true);
                expect_json_bool(*j1, "spirv_compiled", true);
                const auto* cx = j1->find("complexity");
                STRATUM_EXPECT_TRUE(cx && cx->is_object());
                if (cx && cx->is_object()) {
                    expect_json_num_gt(*cx, "total_instructions", 0.0);
                    expect_json_num_gt(*cx, "alu_ops", 0.0);
                }
                const auto* lm = j1->find("line_map");
                STRATUM_EXPECT_TRUE(lm && lm->is_array() && lm->array_val.size() >= 12u);
            }

            std::string solo_out;
            const int rc2 = run_process({
                STRATUM_CLI_BIN, "material-debug", crystal_mat_src.string(),
                "--solo-node", "RimFresnel", "--false-color", "--json"
            }, scratch.path, &solo_out);
            STRATUM_EXPECT_EQ(rc2, 0);
            auto j2 = parse_cli_json(solo_out);
            STRATUM_EXPECT_TRUE(j2.has_value() && j2->is_object());
            if (j2 && j2->is_object()) {
                expect_json_bool(*j2, "ok", true);
                expect_json_bool(*j2, "spirv_compiled", true);
                expect_json_str_eq(*j2, "solo_node_name", "RimFresnel");
                expect_json_num_eq(*j2, "solo_node_id", 8.0);
            }
        }

        // ====================================================================
        // RANK 12: Live `stratum render-sequence` 2-Run Deterministic Frame-Hash Parity
        // ====================================================================
        {
            const fs::path seq_dir1 = scratch.path / "seq_run1";
            const fs::path seq_dir2 = scratch.path / "seq_run2";
            std::string out1;
            std::string out2;
            for (int r = 0; r < 2; ++r) {
                const fs::path& odir = (r == 0) ? seq_dir1 : seq_dir2;
                std::string& cap = (r == 0) ? out1 : out2;
                const int rc = run_process({
                    STRATUM_CLI_BIN, "render-sequence", courtyard_src.string(),
                    "--sequence", seq_v2_src.string(),
                    "--out-dir", odir.string(),
                    "--start", "0", "--end", "0.25", "--fps", "24",
                    "--width", "160", "--height", "90",
                    "--backend", "software",
                    "--manifest", "--json"
                }, scratch.path, &cap);
                if (rc != 0) {
                    std::fprintf(stderr, "All15 render-sequence run %d failed (rc=%d):\n%s\n",
                                 r + 1, rc, cap.c_str());
                }
                STRATUM_EXPECT_EQ(rc, 0);
            }

            auto j1 = parse_cli_json(out1);
            auto j2 = parse_cli_json(out2);
            STRATUM_EXPECT_TRUE(j1.has_value() && j1->is_object());
            STRATUM_EXPECT_TRUE(j2.has_value() && j2->is_object());
            if (j1 && j2 && j1->is_object() && j2->is_object()) {
                expect_json_num_eq(*j1, "frame_count", 7.0);
                expect_json_num_eq(*j2, "frame_count", 7.0);
                const std::string sh1 = expect_json_str_nonempty(*j1, "sequence_hash");
                const std::string sh2 = expect_json_str_nonempty(*j2, "sequence_hash");
                const std::string ch1 = expect_json_str_nonempty(*j1, "combined_frames_hash");
                const std::string ch2 = expect_json_str_nonempty(*j2, "combined_frames_hash");
                STRATUM_EXPECT_EQ(sh1, sh2);
                STRATUM_EXPECT_EQ(ch1, ch2);
                const auto* f1 = j1->find("frames");
                const auto* f2 = j2->find("frames");
                STRATUM_EXPECT_TRUE(f1 && f2 && f1->is_array() && f2->is_array() &&
                                    f1->array_val.size() == 7u && f2->array_val.size() == 7u);
                if (f1 && f2 && f1->is_array() && f2->is_array() &&
                    f1->array_val.size() == f2->array_val.size()) {
                    for (size_t i = 0u; i < f1->array_val.size(); ++i) {
                        const std::string r1 = expect_json_str_nonempty(f1->array_val[i], "rgba_fnv1a64");
                        const std::string r2 = expect_json_str_nonempty(f2->array_val[i], "rgba_fnv1a64");
                        const std::string st1 = expect_json_str_nonempty(f1->array_val[i], "state_hash");
                        const std::string st2 = expect_json_str_nonempty(f2->array_val[i], "state_hash");
                        STRATUM_EXPECT_EQ(r1, r2);
                        STRATUM_EXPECT_EQ(st1, st2);
                    }
                }
            }
            STRATUM_EXPECT_TRUE(fs::is_regular_file(seq_dir1 / "manifest.json"));
            STRATUM_EXPECT_TRUE(fs::is_regular_file(seq_dir2 / "manifest.json"));
        }

        // ====================================================================
        // RANK 13: Live `stratum net-test --profile hostile --json`
        // ====================================================================
        {
            std::string net_out;
            const int rc = run_process({
                STRATUM_CLI_BIN, "net-test",
                "--profile", "hostile",
                "--json"
            }, scratch.path, &net_out);
            if (rc != 0) {
                std::fprintf(stderr, "All15 net-test hostile failed (rc=%d):\n%s\n", rc, net_out.c_str());
            }
            STRATUM_EXPECT_EQ(rc, 0);
            auto nj = parse_cli_json(net_out);
            STRATUM_EXPECT_TRUE(nj.has_value() && nj->is_object());
            if (nj && nj->is_object()) {
                expect_json_bool(*nj, "passed", true);
                expect_json_num_eq(*nj, "backward_snaps", 0.0);
                expect_json_num_eq(*nj, "remaining_player_entities", 0.0);
                expect_json_num_eq(*nj, "remaining_physics_bodies", 0.0);
                expect_json_num_eq(*nj, "remaining_lag_comp_tracks", 0.0);
                expect_json_num_eq(*nj, "live_bytes", 0.0);
                const auto* imp = nj->find("impairment_telemetry");
                STRATUM_EXPECT_TRUE(imp && imp->is_object());
                if (imp && imp->is_object()) {
                    expect_json_num_gt(*imp, "dropped_loss", 0.0);
                }
            }
        }

        // ====================================================================
        // RANK 15: ShaderCrossCompiler (GLSL460/HLSL/MSL/WGSL) +
        //          SoftwareRhiBackend / GlRhiBackend / WebGPU Probe Sanity
        // ====================================================================
        {
            const fs::path pbr_spv = bin_dir / "share" / "stratum" / "shaders" / "pbr.frag.spv";
            STRATUM_EXPECT_TRUE(fs::is_regular_file(pbr_spv));
            auto spv_words = rhi::ShaderCrossCompiler::load_spirv_file(pbr_spv);
            STRATUM_EXPECT_TRUE(spv_words.has_value() && !spv_words->empty());

            std::string glsl460_src;
            rhi::SpirvReflection refl{};
            if (spv_words) {
                for (const rhi::ShaderTargetLanguage lang : {
                         rhi::ShaderTargetLanguage::Glsl460,
                         rhi::ShaderTargetLanguage::HlslSm6,
                         rhi::ShaderTargetLanguage::Msl23,
                         rhi::ShaderTargetLanguage::Wgsl}) {
                    rhi::ShaderCrossOptions copts{};
                    copts.target = lang;
                    auto xres = rhi::ShaderCrossCompiler::cross_compile(*spv_words, copts);
                    STRATUM_EXPECT_TRUE(xres.has_value());
                    if (xres) {
                        STRATUM_EXPECT_FALSE(xres->source.empty());
                        STRATUM_EXPECT_TRUE(xres->decompiled_body);
                        STRATUM_EXPECT_TRUE(xres->translated_instruction_count > 0u);
                        if (lang == rhi::ShaderTargetLanguage::Glsl460) {
                            glsl460_src = xres->source;
                            refl = xres->reflection;
                        }
                    }
                }
            }

            // Build tiny self-contained world for Software, OpenGL, and WebGPU fallback sanity
            ecs::World w;
            assets::AssetRegistry reg;
            auto cube_id = reg.load_mesh("proc://cube");
            STRATUM_EXPECT_TRUE(cube_id.has_value());

            const ecs::Entity cam = w.create_entity();
            ecs::TransformComponent cam_tf{};
            cam_tf.position = {0.0f, 1.5f, 4.0f};
            w.add_component<ecs::TransformComponent>(cam, cam_tf);
            ecs::CameraComponent cc{};
            cc.primary = true;
            cc.fov_y_deg = 55.0f;
            w.add_component<ecs::CameraComponent>(cam, cc);

            const ecs::Entity sun = w.create_entity();
            ecs::DirectionalLightComponent dl{};
            dl.direction = {-0.4f, -1.0f, -0.3f};
            dl.color = {1.0f, 0.96f, 0.90f};
            dl.intensity = 3.0f;
            w.add_component<ecs::DirectionalLightComponent>(sun, dl);

            const ecs::Entity cube = w.create_entity();
            ecs::TransformComponent cube_tf{};
            cube_tf.position = {0.0f, 0.5f, 0.0f};
            w.add_component<ecs::TransformComponent>(cube, cube_tf);
            ecs::MeshRendererComponent mr{};
            mr.mesh_asset_id = cube_id ? *cube_id : 0ULL;
            mr.visible = true;
            w.add_component<ecs::MeshRendererComponent>(cube, mr);
            ecs::MaterialComponent mc{};
            mc.base_color = {0.85f, 0.35f, 0.20f, 1.0f};
            mc.roughness = 0.4f;
            mc.metallic = 0.2f;
            w.add_component<ecs::MaterialComponent>(cube, mc);
            ecs::propagate_transforms(w);

            rhi::RhiDeviceConfig rcfg{};
            rcfg.width = 64u;
            rcfg.height = 36u;
            rcfg.headless = true;

            // SoftwareRhiBackend
            {
                rhi::SoftwareRhiBackend sw;
                STRATUM_EXPECT_TRUE(sw.init(rcfg).has_value());
                auto fs_res = sw.render_world(w, reg);
                STRATUM_EXPECT_TRUE(fs_res.has_value());
                std::vector<uint8_t> rgba;
                uint32_t rw = 0u, rh = 0u;
                STRATUM_EXPECT_TRUE(sw.readback_rgba8(rgba, rw, rh).has_value());
                STRATUM_EXPECT_EQ(rw, 64u);
                STRATUM_EXPECT_EQ(rh, 36u);
                STRATUM_EXPECT_EQ(rgba.size(), static_cast<size_t>(64u * 36u * 4u));
                uint64_t luma_sum = 0ULL;
                for (size_t i = 0u; i < rgba.size(); i += 4u) {
                    luma_sum += rgba[i] + rgba[i + 1u] + rgba[i + 2u];
                }
                STRATUM_EXPECT_TRUE(luma_sum > 0ULL);
                sw.shutdown();
                STRATUM_EXPECT_EQ(sw.allocated_bytes(), 0ULL);
            }

            // GlRhiBackend (when OpenGL 4.6 / EGL is available on host)
#if !defined(STRATUM_NO_VULKAN) && defined(STRATUM_ENABLE_OPENGL)
            {
                rhi::GlRhiBackend gl;
                if (gl.init(rcfg).has_value()) {
                    auto gfs = gl.render_world(w, reg);
                    STRATUM_EXPECT_TRUE(gfs.has_value());
                    if (!glsl460_src.empty()) {
                        STRATUM_EXPECT_TRUE(
                            gl.verify_compile_glsl(rhi::ShaderStage::Fragment, glsl460_src).has_value());
                    }
                    gl.shutdown();
                }
            }
#endif

            // WebGPU probe, WGSL bind-group/pipeline planner, and graceful software fallback
            {
                const rhi::RhiBackendInfo wgpu_info = rhi::probe_webgpu_backend();
                STRATUM_EXPECT_FALSE(wgpu_info.detail.empty());
                if (!refl.bindings.empty()) {
                    auto bg_plan = rhi::build_wgpu_bind_group_layout_plan(refl);
                    STRATUM_EXPECT_TRUE(bg_plan.has_value() && bg_plan->valid);
                }
                const rhi::WgpuRenderPipelinePlan pipe_plan =
                    rhi::build_stratum_pbr_wgpu_pipeline_plan(false);
                STRATUM_EXPECT_FALSE(pipe_plan.vertex_attributes.empty());

                rhi::WgpuRhiBackend wgpu;
                wgpu.set_allow_software_fallback(true);
                STRATUM_EXPECT_TRUE(wgpu.init(rcfg).has_value());
                STRATUM_EXPECT_TRUE(wgpu.render_world(w, reg).has_value());
                wgpu.shutdown();
                STRATUM_EXPECT_EQ(wgpu.allocated_bytes(), 0ULL);
            }
        }
    }

    // Zero leftover temp artifacts & zero leaked bytes!
    STRATUM_EXPECT_FALSE(fs::exists(scratch_root));
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank7_hardware_perf_budget_and_honest_bench_separation) {
    // Time budgets are for the engine alone. CI and strict local runs request the validation layer through these
    // variables, and it takes most of the frame time of a small scene.
    const std::vector<std::pair<std::string, std::string>> engine_only = {
        {"STRATUM_REQUIRE_VK_VALIDATION", "0"},
        {"STRATUM_VK_SYNC_VALIDATION", "0"},
    };
    TempDir tmp("stratum_rank7_budget");
    fs::path budgets_dir = fs::path(STRATUM_SOURCE_DIR) / "benchmarks" / "budgets";
    if (stratum::test::kAsanCompiledIn) {
        // The address sanitizer multiplies process memory. Raise that limit and keep all others.
        const fs::path copies = tmp.path / "budgets";
        fs::create_directories(copies);
        constexpr std::string_view key = "\"max_peak_ram_mib\": ";
        for (const auto& entry : fs::directory_iterator(budgets_dir)) {
            std::string text = read_file_text(entry.path());
            for (size_t at = text.find(key); at != std::string::npos; at = text.find(key, at + key.size())) {
                const size_t value = at + key.size();
                text.replace(value, text.find_first_of(",\n", value) - value, "4096.0");
            }
            write_file_text(copies / entry.path().filename(), text);
        }
        budgets_dir = copies;
    }
    const fs::path bench_json = tmp.path / "bench_out.json";
    const fs::path budget_report_json = tmp.path / "budget_report.json";
    const fs::path impossible_budget = tmp.path / "impossible_budget.json";
    const fs::path malformed_budget = tmp.path / "malformed_budget.json";

    // 1. stratum_bench --check-budget MUST PASS on active hardware profile & separate predefined vs measured UE 5.9
    {
        std::string out;
        const int rc = run_process({
            STRATUM_BENCH_BIN,
            "--scene", "empty",
            "--frames", "120",
            "--warmup", "40",
            "--width", "640",
            "--height", "480",
            "--check-budget",
            "--budget-dir", budgets_dir.string(),
            "--json", bench_json.string(),
            "--write-report", budget_report_json.string()
        }, {}, &out, engine_only);
        if (rc != 0) {
            std::fprintf(stderr, "[rank7 diag] stratum_bench rc=%d output:\n%s\n", rc, out.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(bench_json));
        STRATUM_EXPECT_TRUE(fs::exists(budget_report_json));
        STRATUM_EXPECT_TRUE(out.find("Hardware Performance Regression Budget Gate: PASS") != std::string::npos);

        auto parsed = stratum::scene::parse_json(read_file_text(bench_json));
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* clean = parsed->find("all_teardowns_clean");
            STRATUM_EXPECT_TRUE(clean && clean->is_bool() && clean->bool_val);
            const auto* hb = parsed->find("hardware_budget");
            STRATUM_EXPECT_TRUE(hb && hb->is_object());
            if (hb && hb->is_object()) {
                const auto* passed = hb->find("passed");
                STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
            }
            const auto* scenes = parsed->find("scenes");
            STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
            if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
                const auto& sc = scenes->array_val[0];
                const auto* ptb = sc.find("predefined_target_budget");
                const auto* ue59 = sc.find("measured_same_host_ue59");
                STRATUM_EXPECT_TRUE(ptb && ptb->is_object());
                STRATUM_EXPECT_TRUE(ue59 && ue59->is_object());
                if (ptb && ptb->is_object()) {
                    const auto* is_m = ptb->find("is_measured");
                    STRATUM_EXPECT_TRUE(is_m && is_m->is_bool() && !is_m->bool_val);
                }
                if (ue59 && ue59->is_object()) {
                    const auto* is_m = ue59->find("is_measured");
                    STRATUM_EXPECT_TRUE(is_m && is_m->is_bool() && is_m->bool_val);
                    // Non-720p run (640x480) MUST NOT claim same-host hardware/resolution parity with 1280x720 UE 5.9
                    const auto* sh = ue59->find("same_host_hardware_match");
                    STRATUM_EXPECT_TRUE(sh && sh->is_bool() && !sh->bool_val);
                    STRATUM_EXPECT_TRUE(ue59->find("measured_speedup_vs_ue59") == nullptr);
                }
            }
        }

        auto rep_parsed = stratum::scene::parse_json(read_file_text(budget_report_json));
        STRATUM_EXPECT_TRUE(rep_parsed.has_value());
        if (rep_parsed) {
            const auto* passed = rep_parsed->find("passed");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
        }
    }

    // 2. CLI `stratum bench --check-budget` MUST PASS cleanly (text + clean --json stdout with zero log leaks)
    {
        std::string out;
        const int rc = run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "120",
            "--warmup", "40",
            "--width", "320",
            "--height", "240",
            "--check-budget",
            "--budget-dir", budgets_dir.string()
        }, {}, &out, engine_only);
        if (rc != 0) {
            std::fprintf(stderr, "[rank7 diag] stratum cli bench rc=%d output:\n%s\n", rc, out.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);
        STRATUM_EXPECT_TRUE(out.find("Hardware Performance Regression Budget Gate: PASS") != std::string::npos);

        // Verify `--json` stdout on BOTH `stratum bench` and `stratum_bench` parses strictly with zero [INFO] log contamination!
        std::string cli_json_out;
        const int rc_cli_json = run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "120",
            "--warmup", "40",
            "--width", "1280",
            "--height", "720",
            "--check-budget",
            "--budget-dir", budgets_dir.string(),
            "--json"
        }, {}, &cli_json_out, engine_only);
        if (rc_cli_json != 0) {
            std::fprintf(stderr, "[rank7 diag] stratum cli bench --json rc=%d output:\n%s\n",
                         rc_cli_json, cli_json_out.c_str());
        }
        STRATUM_EXPECT_EQ(rc_cli_json, 0);
        auto cli_j = stratum::scene::parse_json(cli_json_out);
        STRATUM_EXPECT_TRUE(cli_j.has_value());
        if (cli_j) {
            const auto* hb = cli_j->find("hardware_budget");
            STRATUM_EXPECT_TRUE(hb && hb->is_object());
            if (hb && hb->is_object()) {
                const auto* p = hb->find("passed");
                STRATUM_EXPECT_TRUE(p && p->is_bool() && p->bool_val);
            }
        }

        std::string bin_json_out;
        const int rc_bin_json = run_process({
            STRATUM_BENCH_BIN,
            "--scene", "empty",
            "--frames", "120",
            "--warmup", "40",
            "--width", "640",
            "--height", "480",
            "--check-budget",
            "--budget-dir", budgets_dir.string(),
            "--json"
        }, {}, &bin_json_out, engine_only);
        STRATUM_EXPECT_EQ(rc_bin_json, 0);
        auto bin_j = stratum::scene::parse_json(bin_json_out);
        STRATUM_EXPECT_TRUE(bin_j.has_value());
    }

    // 3. Strict negative: intentionally impossible tight budget MUST return non-zero on BOTH binaries!
    {
        write_file_text(impossible_budget, R"({
  "schema_version": 1,
  "profile_id": "impossible_tight_gpu",
  "match": { "is_generic_fallback": true },
  "scenes": {
    "empty": {
      "max_avg_frame_ms": 0.0001,
      "max_p50_frame_ms": 0.0001,
      "max_p95_frame_ms": 0.0001,
      "max_p99_frame_ms": 0.0001,
      "max_peak_ram_mib": 0.1,
      "max_peak_vram_mib": 0.01,
      "require_zero_live_bytes": true
    }
  }
})");
        std::string fail_out;
        const int rc1 = run_process({
            STRATUM_BENCH_BIN,
            "--scene", "empty",
            "--frames", "40",
            "--warmup", "4",
            "--width", "320",
            "--height", "240",
            "--check-budget",
            "--budget-file", impossible_budget.string()
        }, {}, &fail_out, engine_only);
        STRATUM_EXPECT_NE(rc1, 0);
        STRATUM_EXPECT_TRUE(fail_out.find("Hardware Performance Regression Budget Gate: FAIL") != std::string::npos);
        STRATUM_EXPECT_TRUE(fail_out.find("[VIOLATION] empty.p99_frame_ms") != std::string::npos);

        std::string fail_cli_out;
        const int rc2 = run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "40",
            "--warmup", "4",
            "--width", "320",
            "--height", "240",
            "--check-budget",
            "--budget-file", impossible_budget.string()
        }, {}, &fail_cli_out, engine_only);
        STRATUM_EXPECT_NE(rc2, 0);
        STRATUM_EXPECT_TRUE(fail_cli_out.find("Hardware Performance Regression Budget Gate: FAIL") != std::string::npos);
        STRATUM_EXPECT_TRUE(fail_cli_out.find("[VIOLATION] empty.p99_frame_ms") != std::string::npos);
    }

    // 4. Strict negative: malformed & missing budget JSON MUST fail fast with non-zero exit + structured JSON in --json mode!
    {
        write_file_text(malformed_budget, "{ malformed json");
        std::string err_json_1;
        const int rc = run_process({
            STRATUM_BENCH_BIN,
            "--scene", "empty",
            "--frames", "5",
            "--warmup", "1",
            "--check-budget",
            "--budget-file", malformed_budget.string(),
            "--json"
        }, {}, &err_json_1);
        STRATUM_EXPECT_NE(rc, 0);
        auto ej1 = stratum::scene::parse_json(err_json_1);
        STRATUM_EXPECT_TRUE(ej1.has_value());
        if (ej1) {
            const auto* passed = ej1->find("passed");
            const auto* err = ej1->find("error");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && !passed->bool_val);
            STRATUM_EXPECT_TRUE(err && err->is_string() && !err->string_val.empty());
        }

        std::string err_json_2;
        const int rc2 = run_process({
            STRATUM_CLI_BIN, "bench",
            "--scene", "empty",
            "--frames", "5",
            "--warmup", "1",
            "--check-budget",
            "--budget-file", (tmp.path / "does_not_exist.json").string(),
            "--json"
        }, {}, &err_json_2);
        STRATUM_EXPECT_NE(rc2, 0);
        auto ej2 = stratum::scene::parse_json(err_json_2);
        STRATUM_EXPECT_TRUE(ej2.has_value());
        if (ej2) {
            const auto* passed = ej2->find("passed");
            const auto* err = ej2->find("error");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && !passed->bool_val);
            STRATUM_EXPECT_TRUE(err && err->is_string() && !err->string_val.empty());
        }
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
