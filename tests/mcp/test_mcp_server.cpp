#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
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
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace stratum;
using stratum::scene::JsonValue;

namespace {

namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* prefix) {
        static uint64_t counter = 0;
        path = fs::temp_directory_path() /
               (std::string("stratum_") + prefix + "_" +
                std::to_string(stratum::core::os_pid()) + "_" +
                std::to_string(++counter));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text_file(const fs::path& p, std::string_view s) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_minimal_glb(const fs::path& out_path) {
    std::vector<uint8_t> bin;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bin.insert(bin.end(), b, b + n);
    };
    const float pos[9] = {-0.6f, 0.0f, 0.0f,  0.6f, 0.0f, 0.0f,  0.0f, 1.4f, 0.0f};
    const float nrm[9] = {0.0f, 0.0f, 1.0f,   0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f};
    const float uv[6]  = {0.0f, 0.0f,         1.0f, 0.0f,        0.5f, 1.0f};
    const uint16_t idx[3] = {0, 1, 2};
    push_bytes(pos, sizeof(pos));
    push_bytes(nrm, sizeof(nrm));
    push_bytes(uv, sizeof(uv));
    push_bytes(idx, sizeof(idx));
    while (bin.size() % 4u != 0u) bin.push_back(0u);

    std::string json =
        "{\"asset\":{\"version\":\"2.0\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":[{\"name\":\"Tower\",\"mesh\":0}],"
        "\"meshes\":[{\"name\":\"TowerMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},\"indices\":3,\"material\":0}]}],"
        "\"materials\":[{\"name\":\"TowerMat\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.95,0.55,0.15,1.0],\"metallicFactor\":0.15,\"roughnessFactor\":0.45}}],"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
        "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":72,\"byteLength\":24},"
        "{\"buffer\":0,\"byteOffset\":96,\"byteLength\":6}],"
        "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[-0.6,0,0],\"max\":[0.6,1.4,0]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},"
        "{\"bufferView\":3,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}]}";
    while (json.size() % 4u != 0u) json.push_back(' ');

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> glb;
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        glb.insert(glb.end(), b, b + 4);
    };
    push_u32(0x46546C67u);
    push_u32(2u);
    push_u32(total_len);
    push_u32(static_cast<uint32_t>(json.size()));
    push_u32(0x4E4F534Au);
    glb.insert(glb.end(), json.begin(), json.end());
    push_u32(static_cast<uint32_t>(bin.size()));
    push_u32(0x004E4942u);
    glb.insert(glb.end(), bin.begin(), bin.end());

    if (out_path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
}

#ifdef _WIN32
std::string build_win32_cmdline(const std::vector<std::string>& args) {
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
    return cmdline;
}
#endif

int run_process_capture(const std::vector<std::string>& args,
                        std::string* out_stdout = nullptr,
                        std::string* out_stderr = nullptr) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE out_r = nullptr, out_w = nullptr;
    HANDLE err_r = nullptr, err_w = nullptr;
    if (!::CreatePipe(&out_r, &out_w, &sa, 0) || !::CreatePipe(&err_r, &err_w, &sa, 0)) {
        if (out_r) ::CloseHandle(out_r);
        if (out_w) ::CloseHandle(out_w);
        if (err_r) ::CloseHandle(err_r);
        if (err_w) ::CloseHandle(err_w);
        return -1;
    }
    ::SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    ::SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = out_w;
    si.hStdError = err_w;

    PROCESS_INFORMATION pi{};
    std::string cmdline = build_win32_cmdline(args);
    const BOOL ok = ::CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0,
                                     nullptr, nullptr, &si, &pi);
    ::CloseHandle(out_w);
    ::CloseHandle(err_w);
    if (!ok) {
        ::CloseHandle(out_r);
        ::CloseHandle(err_r);
        return -1;
    }

    auto drain = [](HANDLE h, std::string* dst) {
        char buf[4096];
        DWORD n = 0;
        while (::ReadFile(h, buf, sizeof(buf), &n, nullptr) && n > 0) {
            if (dst) dst->append(buf, static_cast<size_t>(n));
        }
        ::CloseHandle(h);
    };
    std::thread out_t(drain, out_r, out_stdout);
    std::thread err_t(drain, err_r, out_stderr);
    out_t.join();
    err_t.join();

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) return -1;

    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        std::vector<char*> argv;
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    auto drain = [](int fd, std::string* dst) {
        char buf[4096];
        ssize_t n = 0;
        while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
            if (dst) dst->append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
    };
    drain(out_pipe[0], out_stdout);
    drain(err_pipe[0], out_stderr);

    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

// Persistent interactive stdio pipe client for `stratum mcp`
class McpPipeClient {
public:
    ~McpPipeClient() { close_and_wait(); }

    bool start(const std::vector<std::string>& args) {
#ifdef _WIN32
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;

        HANDLE in_r = nullptr, in_w = nullptr;
        HANDLE out_r = nullptr, out_w = nullptr;
        HANDLE err_r = nullptr, err_w = nullptr;
        if (!::CreatePipe(&in_r, &in_w, &sa, 0) ||
            !::CreatePipe(&out_r, &out_w, &sa, 0) ||
            !::CreatePipe(&err_r, &err_w, &sa, 0)) {
            if (in_r) ::CloseHandle(in_r); if (in_w) ::CloseHandle(in_w);
            if (out_r) ::CloseHandle(out_r); if (out_w) ::CloseHandle(out_w);
            if (err_r) ::CloseHandle(err_r); if (err_w) ::CloseHandle(err_w);
            return false;
        }
        ::SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        ::SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
        ::SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = in_r;
        si.hStdOutput = out_w;
        si.hStdError = err_w;

        PROCESS_INFORMATION pi{};
        std::string cmdline = build_win32_cmdline(args);
        const BOOL ok = ::CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0,
                                         nullptr, nullptr, &si, &pi);
        ::CloseHandle(in_r);
        ::CloseHandle(out_w);
        ::CloseHandle(err_w);
        if (!ok) {
            ::CloseHandle(in_w);
            ::CloseHandle(out_r);
            ::CloseHandle(err_r);
            return false;
        }
        ::CloseHandle(pi.hThread);
        proc_ = pi.hProcess;
        stdin_h_ = in_w;
        stdout_h_ = out_r;
        stderr_h_ = err_r;
        return true;
#else
        int in_p[2]{-1, -1};
        int out_p[2]{-1, -1};
        int err_p[2]{-1, -1};
        if (::pipe(in_p) != 0 || ::pipe(out_p) != 0 || ::pipe(err_p) != 0) return false;

        pid_ = ::fork();
        if (pid_ == 0) {
            ::dup2(in_p[0], STDIN_FILENO);
            ::dup2(out_p[1], STDOUT_FILENO);
            ::dup2(err_p[1], STDERR_FILENO);
            ::close(in_p[0]); ::close(in_p[1]);
            ::close(out_p[0]); ::close(out_p[1]);
            ::close(err_p[0]); ::close(err_p[1]);
            std::vector<char*> argv;
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            ::execv(argv[0], argv.data());
            ::_exit(127);
        }
        ::close(in_p[0]);
        ::close(out_p[1]);
        ::close(err_p[1]);
        stdin_fd_ = in_p[1];
        stdout_fd_ = out_p[0];
        stderr_fd_ = err_p[0];
        return pid_ > 0;
#endif
    }

    bool write_all(std::string_view data) {
        size_t sent = 0;
        while (sent < data.size()) {
#ifdef _WIN32
            DWORD n = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(data.size() - sent, 65536u));
            if (!::WriteFile(stdin_h_, data.data() + sent, chunk, &n, nullptr) || n == 0) return false;
            sent += static_cast<size_t>(n);
#else
            const ssize_t n = ::write(stdin_fd_, data.data() + sent, data.size() - sent);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
#endif
        }
        return true;
    }

    bool read_line(std::string& out_line) {
        out_line.clear();
        char ch = 0;
        while (true) {
#ifdef _WIN32
            DWORD n = 0;
            if (!::ReadFile(stdout_h_, &ch, 1, &n, nullptr) || n == 0) return !out_line.empty();
#else
            const ssize_t n = ::read(stdout_fd_, &ch, 1);
            if (n <= 0) return !out_line.empty();
#endif
            if (ch == '\n') return true;
            if (ch != '\r') out_line.push_back(ch);
        }
    }

    bool read_exact(size_t count, std::string& out) {
        out.resize(count);
        size_t got = 0;
        while (got < count) {
#ifdef _WIN32
            DWORD n = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(count - got, 65536u));
            if (!::ReadFile(stdout_h_, out.data() + got, chunk, &n, nullptr) || n == 0) return false;
            got += static_cast<size_t>(n);
#else
            const ssize_t n = ::read(stdout_fd_, out.data() + got, count - got);
            if (n <= 0) return false;
            got += static_cast<size_t>(n);
#endif
        }
        return true;
    }

    // Send & receive using NDJSON framing
    JsonValue rpc_ndjson(int id, std::string_view method, JsonValue params = JsonValue::make_object()) {
        JsonValue req = JsonValue::make_object();
        req.set("jsonrpc", "2.0");
        req.set("id", id);
        req.set("method", method);
        req.set("params", std::move(params));
        const std::string line = scene::dump_json(req, 0) + "\n";
        STRATUM_EXPECT_TRUE(write_all(line));

        std::string resp_line;
        STRATUM_EXPECT_TRUE(read_line(resp_line));
        auto parsed = scene::parse_json(resp_line);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        return parsed ? *parsed : JsonValue{};
    }

    // Send notification (must NOT produce any stdout bytes!)
    void notify_ndjson(std::string_view method) {
        JsonValue req = JsonValue::make_object();
        req.set("jsonrpc", "2.0");
        req.set("method", method);
        const std::string line = scene::dump_json(req, 0) + "\n";
        STRATUM_EXPECT_TRUE(write_all(line));
    }

    // Send & receive using LSP-style Content-Length framing
    JsonValue rpc_content_length(int id, std::string_view method, JsonValue params = JsonValue::make_object()) {
        JsonValue req = JsonValue::make_object();
        req.set("jsonrpc", "2.0");
        req.set("id", id);
        req.set("method", method);
        req.set("params", std::move(params));
        const std::string body = scene::dump_json(req, 0);
        const std::string frame = "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        STRATUM_EXPECT_TRUE(write_all(frame));

        std::string hdr;
        STRATUM_EXPECT_TRUE(read_line(hdr));
        STRATUM_EXPECT_TRUE(hdr.starts_with("Content-Length: "));
        const size_t len = static_cast<size_t>(std::stoull(hdr.substr(16)));
        std::string blank;
        STRATUM_EXPECT_TRUE(read_line(blank));
        STRATUM_EXPECT_TRUE(blank.empty());

        std::string resp_body;
        STRATUM_EXPECT_TRUE(read_exact(len, resp_body));
        auto parsed = scene::parse_json(resp_body);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        return parsed ? *parsed : JsonValue{};
    }

    JsonValue call_tool(int id, std::string_view name, JsonValue arguments, bool expect_ok = true, bool use_cl = false) {
        JsonValue p = JsonValue::make_object();
        p.set("name", name);
        p.set("arguments", std::move(arguments));
        JsonValue resp = use_cl ? rpc_content_length(id, "tools/call", std::move(p))
                                : rpc_ndjson(id, "tools/call", std::move(p));
        STRATUM_EXPECT_TRUE(resp.find("result") != nullptr);
        const auto* res = resp.find("result");
        if (!res) return JsonValue{};
        const bool is_err = res->find("isError") && res->find("isError")->bool_val;
        if (expect_ok) {
            // Callers read the result right away, so stop the test here with the tool's own message
            if (is_err) throw std::runtime_error(std::string(name) + " failed: " + scene::dump_json(*res, 0));
        } else {
            STRATUM_EXPECT_TRUE(is_err);
        }
        const auto* sc = res->find("structuredContent");
        return sc ? *sc : JsonValue{};
    }

    int close_and_wait(std::string* out_stderr = nullptr) {
#ifdef _WIN32
        if (!proc_) return exit_code_;
        if (stdin_h_) { ::CloseHandle(stdin_h_); stdin_h_ = nullptr; }
        if (stdout_h_) {
            char leftover[64];
            DWORD rem = 0;
            const BOOL ok = ::ReadFile(stdout_h_, leftover, sizeof(leftover), &rem, nullptr);
            STRATUM_EXPECT_TRUE(!ok || rem == 0);
            ::CloseHandle(stdout_h_);
            stdout_h_ = nullptr;
        }
        if (stderr_h_) {
            char buf[4096];
            DWORD n = 0;
            while (::ReadFile(stderr_h_, buf, sizeof(buf), &n, nullptr) && n > 0) {
                if (out_stderr) out_stderr->append(buf, static_cast<size_t>(n));
            }
            ::CloseHandle(stderr_h_);
            stderr_h_ = nullptr;
        }
        ::WaitForSingleObject(proc_, INFINITE);
        DWORD code = 1;
        ::GetExitCodeProcess(proc_, &code);
        ::CloseHandle(proc_);
        proc_ = nullptr;
        exit_code_ = static_cast<int>(code);
        return exit_code_;
#else
        if (pid_ <= 0) return exit_code_;
        if (stdin_fd_ >= 0) { ::close(stdin_fd_); stdin_fd_ = -1; }
        // Confirm ZERO stray bytes remain on stdout!
        if (stdout_fd_ >= 0) {
            char leftover[64];
            const ssize_t rem = ::read(stdout_fd_, leftover, sizeof(leftover));
            STRATUM_EXPECT_EQ(rem, 0);
            ::close(stdout_fd_);
            stdout_fd_ = -1;
        }
        if (stderr_fd_ >= 0) {
            char buf[4096];
            ssize_t n = 0;
            while ((n = ::read(stderr_fd_, buf, sizeof(buf))) > 0) {
                if (out_stderr) out_stderr->append(buf, static_cast<size_t>(n));
            }
            ::close(stderr_fd_);
            stderr_fd_ = -1;
        }
        int status = 0;
        ::waitpid(pid_, &status, 0);
        pid_ = -1;
        exit_code_ = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        return exit_code_;
#endif
    }

private:
#ifdef _WIN32
    HANDLE proc_ = nullptr;
    HANDLE stdin_h_ = nullptr;
    HANDLE stdout_h_ = nullptr;
    HANDLE stderr_h_ = nullptr;
#else
    pid_t pid_ = -1;
    int stdin_fd_ = -1;
    int stdout_fd_ = -1;
    int stderr_fd_ = -1;
#endif
    int exit_code_ = -1;
};

JsonValue parse_ok(std::string_view s) {
    auto r = scene::parse_json(s);
    STRATUM_EXPECT_TRUE(r.has_value());
    return r ? *r : JsonValue{};
}

} // namespace

STRATUM_TEST(subprocess_mcp_server_all_14_tools_ranks_1_through_10_e2e) {
    TempDir tmp("mcp_subproc_e2e");
    const fs::path proj_dir = tmp.path / "project";
    const fs::path glb_path = proj_dir / "raw" / "tower.glb";
    const fs::path scene_path = proj_dir / "scenes" / "arena.stscene";
    const fs::path replay_path = tmp.path / "mcp_run.streplay";
    const fs::path ppm_cam = tmp.path / "capture_cam.ppm";
    const fs::path ppm_cam_repeat = tmp.path / "capture_cam_repeat.ppm";
    const fs::path ppm_custom = tmp.path / "capture_custom.ppm";
    const fs::path dist_dir = tmp.path / "dist_out";
    const fs::path moved_dist = tmp.path / "moved_bundle";

    write_minimal_glb(glb_path);
    write_text_file(scene_path, R"stscene(
scene "Rank10Arena" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3.2, 9.5], look_at: [0, 0.8, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.5 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [24, 1, 24]
    mesh: "proc://cube"
    material: { albedo: [0.35, 0.42, 0.48], roughness: 0.65, metallic: 0.1 }
    physics: { body: static, shape: box, half_extents: [12, 0.5, 12] }
  }
}
)stscene");

    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start({
            STRATUM_CLI_BIN, "mcp",
            "--project", proj_dir.string(),
            "--scene", scene_path.string(),
            "--headless"
        }));

        // 1. Initialize (Content-Length framing!) + notifications/initialized (NDJSON, 0 stdout!)
        auto init_r = client.rpc_content_length(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        STRATUM_EXPECT_EQ(init_r.find("result")->find("serverInfo")->find("name")->string_val, std::string("stratum-mcp"));
        client.notify_ndjson("notifications/initialized");

        // 2. tools/list -> assert all 43 tools exist!
        auto list_r = client.rpc_ndjson(id++, "tools/list");
        const auto* tools = list_r.find("result")->find("tools");
        STRATUM_EXPECT_TRUE(tools && tools->array_val.size() == 43u);

        // 3. Tool #5: asset.import synthetic .glb (Rank 8) -> .stprefab
        JsonValue imp_args = JsonValue::make_object();
        imp_args.set("path", glb_path.string());
        imp_args.set("out_dir", (proj_dir / "assets" / "tower").string());
        imp_args.set("target", "prefab");
        imp_args.set("name", "Tower");
        auto imp_res = client.call_tool(id++, "asset.import", std::move(imp_args));
        STRATUM_EXPECT_FALSE(imp_res.find("output_uuid")->string_val.empty());

        // 4. Tool #2: scene.patch — invalid batch MUST roll back atomically!
        auto bad_p = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "ops": [
                {"op": "add", "name": "TempOk", "mesh": "proc://cube"},
                {"op": "add", "name": "TempBad", "mesh": "nonexistent_asset_404.obj"}
            ]
        })"), false);
        STRATUM_EXPECT_FALSE(bad_p.find("ok")->bool_val);

        // Valid atomic scene.patch: prefab instance + CharacterController + dynamic Ball + Trigger + HUD! (Ranks 2/6/7/9)
        auto good_p = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "label": "BuildArenaAndHud",
            "save": true,
            "ops": [
                {"op": "add_prefab_instance", "name": "TowerInst", "prefab_uri": "../assets/tower/Tower.stprefab", "pos": [2.8, 0.0, -1.0]},
                {"op": "add", "name": "Player", "pos": [-1.5, 1.2, 0.0], "mesh": "proc://cube",
                 "material": {"albedo": [0.2, 0.75, 0.95, 1.0], "roughness": 0.35},
                 "character_controller": {"radius": 0.35, "half_height": 0.55, "max_slope_deg": 45, "step_height": 0.35}},
                {"op": "add", "name": "Ball", "pos": [-3.5, 1.6, 0.0], "mesh": "proc://sphere",
                 "material": {"albedo": [0.95, 0.3, 0.25, 1.0], "roughness": 0.3},
                 "physics": {"body": "dynamic", "mass": 1.0, "linear_damping": 0.0, "shape": "sphere", "radius": 0.5}},
                {"op": "add", "name": "FinishZone", "pos": [0.5, 1.0, 0.0], "mesh": "proc://cube",
                 "physics": {"body": "static", "shape": "box", "half_extents": [0.8, 1.0, 1.0], "is_trigger": true}},
                {"op": "add_ui", "kind": "panel", "name": "HudPanel", "pos": [14, 14], "size": [240, 82], "color": [0.08, 0.12, 0.20, 0.92]},
                {"op": "add_ui", "kind": "label", "name": "HudLabel", "parent": "HudPanel", "pos": [12, 10], "text": "RANK 10 MCP HUD", "font_size": 16, "color": [1.0, 0.9, 0.3, 1.0]},
                {"op": "add_ui", "kind": "progress_bar", "name": "HudHp", "parent": "HudPanel", "pos": [12, 42], "size": [210, 22], "value": 0.8, "color": [0.2, 0.85, 0.35, 1.0], "text": "80%"}
            ]
        })"));
        STRATUM_EXPECT_TRUE(good_p.find("applied")->bool_val);

        // 5. Tool #1: scene.query + Tool #4: scene.rollback (create checkpoint)
        auto q_res = client.call_tool(id++, "scene.query", parse_ok(R"({})"));
        STRATUM_EXPECT_EQ(q_res.find("entity_count")->number_val, 4.0);
        STRATUM_EXPECT_EQ(q_res.find("prefab_instance_count")->number_val, 1.0);
        (void)client.call_tool(id++, "scene.rollback", parse_ok(R"({"action": "create", "checkpoint": "built_arena"})"));

        // 6. Tool #3: scene.diff (preview patch) + Tool #13: editor.undo & redo (Rank 5)
        auto diff_r = client.call_tool(id++, "scene.diff", parse_ok(R"({
            "against": "patch",
            "ops": [{"op": "add", "name": "PreviewBox", "mesh": "proc://cube"}]
        })"));
        STRATUM_EXPECT_TRUE(diff_r.find("has_changes")->bool_val);
        STRATUM_EXPECT_EQ(diff_r.find("added_entities")->array_val.size(), 1u);

        auto undo_r = client.call_tool(id++, "editor.undo", parse_ok(R"({"direction": "undo", "steps": 1})"));
        STRATUM_EXPECT_EQ(undo_r.find("executed_steps")->number_val, 1.0);
        auto redo_r = client.call_tool(id++, "editor.undo", parse_ok(R"({"direction": "redo", "steps": 1})"));
        STRATUM_EXPECT_EQ(redo_r.find("executed_steps")->number_val, 1.0);

        // 7. Tool #6: runtime.play (isolated + ReplayRecorder)
        JsonValue play_args = JsonValue::make_object();
        play_args.set("record_replay", replay_path.string());
        auto play_r = client.call_tool(id++, "runtime.play", std::move(play_args));
        STRATUM_EXPECT_TRUE(play_r.find("playing")->bool_val);

        // 8. Tool #7: runtime.step 60 fixed ticks (Rank 1 + 0.1 + 0.7)
        auto step_r = client.call_tool(id++, "runtime.step", parse_ok(R"({
            "ticks": 60,
            "inputs": [
                {"entity": "Player", "move_vel": [2.2, -3.5, 0.0]},
                {"entity": "Ball", "force": [10.0, 0.0, 0.0]}
            ]
        })"));
        STRATUM_EXPECT_EQ(step_r.find("fixed_tick")->number_val, 60.0);
        const std::string sim_hash = step_r.find("state_hash")->string_val;

        // 9. Tool #11: physics.debug (bodies, controllers, raycast, sweep, overlap)
        auto pdbg_r = client.call_tool(id++, "physics.debug", parse_ok(R"({
            "raycast": {"origin": [0, 5, 0], "dir": [0, -1, 0], "max_dist": 20},
            "sweep": {"shape": "capsule", "radius": 0.35, "half_height": 0.55, "start_pos": [0, 5, 0], "dir": [0, -1, 0], "max_dist": 20},
            "overlap": {"shape": "sphere", "radius": 1.0, "pos": [0, 0, 0]}
        })"));
        STRATUM_EXPECT_TRUE(pdbg_r.find("raycast_result")->find("hit")->bool_val);
        STRATUM_EXPECT_TRUE(pdbg_r.find("sweep_result")->find("hit")->bool_val);

        // 10. Tool #8: runtime.inspect (ECS + physics + UI + MemoryTracker)
        auto insp_r = client.call_tool(id++, "runtime.inspect", parse_ok(R"({})"));
        STRATUM_EXPECT_EQ(insp_r.find("mode")->string_val, std::string("play"));
        STRATUM_EXPECT_TRUE(insp_r.find("ui")->find("initialized")->bool_val);
        STRATUM_EXPECT_TRUE(insp_r.find("ui")->find("draw_command_count")->number_val >= 1.0);

        // 11. Tool #9: runtime.assert
        JsonValue assert_args = parse_ok(R"({
            "assertions": [
                {"type": "entity_exists", "entity": "Player"},
                {"type": "grounded", "entity": "Player", "expected": true},
                {"type": "contact_occurred", "entity": "Ball", "expected": true},
                {"type": "trigger_occurred", "entity": "FinishZone", "expected": true}
            ]
        })");
        JsonValue ha = JsonValue::make_object();
        ha.set("type", "state_hash_eq");
        ha.set("hash", sim_hash);
        assert_args.find("assertions")->push_back(std::move(ha));
        auto asrt_r = client.call_tool(id++, "runtime.assert", std::move(assert_args));
        STRATUM_EXPECT_TRUE(asrt_r.find("passed")->bool_val);

        // 12. Tool #10: render.capture (primary camera + HUD + repeat SSIM==1.0 + custom camera pose SSIM<0.98!)
        JsonValue cap1_args = JsonValue::make_object();
        cap1_args.set("out_path", ppm_cam.string());
        cap1_args.set("camera", "MainCam");
        cap1_args.set("width", 320);
        cap1_args.set("height", 240);
        auto cap1 = client.call_tool(id++, "render.capture", std::move(cap1_args), true, true); // Content-Length framing!
        STRATUM_EXPECT_TRUE(cap1.find("has_ui_overlay")->bool_val);
        STRATUM_EXPECT_TRUE(fs::exists(ppm_cam));

        JsonValue cap2_args = JsonValue::make_object();
        cap2_args.set("out_path", ppm_cam_repeat.string());
        cap2_args.set("camera", "MainCam");
        cap2_args.set("width", 320);
        cap2_args.set("height", 240);
        cap2_args.set("reference_path", ppm_cam.string());
        auto cap2 = client.call_tool(id++, "render.capture", std::move(cap2_args));
        STRATUM_EXPECT_NEAR(cap2.find("diff")->find("ssim")->number_val, 1.0, 1e-6);

        JsonValue cap3_args = JsonValue::make_object();
        cap3_args.set("out_path", ppm_custom.string());
        cap3_args.set("pos", JsonValue::Array{8.0, 6.0, 8.0});
        cap3_args.set("look_at", JsonValue::Array{0.0, 0.5, 0.0});
        cap3_args.set("fov", 50.0);
        cap3_args.set("width", 320);
        cap3_args.set("height", 240);
        cap3_args.set("reference_path", ppm_cam.string());
        auto cap3 = client.call_tool(id++, "render.capture", std::move(cap3_args));
        STRATUM_EXPECT_TRUE(cap3.find("diff")->find("ssim")->number_val < 0.98);

        // Missing camera name fails cleanly without mutating scene
        JsonValue bad_cam = JsonValue::make_object();
        bad_cam.set("out_path", (tmp.path / "bad_cam.ppm").string());
        bad_cam.set("camera", "NonExistentCam");
        auto cap_bad = client.call_tool(id++, "render.capture", std::move(bad_cam), false);
        STRATUM_EXPECT_FALSE(cap_bad.find("ok")->bool_val);

        // 13. Tool #12: profiler.capture (real GPU FrameStats + VRAM + Cache + MemoryTracker + RSS!)
        auto prof_r = client.call_tool(id++, "profiler.capture", parse_ok(R"({"frames": 4, "width": 320, "height": 240})"));
        STRATUM_EXPECT_TRUE(prof_r.find("gpu")->find("gpu_active")->bool_val);
        STRATUM_EXPECT_TRUE(prof_r.find("gpu")->find("vram_used_bytes")->number_val > 0.0);
        STRATUM_EXPECT_TRUE(prof_r.find("process")->find("rss_bytes")->number_val > 0.0);
        STRATUM_EXPECT_TRUE(prof_r.find("cache") != nullptr && prof_r.find("cache")->is_object());
        if (const auto* cj = prof_r.find("cache"); cj && cj->is_object()) {
            STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_warm") && cj->find("pipeline_cache_warm")->is_bool());
            STRATUM_EXPECT_TRUE(cj->find("pipeline_cache_bytes") && cj->find("pipeline_cache_bytes")->is_number());
            STRATUM_EXPECT_TRUE(cj->find("shader_cache_hits") && cj->find("shader_cache_hits")->is_number());
            STRATUM_EXPECT_TRUE(cj->find("shader_cache_misses") && cj->find("shader_cache_misses")->is_number());
        }

        // A GPU capture reports the samples behind its budget verdict (default frame count).
        JsonValue budget_args = JsonValue::make_object();
        budget_args.set("width", 320u);
        budget_args.set("height", 240u);
        budget_args.set("budget_dir", (fs::path(STRATUM_SOURCE_DIR) / "benchmarks" / "budgets").string());
        auto prof_b = client.call_tool(id++, "profiler.capture", std::move(budget_args));
        const auto* hb = prof_b.find("hardware_budget");
        const auto* hb_scenes = hb ? hb->find("scenes") : nullptr;
        STRATUM_EXPECT_TRUE(hb_scenes && hb_scenes->is_array() && hb_scenes->array_val.size() == 1u);
        if (hb_scenes && hb_scenes->is_array() && !hb_scenes->array_val.empty()) {
            const auto* mf = hb_scenes->array_val[0].find("measured_frames");
            const auto* mg = hb_scenes->array_val[0].find("measured_gpu_frames");
            STRATUM_EXPECT_TRUE(mf && mf->is_number() && mf->number_val == 40.0);
            STRATUM_EXPECT_TRUE(mg && mg->is_number() && mg->number_val >= 30.0);
        }

        // 13b. Rank 14 diagnostic.snapshot via live stdio JSON-RPC server
        const fs::path diag_path = tmp.path / "mcp_live_diag.stcrash.json";
        JsonValue diag_args = JsonValue::make_object();
        diag_args.set("out_path", diag_path.string());
        diag_args.set("reason", "mcp_stdio_diag_probe");
        auto diag_r = client.call_tool(id++, "diagnostic.snapshot", std::move(diag_args));
        STRATUM_EXPECT_TRUE(diag_r.find("ok") && diag_r.find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(fs::exists(diag_path));
        {
            std::ifstream difs(diag_path, std::ios::binary);
            std::ostringstream dss;
            dss << difs.rdbuf();
            auto dp = scene::parse_json(dss.str());
            STRATUM_EXPECT_TRUE(dp.has_value() && dp->is_object());
            if (dp && dp->is_object()) {
                STRATUM_EXPECT_TRUE(dp->find("fatal") && !dp->find("fatal")->bool_val);
                STRATUM_EXPECT_EQ(dp->find("breadcrumbs")->find("last_mcp_tool")->string_val,
                                  std::string("diagnostic.snapshot"));
            }
        }

        // 13c. Rank 10 profiler.frame_capture + memory.snapshot (baseline + diff) over live stdio MCP!
        {
            const fs::path fc_json = tmp.path / "mcp_live_frame_cap.json";
            JsonValue fc_args = JsonValue::make_object();
            fc_args.set("width", 320u);
            fc_args.set("height", 240u);
            fc_args.set("include_gpu", true);
            fc_args.set("export_json_path", fc_json.string());
            auto fc_r = client.call_tool(id++, "profiler.frame_capture", std::move(fc_args));
            STRATUM_EXPECT_EQ(fc_r.find("backend")->string_val, std::string("vulkan"));
            STRATUM_EXPECT_TRUE(fc_r.find("passes")->array_val.size() >= 4u);
            STRATUM_EXPECT_TRUE(fc_r.find("cpu_flame_graph")->array_val.size() >= 1u);
            STRATUM_EXPECT_TRUE(fs::exists(fc_json));

            auto ms0 = client.call_tool(id++, "memory.snapshot",
                                        parse_ok(R"({"label":"base","save_as":"b0","include_gpu":true,"width":256,"height":144})"));
            STRATUM_EXPECT_EQ(ms0.find("saved_as")->string_val, std::string("b0"));
            STRATUM_EXPECT_TRUE(ms0.find("snapshot")->find("gpu")->find("available")->bool_val);

            auto ms1 = client.call_tool(id++, "memory.snapshot",
                                        parse_ok(R"({"label":"check","diff_against":"b0","include_gpu":false})"));
            STRATUM_EXPECT_TRUE(ms1.find("diff") && ms1.find("diff")->is_object());
            STRATUM_EXPECT_EQ(ms1.find("diff_against")->string_val, std::string("b0"));

            // 13d. Rank 11 material.inspect + material.debug over live stdio MCP!
            const std::string v2_src = R"stmat(
material "McpLiveV2" {
  version: 2
  node 1 "TintParam" { kind: ColorParam, pos: [40, 40], color: [0.2, 0.85, 1.0, 1.0], param_name: "TintColor" }
  node 2 "Noise" { kind: FbmNoise, pos: [40, 160], scale: 5.0, lacunarity: 2.0, gain: 0.5, octaves: 4 }
  node 3 "Smooth" { kind: Smoothstep, pos: [220, 160], edge0: 0.2, edge1: 0.8 }
  node 4 "Master" { kind: MasterPBR, pos: [440, 100], clearcoat: 0.75, anisotropy: 0.4 }
  link 1.rgb -> 4.BaseColor
  link 2.value -> 3.x
  link 3.out -> 4.Roughness
}
)stmat";
            JsonValue mi_args = JsonValue::make_object();
            mi_args.set("source", v2_src);
            auto mi_r = client.call_tool(id++, "material.inspect", std::move(mi_args));
            STRATUM_EXPECT_TRUE(mi_r.find("valid") && mi_r.find("valid")->bool_val);
            STRATUM_EXPECT_EQ(mi_r.find("node_count")->number_val, 4.0);
            STRATUM_EXPECT_EQ(mi_r.find("parameter_slots")->array_val.size(), 1u);

            JsonValue md_args = JsonValue::make_object();
            md_args.set("source", v2_src);
            md_args.set("solo_node", "Noise");
            md_args.set("false_color", true);
            md_args.set("include_disasm", true);
            md_args.set("cross_target", "hlsl");
            auto md_r = client.call_tool(id++, "material.debug", std::move(md_args));
            STRATUM_EXPECT_TRUE(md_r.find("valid") && md_r.find("valid")->bool_val);
            STRATUM_EXPECT_EQ(md_r.find("solo_node_id")->number_val, 2.0);
            STRATUM_EXPECT_TRUE(md_r.find("line_map") && md_r.find("line_map")->array_val.size() >= 4u);
            if (md_r.find("spirv_compiled") && md_r.find("spirv_compiled")->bool_val) {
                STRATUM_EXPECT_TRUE(md_r.find("complexity") && md_r.find("complexity")->is_object());
                STRATUM_EXPECT_TRUE(md_r.find("disassembly") && !md_r.find("disassembly")->string_val.empty());
                STRATUM_EXPECT_TRUE(md_r.find("cross_compiled") && md_r.find("cross_compiled")->find("hlsl_sm6") != nullptr);
            }
        }

        // 14. Stop Play mode (Rank 5 isolation) + scene.rollback restore + project.package (Rank 3)!
        auto stop_r = client.call_tool(id++, "runtime.play", parse_ok(R"({"stop": true})"));
        STRATUM_EXPECT_FALSE(stop_r.find("playing")->bool_val);
        STRATUM_EXPECT_TRUE(stop_r.find("authoring_preserved")->bool_val);
        STRATUM_EXPECT_TRUE(fs::exists(replay_path));

        // Mutate and rollback cleanly to named checkpoint
        (void)client.call_tool(id++, "scene.patch", parse_ok(R"({"ops":[{"op":"add","name":"ExtraTemp","mesh":"proc://cube"}]})"));
        auto rb_r = client.call_tool(id++, "scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "built_arena"})"));
        STRATUM_EXPECT_TRUE(rb_r.find("restored")->bool_val);
        STRATUM_EXPECT_EQ(rb_r.find("entity_count")->number_val, 4.0);

        // Tool #14: project.package -> relocatable standalone bundle!
        JsonValue pkg_args = JsonValue::make_object();
        pkg_args.set("out_dir", dist_dir.string());
        auto pkg_r = client.call_tool(id++, "project.package", std::move(pkg_args));
        STRATUM_EXPECT_TRUE(pkg_r.find("relocatable")->bool_val);

        // Clean server exit with 0 live bytes & ZERO stray bytes on stdout!
        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    // Move standalone bundle, DELETE original source project directory, and run packaged bundle headless!
    {
        std::error_code ec;
        fs::rename(dist_dir, moved_dist, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(proj_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(proj_dir));

        std::string run_out, run_err;
        const int run_rc = run_process_capture({
            STRATUM_CLI_BIN, "run", (moved_dist / "main.stscene").string(),
            "--headless", "--frames", "15", "--width", "320", "--height", "240"
        }, &run_out, &run_err);
        STRATUM_EXPECT_EQ(run_rc, 0);
        STRATUM_EXPECT_TRUE(run_out.find("live_bytes=0") != std::string::npos);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cli_tool_command_and_editor_app_shared_authoring_api_parity) {
    TempDir tmp("mcp_cli_editor_parity");
    const fs::path scene_path = tmp.path / "parity.stscene";
    write_text_file(scene_path, R"stscene(
scene "ParityScene" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "BaseCube" {
    pos: [0, 0.5, 0]
    mesh: "proc://cube"
  }
}
)stscene");

    // 1. CLI `stratum tool --list` and `stratum tool scene.query`
    {
        std::string list_out;
        STRATUM_EXPECT_EQ(run_process_capture({STRATUM_CLI_BIN, "tool", "--list"}, &list_out), 0);
        auto parsed = scene::parse_json(list_out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_array() && parsed->array_val.size() == 43u);

        std::string q_out;
        STRATUM_EXPECT_EQ(run_process_capture({
            STRATUM_CLI_BIN, "tool", "scene.query", "--scene", scene_path.string(),
            "--args", R"({"name":"BaseCube"})"
        }, &q_out), 0);
        auto qp = scene::parse_json(q_out);
        STRATUM_EXPECT_TRUE(qp.has_value());
        STRATUM_EXPECT_EQ(qp->find("entity_count")->number_val, 1.0);
    }

    // 2. EditorApp shared structured authoring API (`apply_scene_patch` + `query_scene_structured` + Undo!)
    {
        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 320;
        ecfg.height = 240;
        ecfg.scene_path = scene_path;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        auto q0 = app.query_scene_structured();
        STRATUM_EXPECT_TRUE(q0.has_value());
        STRATUM_EXPECT_EQ(q0->find("entity_count")->number_val, 1.0);

        auto p_res = app.apply_scene_patch(parse_ok(R"({
            "label": "EditorSharedPatch",
            "ops": [
                {"op": "add", "name": "SharedSphere", "pos": [2, 1, 0], "mesh": "proc://sphere"},
                {"op": "set", "entity": "BaseCube", "pos": [-1, 0.5, 0]}
            ]
        })"));
        STRATUM_EXPECT_TRUE(p_res.has_value());
        STRATUM_EXPECT_TRUE(p_res->find("applied")->bool_val);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 2u);
        STRATUM_EXPECT_TRUE(app.can_undo());

        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].pos.x, 0.0f, 1e-4f);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_mcp_profiler_capture_cpu_zones_gpu_passes_and_chrome_trace) {
    TempDir tmp("mcp_rank16_prof");
    const fs::path proj_dir = tmp.path / "project";
    const fs::path scene_path = proj_dir / "scenes" / "prof_scene.stscene";
    const fs::path trace_out = tmp.path / "mcp_chrome_trace.json";

    write_text_file(scene_path, R"stscene(
scene "Rank16ProfScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3.0, 9.0], look_at: [0, 0.5, 0], fov: 58 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.0 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [16, 1, 16]
    mesh: "proc://cube"
    material: { albedo: [0.35, 0.4, 0.45], roughness: 0.6, metallic: 0.1 }
  }
  entity "VfxTorch" {
    pos: [0, 1.0, 0]
    particle_emitter: { seed: 42, max_particles: 64, spawn_rate: 30, burst_count: 16 }
  }
}
)stscene");

    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start({
            STRATUM_CLI_BIN, "mcp",
            "--project", proj_dir.string(),
            "--scene", scene_path.string(),
            "--headless"
        }));

        auto init_r = client.rpc_ndjson(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        STRATUM_EXPECT_TRUE(init_r.find("result") != nullptr);
        client.notify_ndjson("notifications/initialized");

        JsonValue args = JsonValue::make_object();
        args.set("frames", 6);
        args.set("width", 320);
        args.set("height", 180);
        args.set("include_gpu", true);
        args.set("export_chrome_trace_path", trace_out.string());

        auto res = client.call_tool(id++, "profiler.capture", std::move(args));

        // Backward-compatible Rank 10 fields
        STRATUM_EXPECT_EQ(res.find("frames")->number_val, 6.0);
        const auto* gpu = res.find("gpu");
        STRATUM_EXPECT_TRUE(gpu != nullptr && gpu->find("gpu_active")->bool_val);
        STRATUM_EXPECT_TRUE(res.find("memory") != nullptr);
        STRATUM_EXPECT_TRUE(res.find("process") != nullptr);

        // New Rank 16 hierarchical CPU zones, GPU pass timestamps, timeline & Chrome Trace export
        const auto* timeline = res.find("timeline");
        STRATUM_EXPECT_TRUE(timeline != nullptr);
        if (timeline) {
            STRATUM_EXPECT_EQ(timeline->find("captured_frames")->number_val, 6.0);
            STRATUM_EXPECT_TRUE(timeline->find("total_cpu_events")->number_val >= 6.0);
            STRATUM_EXPECT_TRUE(timeline->find("total_gpu_spans")->number_val >= 12.0);
        }

        const auto* cpu_zones = res.find("cpu_zones");
        STRATUM_EXPECT_TRUE(cpu_zones != nullptr && cpu_zones->is_array() && !cpu_zones->array_val.empty());
        bool saw_render_world = false;
        if (cpu_zones && cpu_zones->is_array()) {
            for (const auto& z : cpu_zones->array_val) {
                if (z.find("name") && z.find("name")->string_val == "Renderer::render_world") {
                    saw_render_world = true;
                    STRATUM_EXPECT_TRUE(z.find("call_count")->number_val >= 6.0);
                    STRATUM_EXPECT_TRUE(z.find("total_inclusive_ms")->number_val >= z.find("total_exclusive_ms")->number_val - 1e-6);
                }
            }
        }
        STRATUM_EXPECT_TRUE(saw_render_world);

        const auto* gpu_passes = res.find("gpu_passes");
        STRATUM_EXPECT_TRUE(gpu_passes != nullptr && gpu_passes->is_array() && !gpu_passes->array_val.empty());
        bool saw_pbr = false;
        bool saw_tonemap = false;
        if (gpu_passes && gpu_passes->is_array()) {
            for (const auto& gp : gpu_passes->array_val) {
                if (gp.find("name")) {
                    if (gp.find("name")->string_val == "PBR") saw_pbr = true;
                    if (gp.find("name")->string_val == "Tonemap") saw_tonemap = true;
                }
            }
        }
        STRATUM_EXPECT_TRUE(saw_pbr);
        STRATUM_EXPECT_TRUE(saw_tonemap);

        STRATUM_EXPECT_TRUE(res.find("chrome_trace_path") != nullptr);
        STRATUM_EXPECT_TRUE(res.find("chrome_trace_bytes") != nullptr && res.find("chrome_trace_bytes")->number_val > 100.0);
        STRATUM_EXPECT_TRUE(fs::exists(trace_out));

        // Parse exported Chrome Trace JSON and verify traceEvents schema
        std::ifstream ifs(trace_out, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parsed_trace = scene::parse_json(text);
        STRATUM_EXPECT_TRUE(parsed_trace.has_value());
        if (parsed_trace) {
            const auto* evs = parsed_trace->find("traceEvents");
            STRATUM_EXPECT_TRUE(evs != nullptr && evs->is_array() && evs->array_val.size() >= 10u);
        }

        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank34_mcp_blueprint_inspect_edit_compile_roundtrip) {
    TempDir tmp("mcp_rank34_blueprint");
    const fs::path proj_dir = tmp.path / "proj";
    const fs::path scene_path = proj_dir / "scenes" / "bp_scene.stscene";
    const fs::path bp_path = proj_dir / "scripts" / "gate.stbp";
    fs::create_directories(scene_path.parent_path());
    fs::create_directories(bp_path.parent_path());

    write_text_file(scene_path, R"stscene(
scene "BpMcpScene" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Gate" {
    pos: [0, 0.5, 0]
    mesh: "proc://cube"
  }
}
)stscene");

    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start({
            STRATUM_CLI_BIN, "mcp",
            "--project", proj_dir.string(),
            "--scene", scene_path.string(),
            "--headless"
        }));

        auto init_r = client.rpc_ndjson(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        STRATUM_EXPECT_TRUE(init_r.find("result") != nullptr);
        client.notify_ndjson("notifications/initialized");

        // 1. blueprint.edit: create a new .stbp graph with vars, nodes, and exec/data wires
        JsonValue edit_args = parse_ok(R"({
            "create": true,
            "name": "McpGatePuzzle",
            "save": true,
            "ops": [
                {"op": "add_var", "name": "score", "type": "Float", "default": 0.0},
                {"op": "add_var", "name": "opened", "type": "Bool", "default": false},
                {"op": "add_node", "id": 10, "kind": "OnUpdate", "title": "Tick", "pos": [20, 40]},
                {"op": "add_node", "id": 11, "kind": "GetVar", "str": "score", "pos": [20, 140]},
                {"op": "add_node", "id": 12, "kind": "FloatMath", "op_name": "add", "pos": [220, 140]},
                {"op": "add_node", "id": 13, "kind": "SetVar", "str": "score", "pos": [440, 40]},
                {"op": "add_link", "from_node": 10, "from_pin": "exec", "to_node": 13, "to_pin": "exec", "is_exec": true},
                {"op": "add_link", "from_node": 11, "from_pin": "value", "to_node": 12, "to_pin": "a", "is_exec": false},
                {"op": "add_link", "from_node": 10, "from_pin": "dt", "to_node": 12, "to_pin": "b", "is_exec": false},
                {"op": "add_link", "from_node": 12, "from_pin": "result", "to_node": 13, "to_pin": "value", "is_exec": false}
            ]
        })");
        edit_args.set("path", bp_path.string());
        auto edit_res = client.call_tool(id++, "blueprint.edit", std::move(edit_args));
        STRATUM_EXPECT_TRUE(edit_res.find("applied") && edit_res.find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(edit_res.find("saved") && edit_res.find("saved")->bool_val);
        STRATUM_EXPECT_TRUE(fs::exists(bp_path));
        STRATUM_EXPECT_TRUE(edit_res.find("node_count") && edit_res.find("node_count")->number_val == 4.0);
        STRATUM_EXPECT_TRUE(edit_res.find("link_count") && edit_res.find("link_count")->number_val == 4.0);

        // 2. blueprint.edit: reject cyclic / type-mismatched link atomically without corrupting file
        JsonValue bad_edit = parse_ok(R"({
            "save": true,
            "ops": [
                {"op": "add_link", "from_node": 12, "from_pin": "result", "to_node": 12, "to_pin": "a", "is_exec": false}
            ]
        })");
        bad_edit.set("path", bp_path.string());
        auto bad_res = client.call_tool(id++, "blueprint.edit", std::move(bad_edit), false);
        STRATUM_EXPECT_TRUE(bad_res.find("ok") && !bad_res.find("ok")->bool_val);

        // 3. blueprint.inspect: verify persisted graph matches exactly
        JsonValue insp_args = JsonValue::make_object();
        insp_args.set("path", bp_path.string());
        auto insp_res = client.call_tool(id++, "blueprint.inspect", std::move(insp_args));
        STRATUM_EXPECT_TRUE(insp_res.find("name") && insp_res.find("name")->string_val == "McpGatePuzzle");
        STRATUM_EXPECT_TRUE(insp_res.find("node_count") && insp_res.find("node_count")->number_val == 4.0);
        STRATUM_EXPECT_TRUE(insp_res.find("link_count") && insp_res.find("link_count")->number_val == 4.0);
        STRATUM_EXPECT_TRUE(insp_res.find("var_count") && insp_res.find("var_count")->number_val == 2.0);
        STRATUM_EXPECT_TRUE(insp_res.find("source_stbp") && !insp_res.find("source_stbp")->string_val.empty());

        // 4. blueprint.compile: verify zero-error compilation into ScriptVm bytecode + source map
        JsonValue cmp_args = JsonValue::make_object();
        cmp_args.set("path", bp_path.string());
        auto cmp_res = client.call_tool(id++, "blueprint.compile", std::move(cmp_args));
        STRATUM_EXPECT_TRUE(cmp_res.find("compiled") && cmp_res.find("compiled")->bool_val);
        STRATUM_EXPECT_TRUE(cmp_res.find("has_on_update") && cmp_res.find("has_on_update")->bool_val);
        STRATUM_EXPECT_TRUE(cmp_res.find("instruction_count") && cmp_res.find("instruction_count")->number_val > 0.0);
        STRATUM_EXPECT_TRUE(cmp_res.find("source_map_entries") && cmp_res.find("source_map_entries")->number_val > 0.0);

        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_subprocess_mcp_failed_save_rollback_aether_citadel_stdio) {
    TempDir tmp("mcp_rank4_citadel_rb");
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    const fs::path src_citadel = repo_root / "samples" / "aether_citadel";
    const fs::path dst_citadel = tmp.path / "aether_citadel";
    STRATUM_EXPECT_TRUE(fs::exists(src_citadel / "scenes" / "level1_courtyard.stscene"));

    std::error_code copy_ec;
    fs::copy(src_citadel, dst_citadel, fs::copy_options::recursive, copy_ec);
    STRATUM_EXPECT_FALSE(copy_ec);
    const fs::path scene_path = dst_citadel / "scenes" / "level1_courtyard.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    // Match aether_citadel's standalone non-plugin fallback so MCP loads without AetherGamePlugin
    {
        std::ifstream ifs(scene_path, std::ios::binary);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ifs.close();
        const std::string from = "aether_relic_variant.stprefab";
        const std::string to = "base_relic.stprefab";
        for (size_t pos = txt.find(from); pos != std::string::npos; pos = txt.find(from, pos + to.size())) {
            txt.replace(pos, from.size(), to);
        }
        std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
        ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    }

    auto read_all_bytes = [](const fs::path& p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };
    auto set_readonly = [](const fs::path& p, bool ro) {
        std::error_code ec;
        constexpr auto kWriteBits = fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write;
        if (ro) {
            fs::permissions(p, kWriteBits, fs::perm_options::remove, ec);
        } else {
            fs::permissions(p, fs::perms::owner_write, fs::perm_options::add, ec);
        }
    };

    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start({
            STRATUM_CLI_BIN, "mcp",
            "--project", dst_citadel.string(),
            "--scene", scene_path.string(),
            "--headless"
        }));

        auto init_r = client.rpc_ndjson(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        STRATUM_EXPECT_TRUE(init_r.find("result") != nullptr);
        client.notify_ndjson("notifications/initialized");

        auto q0 = client.call_tool(id++, "scene.query", parse_ok(R"({})"));
        const double base_count = q0.find("entity_count")->number_val;
        STRATUM_EXPECT_TRUE(base_count > 0.0);

        // Edit #1 (save=true) -> Edit #2 (save=true) -> undo 1 (save=true): undo_count=1, redo_count=1
        auto p1 = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "label": "CitadelEdit1",
            "save": true,
            "ops": [
                {"op": "add", "name": "Rank4Beacon1", "pos": [1.0, 2.0, -3.0], "mesh": "proc://cube"},
                {"op": "add_ui", "kind": "panel", "name": "Rank4Hud", "pos": [8, 8], "size": [180, 48]}
            ]
        })"));
        STRATUM_EXPECT_TRUE(p1.find("applied")->bool_val && p1.find("saved")->bool_val);

        (void)client.call_tool(id++, "scene.rollback", parse_ok(R"({"action": "create", "checkpoint": "after_edit1"})"));

        auto p2 = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "label": "CitadelEdit2",
            "save": true,
            "ops": [
                {"op": "add", "name": "Rank4Beacon2", "pos": [-2.0, 2.5, -3.0], "mesh": "proc://sphere"}
            ]
        })"));
        STRATUM_EXPECT_TRUE(p2.find("applied")->bool_val && p2.find("saved")->bool_val);
        const std::string rev_after_p2 = p2.find("revision")->string_val;

        auto u1 = client.call_tool(id++, "editor.undo", parse_ok(R"({"direction": "undo", "steps": 1, "save": true})"));
        STRATUM_EXPECT_EQ(u1.find("undo_count")->number_val, 1.0);
        STRATUM_EXPECT_EQ(u1.find("redo_count")->number_val, 1.0);
        const std::string rev_pre_fail = u1.find("revision")->string_val;
        const std::string disk_pre_fail = read_all_bytes(scene_path);

        // Make Aether Citadel scene read-only -> patch, undo, redo, AND rollback(save=true) MUST return isError=true!
        set_readonly(scene_path, true);
        auto fail_p = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "label": "CitadelBlockedWrite",
            "save": true,
            "ops": [{"op": "add", "name": "Rank4Ghost", "pos": [9, 9, 9], "mesh": "proc://cube"}]
        })"), /*expect_ok=*/false);
        STRATUM_EXPECT_FALSE(fail_p.find("ok")->bool_val);

        auto fail_u = client.call_tool(id++, "editor.undo", parse_ok(R"({
            "direction": "undo",
            "steps": 1,
            "save": true
        })"), /*expect_ok=*/false);
        STRATUM_EXPECT_FALSE(fail_u.find("ok")->bool_val);

        auto fail_rb = client.call_tool(id++, "scene.rollback", parse_ok(R"({
            "action": "restore",
            "checkpoint": "after_edit1",
            "save": true
        })"), /*expect_ok=*/false);
        STRATUM_EXPECT_FALSE(fail_rb.find("ok")->bool_val);

        // Verify live session state & disk are 100% untouched!
        auto q_after = client.call_tool(id++, "scene.query", parse_ok(R"({})"));
        STRATUM_EXPECT_EQ(q_after.find("revision")->string_val, rev_pre_fail);
        STRATUM_EXPECT_EQ(q_after.find("entity_count")->number_val, base_count + 1.0);
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), disk_pre_fail);

        // Restore write permission -> redo MUST still replay CitadelEdit2 and commit cleanly!
        set_readonly(scene_path, false);
        auto redo_r = client.call_tool(id++, "editor.undo", parse_ok(R"({
            "direction": "redo",
            "steps": 1,
            "save": true
        })"));
        STRATUM_EXPECT_TRUE(redo_r.find("saved")->bool_val);
        STRATUM_EXPECT_EQ(redo_r.find("revision")->string_val, rev_after_p2);
        STRATUM_EXPECT_EQ(redo_r.find("undo_count")->number_val, 2.0);
        STRATUM_EXPECT_EQ(redo_r.find("redo_count")->number_val, 0.0);

        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_mcp_server_schema_components_and_reflected_patch_e2e) {
    TempDir tmp("stratum_rank11_mcp_subproc");
    const fs::path proj_dir = tmp.path / "proj";
    const fs::path scene_path = proj_dir / "scenes" / "refl_rpc.stscene";
    write_text_file(scene_path, R"stscene(scene "ReflRpc" {
  version: 2
  camera "Main" { pos: [0, 3, 8], look_at: [0, 0, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "RelicAltar" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.3, 0.7, 0.9, 1], roughness: 0.4, metallic: 0.2 }
  }
}
)stscene");

    std::vector<std::string> launch_args = {
        STRATUM_CLI_BIN, "mcp",
        "--project", proj_dir.string(),
        "--scene", scene_path.string(),
        "--headless"
    };
    bool has_aether_plugin = false;
#ifdef STRATUM_AETHER_PLUGIN_PATH
    if (fs::exists(STRATUM_AETHER_PLUGIN_PATH)) {
        launch_args.push_back("--plugin");
        launch_args.push_back(STRATUM_AETHER_PLUGIN_PATH);
        has_aether_plugin = true;
    }
#endif

    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start(launch_args));
        (void)client.rpc_content_length(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        client.notify_ndjson("notifications/initialized");

        // 1. schema.components roundtrip over live JSON-RPC
        auto sc = client.call_tool(id++, "schema.components", parse_ok(R"({})"));
        STRATUM_EXPECT_TRUE(sc.find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(sc.find("builtin_count")->number_val >= 21.0);
        if (has_aether_plugin) {
            STRATUM_EXPECT_TRUE(sc.find("plugin_count")->number_val >= 1.0);
            auto aether_sc = client.call_tool(id++, "schema.components", parse_ok(R"({"component": "AetherRelicCharge"})"));
            const auto* comps = aether_sc.find("components");
            STRATUM_EXPECT_TRUE(comps && comps->is_array() && comps->array_val.size() == 1u);
            if (comps && comps->array_val.size() == 1u) {
                STRATUM_EXPECT_EQ(comps->array_val[0].find("display_name")->string_val, std::string("Aether Relic Charge"));
                STRATUM_EXPECT_EQ(comps->array_val[0].find("property_count")->number_val, 6.0);
            }
        }

        // 2. Patch built-in reflected property + Undo/Redo
        auto p1 = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "label": "RpcMaterialRoughness",
            "save": true,
            "ops": [
                {"op": "set_property", "entity": "RelicAltar", "component": "MaterialComponent", "property": "clearcoat", "value": 0.75}
            ]
        })"));
        STRATUM_EXPECT_TRUE(p1.find("applied")->bool_val);

        // 3. Invalid range & read-only rejection over JSON-RPC
        auto bad_rng = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "ops": [
                {"op": "set_property", "entity": "RelicAltar", "component": "MaterialComponent", "property": "clearcoat", "value": 42.0}
            ]
        })"), /*expect_ok=*/false);
        STRATUM_EXPECT_FALSE(bad_rng.find("ok")->bool_val);

        auto bad_ro = client.call_tool(id++, "scene.patch", parse_ok(R"({
            "ops": [
                {"op": "set_property", "entity": "RelicAltar", "component": "TransformComponent", "property": "dirty", "value": false}
            ]
        })"), /*expect_ok=*/false);
        STRATUM_EXPECT_FALSE(bad_ro.find("ok")->bool_val);

        // 4. Attach & patch plugin component + verify query + Undo/Redo
        if (has_aether_plugin) {
            auto p2 = client.call_tool(id++, "scene.patch", parse_ok(R"({
                "label": "RpcAttachRelicCharge",
                "save": true,
                "ops": [
                    {"op": "add_component", "entity": "RelicAltar", "component": "AetherRelicCharge",
                     "data": {"charge": 88.0, "resonance_mode": "Overcharged", "relic_tier": 4}}
                ]
            })"));
            STRATUM_EXPECT_TRUE(p2.find("applied")->bool_val);

            auto bad_plug_rng = client.call_tool(id++, "scene.patch", parse_ok(R"({
                "ops": [
                    {"op": "set_property", "entity": "RelicAltar", "component": "AetherRelicCharge", "property": "charge", "value": -5.0}
                ]
            })"), /*expect_ok=*/false);
            STRATUM_EXPECT_FALSE(bad_plug_rng.find("ok")->bool_val);

            auto q = client.call_tool(id++, "scene.query", parse_ok(R"({"name": "RelicAltar", "include_reflected": true})"));
            const auto& ej = q.find("entities")->array_val[0];
            const auto* rc = ej.find("reflected_components");
            STRATUM_EXPECT_TRUE(rc && rc->find("AetherRelicCharge") && rc->find("MaterialComponent"));
            if (rc && rc->find("AetherRelicCharge")) {
                STRATUM_EXPECT_NEAR(rc->find("AetherRelicCharge")->find("charge")->number_val, 88.0, 1e-4);
                STRATUM_EXPECT_EQ(rc->find("AetherRelicCharge")->find("resonance_mode")->string_val, std::string("Overcharged"));
            }

            // Undo removes AetherRelicCharge; Redo restores it
            (void)client.call_tool(id++, "editor.undo", parse_ok(R"({"direction": "undo", "save": true})"));
            auto q_undo = client.call_tool(id++, "scene.query", parse_ok(R"({"component": "AetherRelicCharge"})"));
            STRATUM_EXPECT_EQ(q_undo.find("entity_count")->number_val, 0.0);

            (void)client.call_tool(id++, "editor.undo", parse_ok(R"({"direction": "redo", "save": true})"));
            auto q_redo = client.call_tool(id++, "scene.query", parse_ok(R"({"component": "AetherRelicCharge"})"));
            STRATUM_EXPECT_EQ(q_redo.find("entity_count")->number_val, 1.0);
        }

        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_mcp_render_capture_debug_views_and_overlays_aether_citadel) {
    TempDir tmp("mcp_r16_citadel_dbg");
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    const fs::path src_citadel = repo_root / "samples" / "aether_citadel";
    const fs::path dst_citadel = tmp.path / "aether_citadel";
    STRATUM_EXPECT_TRUE(fs::exists(src_citadel / "scenes" / "level1_courtyard.stscene"));

    std::error_code copy_ec;
    fs::copy(src_citadel, dst_citadel, fs::copy_options::recursive, copy_ec);
    STRATUM_EXPECT_FALSE(copy_ec);
    const fs::path scene_path = dst_citadel / "scenes" / "level1_courtyard.stscene";

    // Use standalone non-plugin prefab so test works identically with or without AetherGamePlugin
    {
        std::ifstream ifs(scene_path, std::ios::binary);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ifs.close();
        const std::string from = "aether_relic_variant.stprefab";
        const std::string to = "base_relic.stprefab";
        for (size_t pos = txt.find(from); pos != std::string::npos; pos = txt.find(from, pos + to.size())) {
            txt.replace(pos, from.size(), to);
        }
        std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
        ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    }

    const fs::path ppm_lit = tmp.path / "citadel_lit.ppm";
    const fs::path ppm_lit_after = tmp.path / "citadel_lit_after.ppm";
    const fs::path ppm_normals = tmp.path / "citadel_normals.ppm";
    const fs::path ppm_cascades = tmp.path / "citadel_cascades.ppm";
    const fs::path ppm_overdraw = tmp.path / "citadel_overdraw.ppm";
    const fs::path ppm_overlays = tmp.path / "citadel_overlays.ppm";

    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start({
            STRATUM_CLI_BIN, "mcp",
            "--project", dst_citadel.string(),
            "--scene", scene_path.string(),
            "--headless"
        }));

        (void)client.rpc_ndjson(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        client.notify_ndjson("notifications/initialized");

        auto capture = [&](const fs::path& out_p,
                           const std::string& debug_view,
                           const std::vector<std::string>& overlays,
                           const fs::path& ref_p = {}) -> JsonValue {
            JsonValue a = JsonValue::make_object();
            a.set("out_path", out_p.string());
            a.set("width", 480);
            a.set("height", 270);
            a.set("nextgen", true);
            if (!debug_view.empty()) {
                a.set("debug_view", debug_view);
            }
            if (!overlays.empty()) {
                JsonValue arr = JsonValue::make_array();
                for (const std::string& ov : overlays) arr.push_back(ov);
                a.set("debug_overlays", std::move(arr));
            }
            if (!ref_p.empty()) {
                a.set("reference_path", ref_p.string());
            }
            return client.call_tool(id++, "render.capture", std::move(a));
        };

        auto r_lit = capture(ppm_lit, "lit", {});
        STRATUM_EXPECT_EQ(r_lit.find("debug_view")->string_val, std::string("lit"));
        STRATUM_EXPECT_EQ(r_lit.find("debug_overlay_lines")->number_val, 0.0);
        STRATUM_EXPECT_TRUE(fs::exists(ppm_lit));

        auto r_nrm = capture(ppm_normals, "normals", {}, ppm_lit);
        STRATUM_EXPECT_EQ(r_nrm.find("debug_view")->string_val, std::string("normals"));
        STRATUM_EXPECT_TRUE(r_nrm.find("diff")->find("ssim")->number_val < 0.92);

        auto r_csm = capture(ppm_cascades, "shadow_cascades", {}, ppm_lit);
        STRATUM_EXPECT_EQ(r_csm.find("debug_view")->string_val, std::string("shadow_cascades"));
        STRATUM_EXPECT_TRUE(r_csm.find("diff")->find("ssim")->number_val < 0.92);

        auto r_od = capture(ppm_overdraw, "overdraw", {}, ppm_lit);
        STRATUM_EXPECT_EQ(r_od.find("debug_view")->string_val, std::string("overdraw"));
        STRATUM_EXPECT_TRUE(r_od.find("diff")->find("ssim")->number_val < 0.92);

        auto r_ov = capture(ppm_overlays, "lit", {"physics", "lights", "ai", "ddgi"}, ppm_lit);
        STRATUM_EXPECT_EQ(r_ov.find("debug_view")->string_val, std::string("lit"));
        STRATUM_EXPECT_TRUE(r_ov.find("debug_overlay_lines")->number_val > 100.0);
        STRATUM_EXPECT_TRUE(r_ov.find("diff")->find("ssim")->number_val < 0.999);

        // Subsequent default capture MUST match initial Lit capture cleanly (state restored!)
        auto r_after = capture(ppm_lit_after, "", {}, ppm_lit);
        STRATUM_EXPECT_EQ(r_after.find("debug_view")->string_val, std::string("lit"));
        STRATUM_EXPECT_EQ(r_after.find("debug_overlay_lines")->number_val, 0.0);
        STRATUM_EXPECT_NEAR(r_after.find("diff")->find("ssim")->number_val, 1.0, 1e-4);

        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_stdio_export_gltf_and_reimport_diff_roundtrip) {
    TempDir tmp("mcp_glb_rt");
    const fs::path proj = tmp.path / "proj";
    const fs::path scene_path = proj / "anvil.stscene";
    write_text_file(scene_path, R"stscene(
scene "AnvilRoom" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0.5, 0], fov: 55 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Anvil" {
    pos: [0, 0.5, 0], scale: [1.5, 1.0, 1.0]
    mesh: "proc://cube"
    material: { albedo: [0.4, 0.42, 0.48, 1.0], roughness: 0.55, metallic: 0.85 }
    physics: { body: static, mass: 0, shape: box, half_extents: [0.75, 0.5, 0.5] }
    audio: { uri: "audio://sine/260", volume: 0.35 }
  }
}
)stscene");

    const fs::path glb_out = tmp.path / "anvil_export.glb";
    int id = 1;
    std::string server_stderr;
    {
        McpPipeClient client;
        STRATUM_EXPECT_TRUE(client.start({
            STRATUM_CLI_BIN, "mcp",
            "--project", proj.string(),
            "--scene", scene_path.string(),
            "--headless"
        }));

        (void)client.rpc_ndjson(id++, "initialize", parse_ok(R"({"protocolVersion":"2024-11-05"})"));
        client.notify_ndjson("notifications/initialized");

        // 1. Live JSON-RPC call to asset.export_gltf
        JsonValue exp_args = JsonValue::make_object();
        exp_args.set("out_path", glb_out.string());
        exp_args.set("include_colliders", true);
        auto exp_res = client.call_tool(id++, "asset.export_gltf", std::move(exp_args));
        STRATUM_EXPECT_TRUE(exp_res.find("ok") != nullptr && exp_res.find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(exp_res.find("bytes_written") != nullptr && exp_res.find("bytes_written")->number_val > 100.0);
        STRATUM_EXPECT_EQ(exp_res.find("collider_count")->number_val, 1.0);
        STRATUM_EXPECT_TRUE(fs::exists(glb_out));

        // 2. Live JSON-RPC call to asset.reimport_diff (dry-run)
        JsonValue diff_args = JsonValue::make_object();
        diff_args.set("path", glb_out.string());
        diff_args.set("preserve_overrides", true);
        diff_args.set("apply", false);
        auto dry_res = client.call_tool(id++, "asset.reimport_diff", std::move(diff_args));
        STRATUM_EXPECT_TRUE(dry_res.find("applied") != nullptr && !dry_res.find("applied")->bool_val);
        const auto* dj = dry_res.find("diff");
        STRATUM_EXPECT_TRUE(dj != nullptr);
        STRATUM_EXPECT_TRUE(dj->find("preserved_override_count") != nullptr &&
                            dj->find("preserved_override_count")->number_val >= 3.0);

        // 3. Live JSON-RPC call to asset.reimport_diff (apply=true) + editor.undo
        JsonValue app_args = JsonValue::make_object();
        app_args.set("path", glb_out.string());
        app_args.set("preserve_overrides", true);
        app_args.set("apply", true);
        auto app_res = client.call_tool(id++, "asset.reimport_diff", std::move(app_args));
        STRATUM_EXPECT_TRUE(app_res.find("applied") != nullptr && app_res.find("applied")->bool_val);

        JsonValue undo_args = JsonValue::make_object();
        undo_args.set("direction", "undo");
        auto undo_res = client.call_tool(id++, "editor.undo", std::move(undo_args));
        STRATUM_EXPECT_TRUE(undo_res.find("ok") != nullptr && undo_res.find("ok")->bool_val);

        const int rc = client.close_and_wait(&server_stderr);
        STRATUM_EXPECT_EQ(rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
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
