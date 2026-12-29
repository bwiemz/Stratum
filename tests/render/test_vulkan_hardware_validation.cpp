#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/virtual_texture.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <thread>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace stratum;

namespace {

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(std::string n, const char* val) : name(std::move(n)) {
        if (const char* cur = std::getenv(name.c_str())) {
            had_prev = true;
            prev_val = cur;
        }
        apply(val);
    }

    ~ScopedEnvVar() {
        apply(had_prev ? prev_val.c_str() : nullptr);
    }

private:
    void apply(const char* val) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const std::filesystem::path base(STRATUM_BINARY_DIR);
#else
        const std::filesystem::path base = std::filesystem::current_path(ec);
#endif
        dir = base / ("tmp_vk_hw_val_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// Ensures Khronos VVL layer path is discoverable when installed in the host SDK location.
bool ensure_host_vvl_layer_path(std::string& out_layer_dir) {
    out_layer_dir.clear();
    rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
    if (avail.validation_layer_available && avail.sync_validation_available) {
        if (const char* p = std::getenv("VK_ADD_LAYER_PATH"); p && p[0] != '\0') {
            out_layer_dir = p;
        } else if (const char* p2 = std::getenv("VK_LAYER_PATH"); p2 && p2[0] != '\0') {
            out_layer_dir = p2;
        }
        return true;
    }

    static constexpr const char* kHostVvlDir = "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers";
    std::error_code ec;
    const std::filesystem::path manifest = std::filesystem::path(kHostVvlDir) / "VkLayer_khronos_validation.json";
    if (std::filesystem::is_regular_file(manifest, ec) && !ec) {
#if !defined(_WIN32)
        setenv("VK_ADD_LAYER_PATH", kHostVvlDir, 1);
        if (!std::getenv("VK_LAYER_PATH") || std::getenv("VK_LAYER_PATH")[0] == '\0') {
            setenv("VK_LAYER_PATH", kHostVvlDir, 1);
        }
#endif
        avail = rhi::probe_vulkan_validation_layers();
        if (avail.validation_layer_available && avail.sync_validation_available) {
            out_layer_dir = kHostVvlDir;
            return true;
        }
    }
    return false;
}

std::filesystem::path find_stratum_cli_path() {
#if defined(STRATUM_CLI_PATH)
    const std::filesystem::path p(STRATUM_CLI_PATH);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
        return p;
    }
#endif
    return {};
}

std::filesystem::path find_aether_citadel_path() {
    std::error_code ec;
#if defined(STRATUM_AETHER_CITADEL_PATH)
    const std::filesystem::path p(STRATUM_AETHER_CITADEL_PATH);
    if (std::filesystem::is_regular_file(p, ec)) {
        return p;
    }
#endif
#if defined(STRATUM_BINARY_DIR)
    const std::filesystem::path fallback =
        std::filesystem::path(STRATUM_BINARY_DIR) / "samples" / "aether_citadel" /
        (std::string("aether_citadel") + std::string(core::os_executable_extension()));
    if (std::filesystem::is_regular_file(fallback, ec)) {
        return fallback;
    }
#endif
    return {};
}

#if defined(_WIN32)
std::string build_win32_cmdline(const std::vector<std::string>& args) {
    std::string cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0u) cmdline.push_back(' ');
        const std::string& a = args[i];
        if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) {
            cmdline += a;
        } else {
            cmdline.push_back('"');
            size_t bs = 0u;
            for (char c : a) {
                if (c == '\\') {
                    ++bs;
                } else if (c == '"') {
                    cmdline.append(bs * 2u + 1u, '\\');
                    cmdline.push_back('"');
                    bs = 0u;
                } else {
                    cmdline.append(bs, '\\');
                    bs = 0u;
                    cmdline.push_back(c);
                }
            }
            cmdline.append(bs * 2u, '\\');
            cmdline.push_back('"');
        }
    }
    return cmdline;
}
#endif

int run_process_capture(const std::vector<std::string>& args,
                        std::string* out_stdout,
                        std::string* out_stderr = nullptr) {
    if (args.empty()) return -1;
    if (out_stdout) out_stdout->clear();
    if (out_stderr) out_stderr->clear();
#if defined(_WIN32)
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
    if (pipe(out_pipe) != 0) return -1;
    if (pipe(err_pipe) != 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        return -1;
    }

    const pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const std::string& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }

    close(out_pipe[1]);
    close(err_pipe[1]);

    // Drain stdout and stderr concurrently via poll() without spawning extra threads.
    struct pollfd pfds[2]{};
    pfds[0].fd = out_pipe[0];
    pfds[0].events = POLLIN;
    pfds[1].fd = err_pipe[0];
    pfds[1].events = POLLIN;
    int open_fds = 2;
    char buf[4096];
    while (open_fds > 0) {
        const int pr = ::poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < 2; ++i) {
            if (pfds[i].fd < 0) continue;
            if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                const ssize_t n = ::read(pfds[i].fd, buf, sizeof(buf));
                if (n > 0) {
                    std::string* dst = (i == 0) ? out_stdout : out_stderr;
                    if (dst) dst->append(buf, static_cast<size_t>(n));
                } else if (n == 0 || errno != EINTR) {
                    ::close(pfds[i].fd);
                    pfds[i].fd = -1;
                    --open_fds;
                }
            }
        }
    }
    if (pfds[0].fd >= 0) ::close(pfds[0].fd);
    if (pfds[1].fd >= 0) ::close(pfds[1].fd);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        // retry on EINTR
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
#endif
}

Quat look_at_quat(Float3 pos, Float3 target) {
    Vec3 fwd = normalize(Vec3(target) - Vec3(pos));
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    Vec3 right = normalize(cross(fwd, up));
    Vec3 cam_up = cross(right, fwd);
    Vec3 z = -fwd;
    const float m00 = right.x, m01 = cam_up.x, m02 = z.x;
    const float m10 = right.y, m11 = cam_up.y, m12 = z.y;
    const float m20 = right.z, m21 = cam_up.z, m22 = z.z;
    const float tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

void build_validation_scene(ecs::World& world,
                            assets::AssetRegistry& assets_reg,
                            uint64_t& out_vt_asset_id) {
    assets::MeshData sphere_mesh = assets::make_sphere_mesh(20u, 32u);
    assets::MeshData plane_mesh = assets::make_plane_mesh(20.0f, 8u);
    assets::MeshData cube_mesh = assets::make_cube_mesh();

    const uint64_t sphere_id = assets_reg.register_mesh("hwval_sphere", std::move(sphere_mesh));
    const uint64_t plane_id = assets_reg.register_mesh("hwval_plane", std::move(plane_mesh));
    const uint64_t cube_id = assets_reg.register_mesh("hwval_cube", std::move(cube_mesh));
    out_vt_asset_id = 0x56540001ULL;

    // Camera
    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 3.2f, 7.5f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 0.6f, 0.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 200.0f, true});
    }

    // Directional Sun
    {
        const ecs::Entity sun = world.create_entity();
        ecs::TransformComponent tf{};
        tf.rotation = look_at_quat({5.0f, 10.0f, 4.0f}, {0.0f, 0.0f, 0.0f});
        tf.dirty = true;
        world.add_component(sun, tf);
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.4f, -1.0f, -0.3f};
        dl.color = {1.0f, 0.95f, 0.88f};
        dl.intensity = 3.2f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }

    // Local point light
    {
        const ecs::Entity pl = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {-2.5f, 2.4f, 2.0f};
        tf.dirty = true;
        world.add_component(pl, tf);
        ecs::PointLightComponent plc{};
        plc.color = {0.35f, 0.72f, 1.0f};
        plc.intensity = 12.0f;
        plc.range = 16.0f;
        plc.cast_shadows = false;
        world.add_component(pl, plc);
    }

    // Ground plane
    {
        const ecs::Entity g = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 0.0f, 0.0f};
        tf.dirty = true;
        world.add_component(g, tf);
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = plane_id;
        world.add_component(g, mr);
        ecs::MaterialComponent mat{};
        mat.base_color = {0.42f, 0.45f, 0.50f, 1.0f};
        mat.roughness = 0.65f;
        mat.metallic = 0.05f;
        mat.virtual_tex_id = out_vt_asset_id;
        world.add_component(g, mat);
    }

    // Glossy sphere (exercises VGeo + RT reflections + RT shadows)
    {
        const ecs::Entity sp = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 1.35f, 0.0f};
        tf.dirty = true;
        world.add_component(sp, tf);
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = sphere_id;
        world.add_component(sp, mr);
        ecs::MaterialComponent mat{};
        mat.base_color = {0.90f, 0.76f, 0.42f, 1.0f};
        mat.metallic = 0.85f;
        mat.roughness = 0.18f;
        world.add_component(sp, mat);
    }

    // Emissive accent cube
    {
        const ecs::Entity cb = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {2.4f, 0.9f, -0.8f};
        tf.dirty = true;
        world.add_component(cb, tf);
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = cube_id;
        world.add_component(cb, mr);
        ecs::MaterialComponent mat{};
        mat.base_color = {0.25f, 0.78f, 0.95f, 1.0f};
        mat.roughness = 0.35f;
        mat.emissive = 1.6f;
        world.add_component(cb, mat);
    }

    ecs::propagate_transforms(world);
}

bool image_has_non_black_pixels(const std::vector<uint8_t>& rgba8) noexcept {
    uint64_t sum = 0ULL;
    for (size_t i = 0; i + 3u < rgba8.size(); i += 4u) {
        sum += static_cast<uint64_t>(rgba8[i]) +
               static_cast<uint64_t>(rgba8[i + 1u]) +
               static_cast<uint64_t>(rgba8[i + 2u]);
    }
    return sum > 1000ULL;
}

} // namespace

STRATUM_TEST(EnumerateDevicesAndAccurateCapabilities) {
    std::string vvl_dir;
    const bool have_vvl = ensure_host_vvl_layer_path(vvl_dir);

    auto enum_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(enum_res.has_value());
    if (!enum_res) return;

    const auto& devices = *enum_res;
    STRATUM_EXPECT_FALSE(devices.empty());

    uint32_t eligible_count = 0u;
    for (const auto& d : devices) {
        std::printf("  [GPU%u] %s | type=%s | vendor=0x%04X (%s) | driver=%s (%s) | vk=%s | conf=%s | vram=%.1f MiB | hw=%s | eligible=%s\n",
                    d.index,
                    d.device_name.c_str(),
                    d.device_type_name.c_str(),
                    d.vendor_id,
                    d.vendor_name.c_str(),
                    d.driver_name.c_str(),
                    d.driver_info.c_str(),
                    d.api_version.c_str(),
                    d.conformance_version.c_str(),
                    static_cast<double>(d.dedicated_vram_bytes) / (1024.0 * 1024.0),
                    d.hardware_accelerated ? "true" : "false",
                    d.meets_minimum_requirements ? "true" : "false");

        STRATUM_EXPECT_FALSE(d.device_name.empty());
        STRATUM_EXPECT_FALSE(d.driver_name.empty());
        STRATUM_EXPECT_FALSE(d.driver_info.empty());
        STRATUM_EXPECT_FALSE(d.api_version.empty());
        STRATUM_EXPECT_EQ(d.hardware_accelerated,
                          d.device_type != static_cast<uint32_t>(rhi::VulkanDeviceType::Cpu));
        if (d.hardware_accelerated) {
            STRATUM_EXPECT_TRUE(d.dedicated_vram_bytes > 64ULL * 1024ULL * 1024ULL);
            STRATUM_EXPECT_NE(d.conformance_version, std::string("0.0.0.0"));
        }
        if (d.meets_minimum_requirements) {
            ++eligible_count;
        }
    }
    STRATUM_EXPECT_TRUE(eligible_count > 0u);
    std::printf("  [VVL] available=%s layer_dir=%s\n", have_vvl ? "true" : "false",
                vvl_dir.empty() ? "<system>" : vvl_dir.c_str());

    // Verify probe_vulkan_backend() reports real total DEVICE_LOCAL VRAM & accurate hardware_accelerated
    const rhi::RhiBackendInfo vk_probe = rhi::probe_vulkan_backend();
    STRATUM_EXPECT_TRUE(vk_probe.compiled_in);
    STRATUM_EXPECT_TRUE(vk_probe.runtime_available);
    STRATUM_EXPECT_FALSE(vk_probe.caps.driver_info.empty());
    // Ensure driver_info no longer prints raw "Vendor 0x..." hex fallback
    STRATUM_EXPECT_EQ(vk_probe.caps.driver_info.find("Vendor 0x"), std::string::npos);
    if (vk_probe.caps.hardware_accelerated) {
        STRATUM_EXPECT_TRUE(vk_probe.caps.dedicated_vram_bytes > 64ULL * 1024ULL * 1024ULL);
    }

    // Verify VkRhiBackend::init() reports total DEVICE_LOCAL VRAM (NOT ~8 MiB slab allocated bytes!)
    {
        rhi::VkRhiBackend backend;
        rhi::RhiDeviceConfig dcfg{};
        dcfg.preferred_backend = rhi::RhiBackendKind::Vulkan;
        dcfg.headless = true;
        dcfg.width = 64u;
        dcfg.height = 64u;
        auto st = backend.init(dcfg);
        STRATUM_EXPECT_TRUE(st.has_value());
        if (st) {
            STRATUM_EXPECT_EQ(backend.capabilities().dedicated_vram_bytes,
                              backend.renderer().context().dedicated_vram_bytes());
            if (backend.capabilities().hardware_accelerated) {
                STRATUM_EXPECT_TRUE(backend.capabilities().dedicated_vram_bytes > 64ULL * 1024ULL * 1024ULL);
            }
        }
        backend.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(InvalidGpuSelectorReturnsExplicitError) {
    // 1. Direct VkContext with out-of-range GPU index
    {
        rhi::VkContext ctx;
        rhi::VkContextConfig cfg{};
        cfg.device_selection.gpu_index = 99;
        auto st = ctx.init(cfg);
        STRATUM_EXPECT_FALSE(st.has_value());
        if (!st) {
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::NotFound);
        }
        ctx.shutdown();
    }

    // 2. Renderer with backend=Auto + unmatched selector MUST NOT silently fall back to another GPU/OpenGL/Software!
    {
        render::Renderer ren;
        render::RendererConfig rcfg{};
        rcfg.backend = rhi::RhiBackendKind::Auto;
        rcfg.headless = true;
        rcfg.width = 64u;
        rcfg.height = 64u;
        rcfg.device_selection.name_substr = "NonExistentGpuXYZ_99999";
        auto st = ren.init(rcfg);
        STRATUM_EXPECT_FALSE(st.has_value());
        if (!st) {
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::NotFound);
        }
        ren.shutdown();
    }

    // 3. Env var STRATUM_VK_DEVICE with unmatched vendor MUST fail explicitly
    {
        ScopedEnvVar ev("STRATUM_VK_DEVICE", "vendor=0xDEAD");
        render::Renderer ren;
        render::RendererConfig rcfg{};
        rcfg.backend = rhi::RhiBackendKind::Auto;
        rcfg.headless = true;
        rcfg.width = 64u;
        rcfg.height = 64u;
        auto st = ren.init(rcfg);
        STRATUM_EXPECT_FALSE(st.has_value());
        if (!st) {
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::NotFound);
        }
        ren.shutdown();
    }

    // 4. Env var STRATUM_VK_DEVICE=auto + STRATUM_VK_GPU_TYPE=auto is treated as empty auto-selection
    {
        ScopedEnvVar ev1("STRATUM_VK_DEVICE", "auto");
        ScopedEnvVar ev2("STRATUM_VK_GPU_TYPE", "  auto  ");
        render::Renderer ren;
        render::RendererConfig rcfg{};
        rcfg.backend = rhi::RhiBackendKind::Auto;
        rcfg.headless = true;
        rcfg.width = 64u;
        rcfg.height = 64u;
        auto st = ren.init(rcfg);
        STRATUM_EXPECT_TRUE(st.has_value());
        ren.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(MultiGpuProgrammaticSwitchingAndHonestFeatureReportUnderSyncVal) {
    std::string vvl_dir;
    const bool have_vvl = ensure_host_vvl_layer_path(vvl_dir);

    auto enum_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(enum_res.has_value());
    if (!enum_res) return;

    TempDirGuard tmp("multigpu");

    uint32_t validated_gpus = 0u;
    for (const rhi::VulkanDeviceSummary& dev : *enum_res) {
        if (!dev.meets_minimum_requirements) {
            continue;
        }
        ++validated_gpus;

        const std::filesystem::path gpu_cache_dir = tmp.dir / ("pcache_gpu" + std::to_string(dev.index));

        ecs::World world;
        assets::AssetRegistry assets_reg;
        uint64_t vt_asset_id = 0ULL;
        build_validation_scene(world, assets_reg, vt_asset_id);

        // Pass A: Full P3 stack under Khronos VVL + Sync Validation on this specific GPU (cold cache)
        {
            render::Renderer ren;
            render::RendererConfig rcfg = render::RendererConfig::p3_defaults();
            rcfg.backend = rhi::RhiBackendKind::Vulkan;
            rcfg.headless = true;
            rcfg.width = 256u;
            rcfg.height = 144u;
            rcfg.device_selection.gpu_index = static_cast<int32_t>(dev.index);
            rcfg.enable_validation = have_vvl;
            rcfg.require_validation = have_vvl;
            rcfg.enable_sync_validation = have_vvl;
            rcfg.enable_pipeline_cache = true;
            rcfg.pipeline_cache_dir = gpu_cache_dir;

            auto ist = ren.init(rcfg);
            STRATUM_EXPECT_TRUE(ist.has_value());
            if (!ist) {
                std::fprintf(stderr, "Renderer::init failed on GPU%u (%s): %s\n",
                             dev.index, dev.device_name.c_str(), ist.error().message.c_str());
                continue;
            }

            // Register a real 8K procedural VT so VT feedback & streaming exercise live paths
            if (ren.context().has_fragment_stores_and_atomics()) {
                assets::ProceduralVirtualTextureSource vt_src{};
                vt_src.virtual_width = 8192u;
                vt_src.virtual_height = 8192u;
                vt_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
                auto vt_reg = ren.register_procedural_virtual_texture(vt_asset_id, vt_src, 2.0f);
                STRATUM_EXPECT_TRUE(vt_reg.has_value());
            }

            for (uint32_t f = 0u; f < 3u; ++f) {
                auto fres = ren.render_world(world, assets_reg);
                STRATUM_EXPECT_TRUE(fres.has_value());
            }
            render::FrameStats stats{};
            STRATUM_EXPECT_TRUE(ren.flush_and_readback_stats(stats).has_value());

            std::vector<uint8_t> rgba8;
            uint32_t rw = 0u, rh = 0u;
            STRATUM_EXPECT_TRUE(ren.readback_ldr_rgba8(rgba8, rw, rh).has_value());
            STRATUM_EXPECT_EQ(rw, 256u);
            STRATUM_EXPECT_EQ(rh, 144u);
            STRATUM_EXPECT_TRUE(image_has_non_black_pixels(rgba8));

            const rhi::HardwareFeatureReport rep = ren.hardware_feature_report();
            STRATUM_EXPECT_EQ(rep.backend, std::string("vulkan"));
            STRATUM_EXPECT_TRUE(rep.vulkan_active);
            STRATUM_EXPECT_TRUE(rep.selected_device.has_value());
            if (rep.selected_device) {
                STRATUM_EXPECT_EQ(rep.selected_device->index, dev.index);
                STRATUM_EXPECT_EQ(rep.selected_device->device_name, dev.device_name);
                STRATUM_EXPECT_EQ(rep.selected_device->vendor_id, dev.vendor_id);
                STRATUM_EXPECT_EQ(rep.selected_device->dedicated_vram_bytes, dev.dedicated_vram_bytes);
                STRATUM_EXPECT_EQ(rep.selected_device->driver_name, dev.driver_name);
            }
            STRATUM_EXPECT_EQ(rep.features.size(), 13u);

            // Track-by-track honesty assertions
            const auto* f_mesh = rep.find_feature(rhi::kFeatureMeshShader);
            STRATUM_EXPECT_TRUE(f_mesh != nullptr);
            if (f_mesh) {
                STRATUM_EXPECT_EQ(f_mesh->hardware_supported, dev.has_mesh_shader);
                STRATUM_EXPECT_EQ(f_mesh->state(),
                                  dev.has_mesh_shader ? rhi::FeatureState::Active : rhi::FeatureState::FallbackActive);
            }

            const auto* f_rq = rep.find_feature(rhi::kFeatureRayQuery);
            STRATUM_EXPECT_TRUE(f_rq != nullptr);
            if (f_rq) {
                const bool hw_rq = dev.has_acceleration_structure && dev.has_ray_query;
                STRATUM_EXPECT_EQ(f_rq->hardware_supported, hw_rq);
                STRATUM_EXPECT_EQ(f_rq->state(), hw_rq ? rhi::FeatureState::Active : rhi::FeatureState::FallbackActive);
            }

            const auto* f_rtp = rep.find_feature(rhi::kFeatureRtPipeline);
            STRATUM_EXPECT_TRUE(f_rtp != nullptr);
            if (f_rtp) {
                const bool hw_rtp = dev.has_acceleration_structure && dev.has_ray_tracing_pipeline;
                STRATUM_EXPECT_EQ(f_rtp->hardware_supported, hw_rtp);
                STRATUM_EXPECT_EQ(f_rtp->state(), hw_rtp ? rhi::FeatureState::Active : rhi::FeatureState::FallbackActive);
            }

            // Sparse residency MUST honestly report active=false & physical_tile_atlas (never claim live sparse paging!)
            const auto* f_sparse = rep.find_feature(rhi::kFeatureSparseResidency2D);
            STRATUM_EXPECT_TRUE(f_sparse != nullptr);
            if (f_sparse) {
                STRATUM_EXPECT_FALSE(f_sparse->active);
                STRATUM_EXPECT_TRUE(f_sparse->fallback_active);
                STRATUM_EXPECT_EQ(f_sparse->state(), rhi::FeatureState::FallbackActive);
                if (dev.has_fragment_stores_and_atomics) {
                    STRATUM_EXPECT_EQ(f_sparse->active_path, std::string("physical_tile_atlas"));
                    STRATUM_EXPECT_EQ(rep.vt_active_mode, std::string("physical_tile_atlas"));
                    if (dev.has_sparse_residency_image2d) {
                        STRATUM_EXPECT_TRUE(rep.sparse_probe_verified);
                    }
                }
            }

            const auto* f_frag = rep.find_feature(rhi::kFeatureFragmentStores);
            STRATUM_EXPECT_TRUE(f_frag != nullptr);
            if (f_frag) {
                STRATUM_EXPECT_EQ(f_frag->hardware_supported, dev.has_fragment_stores_and_atomics);
                STRATUM_EXPECT_EQ(f_frag->state(),
                                  dev.has_fragment_stores_and_atomics ? rhi::FeatureState::Active
                                                                      : rhi::FeatureState::FallbackActive);
            }

            const auto* f_bindless = rep.find_feature(rhi::kFeatureDescriptorIndexing);
            STRATUM_EXPECT_TRUE(f_bindless != nullptr);
            if (f_bindless) {
                STRATUM_EXPECT_EQ(f_bindless->hardware_supported, dev.has_bindless_textures);
                STRATUM_EXPECT_EQ(f_bindless->state(),
                                  dev.has_bindless_textures ? rhi::FeatureState::Active
                                                            : rhi::FeatureState::FallbackActive);
            }

            const auto* f_ts = rep.find_feature(rhi::kFeatureTimestamps);
            STRATUM_EXPECT_TRUE(f_ts != nullptr);
            if (f_ts) {
                STRATUM_EXPECT_EQ(f_ts->hardware_supported, dev.has_timestamps);
                STRATUM_EXPECT_EQ(f_ts->active, dev.has_timestamps);
            }

            const auto* f_dr = rep.find_feature(rhi::kFeatureDynamicRenderingSync2);
            STRATUM_EXPECT_TRUE(f_dr != nullptr && f_dr->state() == rhi::FeatureState::Active);

            const auto* f_pc = rep.find_feature(rhi::kFeaturePipelineCache);
            STRATUM_EXPECT_TRUE(f_pc != nullptr && f_pc->state() == rhi::FeatureState::Active);
            if (f_pc) {
                STRATUM_EXPECT_EQ(f_pc->active_path, std::string("cold"));
            }

            const auto* f_sv = rep.find_feature(rhi::kFeatureSyncValidation);
            STRATUM_EXPECT_TRUE(f_sv != nullptr);
            if (f_sv && have_vvl) {
                STRATUM_EXPECT_EQ(f_sv->state(), rhi::FeatureState::Active);
                STRATUM_EXPECT_EQ(f_sv->active_path, std::string("khronos_sync_validation"));
            }

            // JSON round-trip of live GPU report
            auto rep_rt = rhi::parse_hardware_feature_report_json(rhi::to_json(rep, 2));
            STRATUM_EXPECT_TRUE(rep_rt.has_value() && *rep_rt == rep);

            // Strict 0 VVL errors & 0 SyncVal hazards!
            const rhi::ValidationReport vrep = ren.context().validation_report();
            if (have_vvl) {
                STRATUM_EXPECT_TRUE(vrep.validation_enabled);
                STRATUM_EXPECT_TRUE(vrep.sync_validation_enabled);
            }
            STRATUM_EXPECT_EQ(vrep.error_count, 0ULL);
            STRATUM_EXPECT_EQ(vrep.sync_error_count, 0ULL);
            if (vrep.error_count > 0ULL || vrep.sync_error_count > 0ULL) {
                std::fprintf(stderr, "VVL failure on GPU%u (%s): %s\n",
                             dev.index, dev.device_name.c_str(), ren.context().last_validation_error().c_str());
            }

            // Pass B: Forced fallback transitions on the SAME GPU under SyncVal
            {
                render::RendererConfig fb_cfg = rcfg;
                fb_cfg.prefer_mesh_shaders = false;
                fb_cfg.enable_ray_tracing = false;
                fb_cfg.upscaler_backend = render::UpscalerBackend::Dlss;
                STRATUM_EXPECT_TRUE(ren.set_config(fb_cfg).has_value());
                auto fres = ren.render_world(world, assets_reg);
                STRATUM_EXPECT_TRUE(fres.has_value());
                STRATUM_EXPECT_TRUE(ren.flush_and_readback_stats(stats).has_value());

                const rhi::HardwareFeatureReport fb_rep = ren.hardware_feature_report();
                const auto* fm = fb_rep.find_feature(rhi::kFeatureMeshShader);
                STRATUM_EXPECT_TRUE(fm != nullptr);
                if (fm) {
                    STRATUM_EXPECT_EQ(fm->state(), rhi::FeatureState::FallbackActive);
                    STRATUM_EXPECT_EQ(fm->active_path, std::string("compute_indirect_fallback"));
                }
                const auto* frq2 = fb_rep.find_feature(rhi::kFeatureRayQuery);
                STRATUM_EXPECT_TRUE(frq2 != nullptr);
                if (frq2) {
                    STRATUM_EXPECT_FALSE(frq2->requested);
                    STRATUM_EXPECT_FALSE(frq2->active);
                    STRATUM_EXPECT_FALSE(frq2->fallback_active);
                }
                const auto* fup = fb_rep.find_feature(rhi::kFeatureUpscaler);
                STRATUM_EXPECT_TRUE(fup != nullptr);
                if (fup && dev.vendor_id != 0x10DEu) {
                    // On non-NVIDIA GPUs (e.g., AMD RADV), DLSS MUST honestly fall back to NativeTSR!
                    STRATUM_EXPECT_EQ(fup->state(), rhi::FeatureState::FallbackActive);
                    STRATUM_EXPECT_EQ(fup->active_path, std::string("native_tsr_fallback"));
                }

                // Switch upscaler explicitly to NativeTsr -> Active (no fallback!)
                fb_cfg.upscaler_backend = render::UpscalerBackend::NativeTsr;
                STRATUM_EXPECT_TRUE(ren.set_config(fb_cfg).has_value());
                const rhi::HardwareFeatureReport tsr_rep = ren.hardware_feature_report();
                const auto* ftsr = tsr_rep.find_feature(rhi::kFeatureUpscaler);
                STRATUM_EXPECT_TRUE(ftsr != nullptr && ftsr->state() == rhi::FeatureState::Active);

                // RT reflections ONLY (rt_shadows=false, rt_gi=false): ray_query MUST NOT report Active!
                render::RendererConfig rt_refl_only = rcfg;
                rt_refl_only.enable_ray_tracing = true;
                rt_refl_only.rt_shadows = false;
                rt_refl_only.rt_gi = false;
                rt_refl_only.rt_reflections = true;
                STRATUM_EXPECT_TRUE(ren.set_config(rt_refl_only).has_value());
                const rhi::HardwareFeatureReport refl_rep = ren.hardware_feature_report();
                const auto* frq_off = refl_rep.find_feature(rhi::kFeatureRayQuery);
                STRATUM_EXPECT_TRUE(frq_off != nullptr);
                if (frq_off) {
                    STRATUM_EXPECT_FALSE(frq_off->requested);
                    STRATUM_EXPECT_FALSE(frq_off->active);
                    STRATUM_EXPECT_FALSE(frq_off->fallback_active);
                    STRATUM_EXPECT_EQ(frq_off->state(),
                                      (dev.has_acceleration_structure && dev.has_ray_query)
                                          ? rhi::FeatureState::SupportedInactive
                                          : rhi::FeatureState::Unsupported);
                }
                const auto* frtp_on = refl_rep.find_feature(rhi::kFeatureRtPipeline);
                STRATUM_EXPECT_TRUE(frtp_on != nullptr);
                if (frtp_on) {
                    const bool hw_rtp = dev.has_acceleration_structure && dev.has_ray_tracing_pipeline;
                    STRATUM_EXPECT_TRUE(frtp_on->requested);
                    STRATUM_EXPECT_EQ(frtp_on->state(),
                                      hw_rtp ? rhi::FeatureState::Active : rhi::FeatureState::FallbackActive);
                    if (!hw_rtp) {
                        STRATUM_EXPECT_EQ(frtp_on->active_path, std::string("ssr_ibl_fallback"));
                    }
                }

                const rhi::ValidationReport vrep2 = ren.context().validation_report();
                STRATUM_EXPECT_EQ(vrep2.error_count, 0ULL);
                STRATUM_EXPECT_EQ(vrep2.sync_error_count, 0ULL);
            }

            ren.shutdown();
            // Verify VkContext::shutdown() reset capability & validation flags!
            STRATUM_EXPECT_FALSE(ren.context().has_fill_mode_non_solid());
            STRATUM_EXPECT_FALSE(ren.context().has_timeline_semaphore());
            STRATUM_EXPECT_FALSE(ren.context().has_timestamps());
            STRATUM_EXPECT_FALSE(ren.context().validation_enabled());
            STRATUM_EXPECT_FALSE(ren.context().validation_required());
            STRATUM_EXPECT_FALSE(ren.context().sync_validation_enabled());
            STRATUM_EXPECT_FALSE(ren.context().best_practices_enabled());
            STRATUM_EXPECT_FALSE(ren.context().gpu_assisted_enabled());
        }

        // Pass C: Warm pipeline cache verification + disabled pipeline cache check on the same GPU
        {
            render::Renderer ren_warm;
            render::RendererConfig wcfg{};
            wcfg.backend = rhi::RhiBackendKind::Vulkan;
            wcfg.headless = true;
            wcfg.width = 64u;
            wcfg.height = 64u;
            wcfg.device_selection.gpu_index = static_cast<int32_t>(dev.index);
            wcfg.enable_validation = have_vvl;
            wcfg.require_validation = have_vvl;
            wcfg.enable_sync_validation = have_vvl;
            wcfg.enable_pipeline_cache = true;
            wcfg.pipeline_cache_dir = gpu_cache_dir;

            STRATUM_EXPECT_TRUE(ren_warm.init(wcfg).has_value());
            const rhi::HardwareFeatureReport wrep = ren_warm.hardware_feature_report();
            const auto* fpc = wrep.find_feature(rhi::kFeaturePipelineCache);
            STRATUM_EXPECT_TRUE(fpc != nullptr && fpc->state() == rhi::FeatureState::Active);
            if (fpc) {
                STRATUM_EXPECT_EQ(fpc->active_path, std::string("warm"));
            }
            STRATUM_EXPECT_EQ(ren_warm.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(ren_warm.context().validation_sync_error_count(), 0ULL);
            ren_warm.shutdown();

            render::Renderer ren_nocache;
            wcfg.enable_pipeline_cache = false;
            wcfg.enable_upscaling = false;
            STRATUM_EXPECT_TRUE(ren_nocache.init(wcfg).has_value());
            const rhi::HardwareFeatureReport ncrep = ren_nocache.hardware_feature_report();
            const auto* fnc = ncrep.find_feature(rhi::kFeaturePipelineCache);
            STRATUM_EXPECT_TRUE(fnc != nullptr);
            if (fnc) {
                STRATUM_EXPECT_EQ(fnc->state(), rhi::FeatureState::SupportedInactive);
                STRATUM_EXPECT_EQ(fnc->active_path, std::string("disabled"));
            }
            const auto* fup_off = ncrep.find_feature(rhi::kFeatureUpscaler);
            STRATUM_EXPECT_TRUE(fup_off != nullptr);
            if (fup_off) {
                STRATUM_EXPECT_FALSE(fup_off->requested);
                STRATUM_EXPECT_FALSE(fup_off->active);
                STRATUM_EXPECT_FALSE(fup_off->fallback_active);
                STRATUM_EXPECT_EQ(fup_off->state(), rhi::FeatureState::SupportedInactive);
                STRATUM_EXPECT_EQ(fup_off->active_path, std::string("inactive"));
            }
            ren_nocache.shutdown();
        }
    }

    STRATUM_EXPECT_TRUE(validated_gpus > 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(CliInfoAndMcpRenderCapabilities) {
    std::string vvl_dir;
    const bool have_vvl = ensure_host_vvl_layer_path(vvl_dir);

    auto enum_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(enum_res.has_value());
    if (!enum_res) return;

    // 1. CLI `stratum info --json` and `stratum info --gpu <idx> --json`
    const std::filesystem::path cli = find_stratum_cli_path();
    STRATUM_EXPECT_FALSE(cli.empty());
    if (!cli.empty()) {
        std::string out_json, err_txt;
        const int rc = run_process_capture({cli.string(), "info", "--json"}, &out_json, &err_txt);
        STRATUM_EXPECT_EQ(rc, 0);
        auto parsed = scene::parse_json(out_json);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            const auto* vdevs = parsed->find("vulkan_devices");
            STRATUM_EXPECT_TRUE(vdevs != nullptr && vdevs->is_array() &&
                                vdevs->array_val.size() == enum_res->size());
            const auto* sel = parsed->find("selected_gpu");
            STRATUM_EXPECT_TRUE(sel != nullptr && sel->is_object());
            const auto* vl = parsed->find("validation_layers");
            STRATUM_EXPECT_TRUE(vl != nullptr && vl->is_object());
            if (vl && have_vvl) {
                STRATUM_EXPECT_TRUE(vl->find("validation_layer_available")->bool_val);
                STRATUM_EXPECT_TRUE(vl->find("sync_validation_available")->bool_val);
            }
            STRATUM_EXPECT_TRUE(parsed->find("upscaler_probe") != nullptr);
            const auto* hfr = parsed->find("hardware_feature_report");
            STRATUM_EXPECT_TRUE(hfr != nullptr && hfr->is_object());
            if (hfr && hfr->find("features")) {
                STRATUM_EXPECT_EQ(hfr->find("features")->array_val.size(), 13u);
            }
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed->find("live_bytes")->number_val), 0ULL);
        }

        // Per-GPU selection via `stratum info --gpu <idx> --json`
        for (const auto& dev : *enum_res) {
            if (!dev.meets_minimum_requirements) continue;
            std::string gpu_out, gpu_err;
            const int grc = run_process_capture(
                {cli.string(), "info", "--gpu", std::to_string(dev.index), "--json"},
                &gpu_out, &gpu_err);
            STRATUM_EXPECT_EQ(grc, 0);
            auto gp = scene::parse_json(gpu_out);
            STRATUM_EXPECT_TRUE(gp.has_value() && gp->is_object());
            if (gp && gp->find("selected_gpu") && gp->find("selected_gpu")->is_object()) {
                const auto* sg = gp->find("selected_gpu");
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(sg->find("index")->number_val), dev.index);
                STRATUM_EXPECT_EQ(sg->find("device_name")->string_val, dev.device_name);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sg->find("dedicated_vram_bytes")->number_val),
                                  dev.dedicated_vram_bytes);
            }
        }

        // Hex vendor IDs without 0x prefix (e.g. vendor=1002, vendor=10de) MUST match by hex vendor_id!
        for (const auto& dev : *enum_res) {
            if (!dev.meets_minimum_requirements) continue;
            if (dev.vendor_id != 0x10DEu && dev.vendor_id != 0x1002u) continue;
            const std::string hex_spec = (dev.vendor_id == 0x10DEu) ? "vendor=10de" : "vendor=1002";
            std::string v_out, v_err;
            const int vrc = run_process_capture(
                {cli.string(), "info", "--gpu", hex_spec, "--json"}, &v_out, &v_err);
            STRATUM_EXPECT_EQ(vrc, 0);
            auto vp = scene::parse_json(v_out);
            STRATUM_EXPECT_TRUE(vp.has_value() && vp->is_object());
            if (vp && vp->find("selected_gpu") && vp->find("selected_gpu")->is_object()) {
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(vp->find("selected_gpu")->find("vendor_id")->number_val),
                                  dev.vendor_id);
            }
        }

        // Invalid `--gpu` selectors (unmatched name, bare "0x", overflowing index) MUST return non-zero exit code!
        for (const char* bad_sel : {"NonExistentGpuXYZ999", "0x", "999999999999999999999", "0,auto"}) {
            std::string bad_out, bad_err;
            const int bad_rc = run_process_capture(
                {cli.string(), "info", "--gpu", bad_sel, "--json"},
                &bad_out, &bad_err);
            STRATUM_EXPECT_NE(bad_rc, 0);
        }

        // STRATUM_VK_DEVICE=auto + STRATUM_VK_GPU_TYPE=auto MUST succeed cleanly in `stratum info --json`
        {
            ScopedEnvVar ev1("STRATUM_VK_DEVICE", "auto");
            ScopedEnvVar ev2("STRATUM_VK_GPU_TYPE", "auto");
            std::string auto_out, auto_err;
            const int auto_rc = run_process_capture(
                {cli.string(), "info", "--json"}, &auto_out, &auto_err);
            STRATUM_EXPECT_EQ(auto_rc, 0);
        }
    }

    // 2. MCP `render.capabilities` tool with live Vulkan GPU backend across every GPU
    {
        mcp::AuthoringSession sess;
        sess.set_gpu_backend(mcp::create_vulkan_mcp_backend());
        mcp::AuthoringSessionConfig scfg{};
        scfg.allow_missing_scene = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        for (const auto& dev : *enum_res) {
            if (!dev.meets_minimum_requirements) continue;
            scene::JsonValue args = scene::JsonValue::make_object();
            args.set("gpu", std::to_string(dev.index));
            args.set("p3_all", true);
            args.set("prefer_mesh_shaders", false);
            args.set("enable_sync_validation", have_vvl);

            auto res = sess.call_tool("render.capabilities", args);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_EQ(res->find("active_backend")->string_val, std::string("vulkan"));
                STRATUM_EXPECT_TRUE(res->find("vulkan_active")->bool_val);
                STRATUM_EXPECT_EQ(res->find("vulkan_devices")->array_val.size(), enum_res->size());
                const auto* sd = res->find("selected_device");
                STRATUM_EXPECT_TRUE(sd != nullptr && sd->is_object());
                if (sd) {
                    STRATUM_EXPECT_EQ(static_cast<uint32_t>(sd->find("index")->number_val), dev.index);
                    STRATUM_EXPECT_EQ(sd->find("device_name")->string_val, dev.device_name);
                }
                // rhi_backends Vulkan entry MUST stay synced with selected_device (e.g. GPU1)!
                const auto* rbs = res->find("rhi_backends");
                STRATUM_EXPECT_TRUE(rbs != nullptr && rbs->is_array());
                if (rbs && rbs->is_array()) {
                    bool found_vk_backend = false;
                    for (const auto& rb : rbs->array_val) {
                        if (rb.is_object() && rb.find("name") && rb.find("name")->string_val == "vulkan") {
                            found_vk_backend = true;
                            STRATUM_EXPECT_EQ(rb.find("device_name")->string_val, dev.device_name);
                            STRATUM_EXPECT_EQ(static_cast<uint64_t>(rb.find("dedicated_vram_bytes")->number_val),
                                              dev.dedicated_vram_bytes);
                        }
                    }
                    STRATUM_EXPECT_TRUE(found_vk_backend);
                }
                const auto* hfr = res->find("hardware_feature_report");
                STRATUM_EXPECT_TRUE(hfr != nullptr && hfr->is_object());
                if (hfr && hfr->find("features")) {
                    STRATUM_EXPECT_EQ(hfr->find("features")->array_val.size(), 13u);
                }
                // prefer_mesh_shaders=false MUST show mesh_shader in fallback_features!
                const auto* fbs = res->find("fallback_features");
                bool found_mesh_fb = false;
                if (fbs && fbs->is_array()) {
                    for (const auto& f : fbs->array_val) {
                        if (f.string_val == "mesh_shader") found_mesh_fb = true;
                    }
                }
                STRATUM_EXPECT_TRUE(found_mesh_fb);
            }
        }

        // Invalid selector through MCP returns ErrorCode::NotFound
        scene::JsonValue bad_args = scene::JsonValue::make_object();
        bad_args.set("gpu", "99");
        auto bad_res = sess.call_tool("render.capabilities", bad_args);
        STRATUM_EXPECT_FALSE(bad_res.has_value());
        if (!bad_res) {
            STRATUM_EXPECT_EQ(bad_res.error().code, ErrorCode::NotFound);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(AetherCitadelLiveMultiGpuP3UnderSyncVal) {
    std::string vvl_dir;
    const bool have_vvl = ensure_host_vvl_layer_path(vvl_dir);

    const std::filesystem::path aether = find_aether_citadel_path();
    if (aether.empty()) {
        std::printf("  [SKIP] aether_citadel binary not built in this target\n");
        return;
    }

    auto enum_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(enum_res.has_value());
    if (!enum_res) return;

    TempDirGuard tmp("aether");

    // Enable strict VVL + Sync Validation for child Aether Citadel processes when host VVL is available
    ScopedEnvVar env_sync("STRATUM_VK_SYNC_VALIDATION", have_vvl ? "1" : nullptr);
    ScopedEnvVar env_req("STRATUM_REQUIRE_VK_VALIDATION", have_vvl ? "1" : nullptr);

    for (const auto& dev : *enum_res) {
        if (!dev.meets_minimum_requirements) continue;

        const std::filesystem::path report_path =
            tmp.dir / ("aether_gpu" + std::to_string(dev.index) + "_report.json");
        std::string out_txt, err_txt;
        const int rc = run_process_capture({
            aether.string(),
            "--headless",
            "--p3-all",
            "--gpu", std::to_string(dev.index),
            "--width", "320",
            "--height", "180",
            "--verify-completion",
            "--json-report", report_path.string()
        }, &out_txt, &err_txt);

        if (rc != 0) {
            std::fprintf(stderr, "aether_citadel FAILED on GPU%u (%s) rc=%d:\nSTDOUT:\n%s\nSTDERR:\n%s\n",
                         dev.index, dev.device_name.c_str(), rc, out_txt.c_str(), err_txt.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);

        std::ifstream ifs(report_path, std::ios::binary);
        STRATUM_EXPECT_TRUE(ifs.is_open());
        std::stringstream ss;
        ss << ifs.rdbuf();
        auto parsed = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("backend")->string_val, std::string("vulkan"));
            STRATUM_EXPECT_EQ(parsed->find("gpu_device")->string_val, dev.device_name);
            STRATUM_EXPECT_FALSE(parsed->find("gpu_driver")->string_val.empty());
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed->find("dedicated_vram_bytes")->number_val),
                              dev.dedicated_vram_bytes);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed->find("live_bytes")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed->find("vk_validation_errors")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed->find("vk_sync_errors")->number_val), 0ULL);
            if (have_vvl) {
                STRATUM_EXPECT_TRUE(parsed->find("vk_validation_enabled")->bool_val);
                STRATUM_EXPECT_TRUE(parsed->find("vk_sync_validation_enabled")->bool_val);
            }
            const auto* fsum = parsed->find("feature_summary");
            STRATUM_EXPECT_TRUE(fsum != nullptr && fsum->is_object());
            const auto* hfr = parsed->find("hardware_feature_report");
            STRATUM_EXPECT_TRUE(hfr != nullptr && hfr->is_object());
            if (hfr && hfr->find("features")) {
                STRATUM_EXPECT_EQ(hfr->find("features")->array_val.size(), 13u);
            }
            std::printf("  [AetherCitadel GPU%u] PASS | %s | driver=%s | vram=%.1f MiB | vvl_err=0 | sync_err=0 | live_bytes=0\n",
                        dev.index,
                        parsed->find("gpu_device")->string_val.c_str(),
                        parsed->find("gpu_driver")->string_val.c_str(),
                        static_cast<double>(dev.dedicated_vram_bytes) / (1024.0 * 1024.0));
        }
    }

    // Invalid GPU selector MUST fail explicitly in aether_citadel too!
    {
        std::string bad_out, bad_err;
        const int bad_rc = run_process_capture({
            aether.string(),
            "--headless",
            "--gpu", "NonExistentGpuXYZ999"
        }, &bad_out, &bad_err);
        STRATUM_EXPECT_NE(bad_rc, 0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
