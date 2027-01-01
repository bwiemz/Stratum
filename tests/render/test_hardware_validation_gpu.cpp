#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/hardware_validation.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"
#include "../support/vulkan_validation.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
using namespace stratum::render;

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
        dir = base / ("tmp_hw_val_gpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::filesystem::path find_cli_path() {
#if defined(STRATUM_CLI_PATH)
    const std::filesystem::path p(STRATUM_CLI_PATH);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
        return p;
    }
#endif
    return {};
}

#if defined(_WIN32)
std::string quote_win32_args(const std::vector<std::string>& args) {
    std::string cmd;
    for (size_t i = 0u; i < args.size(); ++i) {
        if (i > 0u) cmd.push_back(' ');
        const std::string& a = args[i];
        if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) {
            cmd += a;
        } else {
            cmd.push_back('"');
            for (char c : a) {
                if (c == '"') cmd += "\\\"";
                else cmd.push_back(c);
            }
            cmd.push_back('"');
        }
    }
    return cmd;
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
    HANDLE out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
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
    std::string cmdline = quote_win32_args(args);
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
        if (errno != EINTR) break;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

} // namespace

STRATUM_TEST(DualGpuMultiBackendValidationAndCrossGpuParityUnderSyncVal) {
    std::string vvl_dir;
    const bool have_vvl = test::ensure_validation_layer(true, &vvl_dir);

    auto enum_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(enum_res.has_value());
    if (!enum_res) return;

    uint32_t eligible_vk_gpus = 0u;
    for (const auto& d : *enum_res) {
        if (d.meets_minimum_requirements) {
            ++eligible_vk_gpus;
        }
    }
    STRATUM_EXPECT_TRUE(eligible_vk_gpus >= 1u);

    TempDirGuard tmp("dual_gpu_all");

    HardwareRenderValidationConfig cfg{};
    cfg.backend = "all";
    cfg.all_gpus = true;
    cfg.sync_validation = have_vvl;
    cfg.require_validation = have_vvl;
    cfg.strict = have_vvl;
    cfg.probe_optional_validation = true;
    cfg.run_cross_gpu_parity = true;
    cfg.verify_upscaler_recovery = true;
    cfg.width = 256u;
    cfg.height = 144u;
    cfg.save_captures_dir = tmp.dir / "captures";
#if defined(STRATUM_SOURCE_DIR)
    cfg.project_root = STRATUM_SOURCE_DIR;
#endif

    auto rep_res = run_hardware_render_validation(cfg);
    STRATUM_EXPECT_TRUE(rep_res.has_value());
    if (!rep_res) {
        std::fprintf(stderr, "run_hardware_render_validation failed: %s\n", rep_res.error().message.c_str());
        return;
    }

    const HardwareRenderValidationReport& rep = *rep_res;
    std::printf("  [HwValGPU] passed=%s | devices=%u/%u | features=%u/%u | vvl_err=%llu | sync_err=%llu | leaked=%lluB\n",
                rep.passed ? "true" : "false",
                rep.passed_devices, rep.total_devices,
                rep.passed_feature_runs, rep.total_feature_runs,
                static_cast<unsigned long long>(rep.total_vk_validation_errors),
                static_cast<unsigned long long>(rep.total_vk_sync_errors),
                static_cast<unsigned long long>(rep.leaked_bytes_after_teardown));

    for (const auto& d : rep.devices) {
        std::printf("    [%s] %s | %s | features=%u/%u | vvl_on=%s sync_on=%s | bp=%s gpuav=%s | leaked=%lluB\n",
                    d.passed ? "PASS" : "FAIL",
                    d.device_id.c_str(),
                    d.device_name.c_str(),
                    d.passed_features,
                    static_cast<uint32_t>(d.features.size()),
                    d.vk_validation_enabled ? "yes" : "no",
                    d.vk_sync_validation_enabled ? "yes" : "no",
                    d.validation_probe.best_practices_active ? "active" : "inactive",
                    d.validation_probe.gpu_assisted_active ? "active" : "inactive",
                    static_cast<unsigned long long>(d.leaked_bytes_after_teardown));
        const auto& ue = d.upscaler_evidence;
        std::printf("      upscaler: %s\n", rhi::to_json(ue, 0).c_str());
        STRATUM_EXPECT_FALSE(ue.any_failed());
        STRATUM_EXPECT_TRUE(ue.simulated_recovery.state == rhi::CheckState::Passed);
        if (d.backend == "vulkan") {
            // Only a real GPU counts as hardware. The stand-in that fails on purpose never counts as a vendor.
            const bool software_gpu = d.device_name.find("llvmpipe") != std::string::npos;
            STRATUM_EXPECT_TRUE(ue.hardware_fallback_image.state ==
                                (software_gpu ? rhi::CheckState::Unavailable : rhi::CheckState::Passed));
            STRATUM_EXPECT_TRUE(ue.hardware_fallback_image.detail.find("picture right") != std::string::npos);
            STRATUM_EXPECT_TRUE(ue.vendor_initialization.detail.find("hwval-dlss") == std::string::npos);
            for (const char* vendor : {"DLSS", "FSR", "XeSS"}) {
                STRATUM_EXPECT_TRUE(ue.vendor_initialization.detail.find(vendor) != std::string::npos);
            }
        } else {
            STRATUM_EXPECT_TRUE(ue.hardware_fallback_image.state == rhi::CheckState::Unavailable);
        }
        for (const auto& f : d.features) {
            if (!f.passed) {
                std::fprintf(stderr, "      [FAIL %s/%s] %s\n",
                             d.device_id.c_str(), f.feature_id.c_str(),
                             f.failure_reasons.empty() ? "unknown" : f.failure_reasons.front().c_str());
            }
        }
    }

    for (const auto& p : rep.cross_gpu_parity) {
        std::printf("    [PARITY %s] %s vs %s | avg_psnr=%.2f dB (min=%.2f dB) | avg_ssim=%.4f (min=%.4f)\n",
                    p.passed ? "PASS" : "FAIL",
                    p.device_a_id.c_str(), p.device_b_id.c_str(),
                    p.avg_psnr_db, p.min_psnr_db, p.avg_ssim, p.min_ssim);
        for (const auto& pf : p.features) {
            std::printf("      [%s] %-28s PSNR=%6.2f dB SSIM=%.4f MAE=%5.2f max=%u%s\n",
                        pf.passed ? "OK" : "FAIL",
                        pf.feature_id.c_str(),
                        pf.metrics.psnr_db, pf.metrics.ssim,
                        pf.metrics.mae, static_cast<unsigned>(pf.metrics.max_channel_diff),
                        pf.is_capability_divergent ? " [hw-divergent]" : "");
        }
    }

    STRATUM_EXPECT_TRUE(rep.passed);
    STRATUM_EXPECT_EQ(rep.total_vk_validation_errors, 0ULL);
    STRATUM_EXPECT_EQ(rep.total_vk_sync_errors, 0ULL);
    STRATUM_EXPECT_EQ(rep.leaked_bytes_after_teardown, 0ULL);
    STRATUM_EXPECT_EQ(rep.failed_devices, 0u);
    STRATUM_EXPECT_EQ(rep.failed_feature_runs, 0u);

    uint32_t vk_dev_count = 0u;
    bool saw_software = false;
    for (const auto& d : rep.devices) {
        STRATUM_EXPECT_TRUE(d.passed);
        STRATUM_EXPECT_EQ(d.features.size(), 9u);
        STRATUM_EXPECT_EQ(d.leaked_bytes_after_teardown, 0ULL);
        if (d.backend == "vulkan") {
            ++vk_dev_count;
            if (have_vvl) {
                STRATUM_EXPECT_TRUE(d.vk_validation_enabled);
                STRATUM_EXPECT_TRUE(d.vk_sync_validation_enabled);
                STRATUM_EXPECT_TRUE(d.validation_probe.best_practices_probed);
                STRATUM_EXPECT_TRUE(d.validation_probe.gpu_assisted_probed);
            }
            for (const auto& f : d.features) {
                STRATUM_EXPECT_TRUE(f.pixels.passed);
                STRATUM_EXPECT_TRUE(f.pixels.hdr_checked);
                STRATUM_EXPECT_EQ(f.pixels.nan_sample_count, 0ULL);
                STRATUM_EXPECT_EQ(f.pixels.inf_sample_count, 0ULL);
                STRATUM_EXPECT_FALSE(f.capture_path.empty());
                STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(f.capture_path));
            }
        } else if (d.backend == "software") {
            saw_software = true;
        }
    }
    STRATUM_EXPECT_EQ(vk_dev_count, eligible_vk_gpus);
    STRATUM_EXPECT_TRUE(saw_software);

    if (eligible_vk_gpus >= 2u) {
        STRATUM_EXPECT_TRUE(rep.cross_gpu_parity.size() >= 1u);
        for (const auto& p : rep.cross_gpu_parity) {
            STRATUM_EXPECT_TRUE(p.passed);
            STRATUM_EXPECT_EQ(p.features.size(), 9u);
            for (const auto& pf : p.features) {
                STRATUM_EXPECT_TRUE(pf.passed);
                STRATUM_EXPECT_FALSE(pf.diff_path.empty());
                STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(pf.diff_path));
            }
        }
    }

    // Strict JSON round-trip of full live multi-GPU report
    auto rt = parse_hardware_validation_report_json(to_json(rep, 2));
    STRATUM_EXPECT_TRUE(rt.has_value() && *rt == rep);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// What the flagship game runs for --verify-upscaler-hardware, with a scene of its own.
STRATUM_TEST(UpscalerCheckOnEachGpuSeesTheRightFallbackPicture) {
    const auto devices = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(devices.has_value() && !devices->empty());
    for (uint32_t i = 0u; devices && i < devices->size(); ++i) {
        rhi::VkDeviceSelection gpu{};
        gpu.gpu_index = static_cast<int32_t>(i);
        const auto e = verify_upscaler_on_gpu(gpu);
        STRATUM_EXPECT_TRUE(e.has_value());
        if (!e) continue;
        std::printf("    %s\n", e->hardware_fallback_image.detail.c_str());
        STRATUM_EXPECT_FALSE(e->any_failed());
        STRATUM_EXPECT_TRUE(e->hardware_fallback_image.detail.find("picture right") != std::string::npos);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(CliValidateRenderAndMcpRenderValidateHardware) {
    std::string vvl_dir;
    const bool have_vvl = test::ensure_validation_layer(true, &vvl_dir);
    TempDirGuard tmp("cli_mcp");

    // 1. Live CLI `stratum validate-render --all-gpus --backend all --sync-validation --strict --json`
    const std::filesystem::path cli = find_cli_path();
    STRATUM_EXPECT_FALSE(cli.empty());
    if (!cli.empty()) {
        const std::filesystem::path rep_file = tmp.dir / "cli_report.json";
        std::vector<std::string> cmd = {
            cli.string(),
            "validate-render",
            "--all-gpus",
            "--backend", "all",
            "--json",
            "--width", "192",
            "--height", "108",
            "--output-report", rep_file.string(),
            "--feature", std::string(kValFeaturePbrCsm),
            "--feature", std::string(kValFeatureVgeoVt),
            "--feature", std::string(kValFeatureAetherCitadel),
            "--feature", std::string(kValFeatureSolarisVanguard)
        };
        if (have_vvl) {
            cmd.push_back("--sync-validation");
            cmd.push_back("--strict");
        }
#if defined(STRATUM_SOURCE_DIR)
        cmd.push_back("--project-root");
        cmd.push_back(STRATUM_SOURCE_DIR);
#endif
        std::string out_json, err_txt;
        const int rc = run_process_capture(cmd, &out_json, &err_txt);
        if (rc != 0) {
            std::fprintf(stderr, "CLI validate-render failed rc=%d\nSTDERR:\n%s\nSTDOUT:\n%s\n",
                         rc, err_txt.c_str(), out_json.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);

        auto parsed_stdout = parse_hardware_validation_report_json(out_json);
        STRATUM_EXPECT_TRUE(parsed_stdout.has_value());
        if (parsed_stdout) {
            STRATUM_EXPECT_TRUE(parsed_stdout->passed);
            STRATUM_EXPECT_EQ(parsed_stdout->total_vk_validation_errors, 0ULL);
            STRATUM_EXPECT_EQ(parsed_stdout->total_vk_sync_errors, 0ULL);
            STRATUM_EXPECT_EQ(parsed_stdout->leaked_bytes_after_teardown, 0ULL);
        }

        // Written --output-report file MUST match stdout JSON strictly
        std::ifstream ifs(rep_file, std::ios::binary);
        STRATUM_EXPECT_TRUE(ifs.is_open());
        std::stringstream ss;
        ss << ifs.rdbuf();
        auto parsed_file = parse_hardware_validation_report_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed_file.has_value() && parsed_stdout.has_value() &&
                            *parsed_file == *parsed_stdout);

        // Negative CLI checks: invalid GPU selector & unknown feature MUST return non-zero!
        std::string bad_out, bad_err;
        STRATUM_EXPECT_NE(run_process_capture(
            {cli.string(), "validate-render", "--backend", "vulkan", "--gpu", "NonExistentGpuXYZ999"},
            &bad_out, &bad_err), 0);
        STRATUM_EXPECT_NE(run_process_capture(
            {cli.string(), "validate-render", "--backend", "software", "--feature", "bogus_feature"},
            &bad_out, &bad_err), 0);

        // Negative CLI check: --sync-validation, --strict, and --strict --best-practices MUST fail when VVL is disabled!
        {
            ScopedEnvVar e1("VK_LAYER_PATH", "/nonexistent_vvl_hwval");
            ScopedEnvVar e2("VK_ADD_LAYER_PATH", "/nonexistent_vvl_hwval");
            ScopedEnvVar e3("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation");
            STRATUM_EXPECT_NE(run_process_capture(
                {cli.string(), "validate-render", "--backend", "vulkan", "--sync-validation",
                 "--feature", std::string(kValFeaturePbrCsm), "--json"},
                &bad_out, &bad_err), 0);
            auto j_sv = scene::parse_json(bad_out);
            STRATUM_EXPECT_TRUE(j_sv.has_value() && j_sv->is_object() &&
                                j_sv->find("passed") && !j_sv->find("passed")->bool_val);

            STRATUM_EXPECT_NE(run_process_capture(
                {cli.string(), "validate-render", "--backend", "vulkan", "--strict",
                 "--feature", std::string(kValFeaturePbrCsm), "--json"},
                &bad_out, &bad_err), 0);
            auto j_st = scene::parse_json(bad_out);
            STRATUM_EXPECT_TRUE(j_st.has_value() && j_st->is_object() &&
                                j_st->find("passed") && !j_st->find("passed")->bool_val);

            STRATUM_EXPECT_NE(run_process_capture(
                {cli.string(), "validate-render", "--backend", "vulkan", "--strict", "--best-practices",
                 "--feature", std::string(kValFeaturePbrCsm), "--json"},
                &bad_out, &bad_err), 0);
            auto j_bp = scene::parse_json(bad_out);
            STRATUM_EXPECT_TRUE(j_bp.has_value() && j_bp->is_object() &&
                                j_bp->find("passed") && !j_bp->find("passed")->bool_val);

            STRATUM_EXPECT_NE(run_process_capture(
                {cli.string(), "validate-render", "--backend", "vulkan", "--best-practices",
                 "--feature", std::string(kValFeaturePbrCsm), "--json"},
                &bad_out, &bad_err), 0);
            STRATUM_EXPECT_NE(run_process_capture(
                {cli.string(), "validate-render", "--backend", "vulkan", "--gpu-assisted",
                 "--feature", std::string(kValFeaturePbrCsm), "--json"},
                &bad_out, &bad_err), 0);
        }

        // Negative CLI parse checks with --json MUST emit structured JSON error to stdout!
        for (const std::vector<std::string>& bad_cmd : std::vector<std::vector<std::string>>{
                 {cli.string(), "validate-render", "--backend", "foo", "--json"},
                 {cli.string(), "validate-render", "--width", "0", "--json"},
                 {cli.string(), "validate-render", "--height", "0", "--json"},
                 {cli.string(), "validate-render", "--backend", "software", "--best-practices", "--json"}}) {
            std::string jo, je;
            STRATUM_EXPECT_NE(run_process_capture(bad_cmd, &jo, &je), 0);
            auto pj = scene::parse_json(jo);
            STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
            if (pj) {
                STRATUM_EXPECT_TRUE(pj->find("passed") && !pj->find("passed")->bool_val);
                STRATUM_EXPECT_TRUE(pj->find("error_code") &&
                                    pj->find("error_code")->string_val == "InvalidArgument");
            }
        }
    }

    // 1B. Negative Renderer::readback_hdr_rgba32f() before first render returns InvalidArgument cleanly
    {
        Renderer ren;
        RendererConfig rcfg{};
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.headless = true;
        rcfg.width = 64u;
        rcfg.height = 64u;
        rcfg.enable_validation = have_vvl;
        rcfg.require_validation = have_vvl;
        rcfg.enable_sync_validation = have_vvl;
        rcfg.enable_pipeline_cache = false;
        STRATUM_EXPECT_TRUE(ren.init(rcfg).has_value());
        std::vector<float> hdr_buf;
        uint32_t hw = 0u, hh = 0u;
        auto pre_rb = ren.readback_hdr_rgba32f(hdr_buf, hw, hh);
        STRATUM_EXPECT_FALSE(pre_rb.has_value());
        if (!pre_rb) {
            STRATUM_EXPECT_EQ(pre_rb.error().code, ErrorCode::InvalidArgument);
        }
        STRATUM_EXPECT_EQ(ren.context().validation_error_count(), 0ULL);
        STRATUM_EXPECT_EQ(ren.context().validation_sync_error_count(), 0ULL);
        ren.shutdown();
    }

    // 2. Live MCP `render.validate_hardware` tool with Vulkan GPU backend
    {
        mcp::AuthoringSession sess;
        sess.set_gpu_backend(mcp::create_vulkan_mcp_backend());
        mcp::AuthoringSessionConfig scfg{};
        scfg.allow_missing_scene = true;
#if defined(STRATUM_SOURCE_DIR)
        scfg.project_dir = STRATUM_SOURCE_DIR;
#endif
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        scene::JsonValue args = scene::JsonValue::make_object();
        args.set("backend", "vulkan");
        args.set("all_gpus", true);
        args.set("sync_validation", have_vvl);
        args.set("strict", have_vvl);
        args.set("width", 192u);
        args.set("height", 108u);
        scene::JsonValue feats = scene::JsonValue::make_array();
        feats.push_back(std::string(kValFeaturePbrCsm));
        feats.push_back(std::string(kValFeatureVgeoVt));
        feats.push_back(std::string(kValFeatureAetherCitadel));
        args.set("features", std::move(feats));

        auto res = sess.call_tool("render.validate_hardware", args);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_TRUE(res->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(res->find("gpu_backend_attached")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(res->find("total_vk_validation_errors")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(res->find("total_vk_sync_errors")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(res->find("leaked_bytes_after_teardown")->number_val), 0ULL);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
