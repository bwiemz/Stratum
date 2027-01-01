#include "stratum/assets/virtual_texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/soak_harness.hpp"
#include "stratum/test/test_harness.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

bool is_sanitizer_build() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

bool is_software_vulkan_env() noexcept {
    const char* sw = std::getenv("STRATUM_SOFTWARE_GPU");
    return sw != nullptr && sw[0] != '\0' && sw[0] != '0';
}

uint32_t env_gpu_soak_frames(uint32_t default_hw, uint32_t default_sw_vk) noexcept {
    if (const char* env = std::getenv("STRATUM_SOAK_GPU_FRAMES"); env && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end && *end == '\0' && v >= 60UL && v <= 100000UL) {
            return static_cast<uint32_t>(v);
        }
    }
    return is_software_vulkan_env() ? default_sw_vk : default_hw;
}

fs::path find_aether_plugin() {
    const fs::path bin_root(STRATUM_BINARY_DIR);
    const std::string ext(stratum::core::os_shared_library_extension());
    const fs::path candidates[4] = {
        bin_root / "samples" / "aether_citadel" / "plugins" / ("libaether_game_plugin" + ext),
        bin_root / "samples" / "aether_citadel" / "plugins" / ("aether_game_plugin" + ext),
        bin_root / "samples" / "aether_citadel" / ("libaether_game_plugin" + ext),
        bin_root / "samples" / "aether_citadel" / ("aether_game_plugin" + ext)
    };
    std::error_code ec;
    for (const fs::path& c : candidates) {
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) {
            return c;
        }
    }
    return {};
}

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

int run_subprocess(const std::vector<std::string>& args, std::string* captured_stdout = nullptr) {
    if (args.empty()) return -1;
#ifdef _WIN32
    std::string cmdline;
    for (size_t i = 0u; i < args.size(); ++i) {
        if (i > 0u) cmdline.push_back(' ');
        cmdline.push_back('"');
        cmdline += args[i];
        cmdline.push_back('"');
    }
    HANDLE out_r = nullptr, out_w = nullptr;
    if (captured_stdout) {
        captured_stdout->clear();
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        if (!::CreatePipe(&out_r, &out_w, &sa, 0)) return -1;
        ::SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    if (captured_stdout) {
        si.dwFlags |= STARTF_USESTDHANDLES;
        si.hStdOutput = out_w;
        si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);
        si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
    }
    PROCESS_INFORMATION pi{};
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    const BOOL ok = ::CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr,
                                     captured_stdout ? TRUE : FALSE, 0, nullptr, nullptr, &si, &pi);
    if (out_w) ::CloseHandle(out_w);
    if (!ok) {
        if (out_r) ::CloseHandle(out_r);
        return -1;
    }
    if (captured_stdout && out_r) {
        char buf[4096];
        DWORD got = 0;
        while (::ReadFile(out_r, buf, sizeof(buf), &got, nullptr) && got > 0) {
            captured_stdout->append(buf, got);
        }
        ::CloseHandle(out_r);
    }
    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
    int pipefd[2]{-1, -1};
    if (captured_stdout) {
        captured_stdout->clear();
        if (::pipe(pipefd) != 0) return -1;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        if (captured_stdout) {
            ::close(pipefd[0]);
            ::close(pipefd[1]);
        }
        return -1;
    }
    if (pid == 0) {
        if (captured_stdout) {
            ::close(pipefd[0]);
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const std::string& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    if (captured_stdout) {
        ::close(pipefd[1]);
        char buf[4096];
        ssize_t n = 0;
        while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
            captured_stdout->append(buf, static_cast<size_t>(n));
        }
        ::close(pipefd[0]);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
#endif
}

} // namespace

STRATUM_TEST(rank8_gpu_soak_600_frames_aether_citadel_full_p3_churn) {
    const fs::path citadel_scene =
        fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(citadel_scene));

    const uint32_t total_frames = env_gpu_soak_frames(800u, 120u);
    const uint32_t warmup = std::min<uint32_t>(200u, total_frames / 3u);

    stratum::test::SoakConfig scfg{};
    scfg.scene_path = citadel_scene;
    scfg.backend_name = "vulkan";
    scfg.frames = total_frames;
    scfg.warmup_frames = warmup;
    scfg.sample_interval = std::max<uint32_t>(20u, total_frames / 32u);
    scfg.entity_churn_interval = 12u;
    scfg.entity_churn_batch = 4u;
    scfg.save_restore_interval = std::clamp<uint32_t>(total_frames / 4u, 50u, 200u);
    scfg.scene_reload_interval = std::clamp<uint32_t>(total_frames / 3u, 75u, 300u);
    scfg.asset_evict_interval = 60u;
    scfg.streaming_churn_interval = 25u;
    scfg.gpu_churn_interval = std::clamp<uint32_t>(total_frames / 5u, 40u, 120u);
    scfg.nan_audit_interval = 30u;
    scfg.check_vram = true;
    if (is_sanitizer_build()) {
        // ASan quarantine retains freed host blocks in OS RSS intentionally;
        // MemoryTracker, VRAM growth, and LSan remain 100% strict.
        scfg.max_rss_growth_mb = 0.0;
        scfg.max_rss_slope_kb_per_1k = 0.0;
    } else {
        scfg.max_rss_growth_mb = 48.0;
        scfg.max_rss_slope_kb_per_1k = 8192.0;
    }
    scfg.max_tracked_growth_kb = 512.0;
    scfg.max_tracked_slope_kb_per_1k = 256.0;
    scfg.max_tag_growth_kb = 512.0;
    scfg.max_vram_growth_mb = 24.0;
    scfg.max_vram_slope_kb_per_1k = 8192.0;

    if (const fs::path plugin = find_aether_plugin(); !plugin.empty()) {
        scfg.plugin_paths.push_back(plugin);
    }

    stratum::test::SoakAnalyzer analyzer;
    analyzer.begin(scfg);

    {
        stratum::runtime::EngineRuntime rt;
        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.backend = stratum::rhi::RhiBackendKind::Vulkan;
        rcfg.width = 320u;
        rcfg.height = 180u;
        rcfg.nextgen = true;
        rcfg.enable_ddgi = true;
        rcfg.enable_virtual_geometry = true;
        rcfg.prefer_mesh_shaders = true;
        rcfg.enable_virtual_texturing = true;
        rcfg.enable_ray_tracing = true;
        rcfg.rt_shadows = true;
        rcfg.rt_reflections = true;
        rcfg.rt_gi = true;
        rcfg.enable_upscaling = true;
        rcfg.upscaler_backend = stratum::render::UpscalerBackend::Auto;
        rcfg.upscaler_quality = stratum::render::UpscalerQuality::Quality;
        rcfg.enable_cloth_hair = true;
        rcfg.enable_atmosphere = true;
        rcfg.enable_volumetric_clouds = true;
        rcfg.enable_audio = true;
        rcfg.headless_audio = true;
        rcfg.enable_animation = true;
        rcfg.enable_ai = true;
        rcfg.enable_scripts = true;
        rcfg.enable_particles = true;
        rcfg.enable_ui = true;
        rcfg.enable_job_system = true;
        rcfg.auto_step_character_controllers = true;
        rcfg.auto_step_crowd = true;
        rcfg.defer_input_begin_frame = true;
        rcfg.plugin_paths = scfg.plugin_paths;
        rcfg.scene_path = scfg.scene_path;

        auto init_st = rt.init(rcfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (init_st) {
            scfg.gpu_is_software =
                rt.renderer().context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
            analyzer.begin(scfg);
        }
        if (!init_st) {
            std::fprintf(stderr, "GPU soak init failed: %s\n", init_st.error().message.c_str());
            return;
        }
        rt.set_rng_seed(0x50A46900ULL);

        // Register 8K procedural Virtual Texture on CourtyardFloor so VT residency is actively exercised
        auto attach_vt_and_sky = [&]() {
            if (rt.renderer().is_initialized() &&
                rt.renderer().active_backend() == stratum::rhi::RhiBackendKind::Vulkan) {
                const uint64_t vt_id = stratum::assets::AssetRegistry::compute_asset_id("vt://soak_stone_8k");
                stratum::assets::ProceduralVirtualTextureSource src{};
                src.virtual_width = 8192u;
                src.virtual_height = 8192u;
                src.pattern = stratum::assets::ProceduralVtPattern::CitadelStoneRunes;
                if (rt.renderer().register_procedural_virtual_texture(vt_id, src, 1.0f).has_value()) {
                    if (auto fit = rt.entity_map().entities.find("CourtyardFloor");
                        fit != rt.entity_map().entities.end()) {
                        if (auto* fmat = rt.world().get<stratum::ecs::MaterialComponent>(fit->second)) {
                            fmat->virtual_tex_id = vt_id;
                        }
                    }
                }
            }
        };
        attach_vt_and_sky();

        stratum::test::SoakHostHooks hooks{};
        hooks.query_vram_bytes = [&]() -> std::pair<uint64_t, uint64_t> {
            const auto vs = rt.renderer().vram_stats();
            return {vs.tracked_used_bytes, vs.tracked_peak_bytes};
        };
        hooks.capture_save = [&]() { return rt.capture_save_data({}); };
        hooks.apply_save = [&](const stratum::scene::SaveGameData& s) { return rt.apply_save_data(s); };
        hooks.reload_scene = [&](const fs::path& sp, stratum::runtime::SceneTransitionMode m) -> stratum::Status {
            auto st = rt.load_scene_transactional(sp, m);
            if (st) {
                attach_vt_and_sky();
            }
            return st;
        };
        hooks.on_assets_evicted = [&](const stratum::assets::AssetRegistry& reg) {
            if (rt.renderer().is_initialized()) {
                (void)rt.renderer().evict_unused_textures(reg);
                (void)rt.renderer().evict_unused_meshes(reg);
            }
        };
        bool in_alt_gpu_config = false;
        auto restore_baseline_gpu_config = [&]() -> stratum::Status {
            if (!in_alt_gpu_config || !rt.renderer().is_initialized()) return {};
            stratum::render::RendererConfig base_cfg = rt.renderer().config();
            base_cfg.width = 320u;
            base_cfg.height = 180u;
            base_cfg.upscaler_quality = stratum::render::UpscalerQuality::Quality;
            if (auto st = rt.renderer().set_config(base_cfg); !st) return st;
            in_alt_gpu_config = false;
            return {};
        };
        hooks.on_gpu_churn = [&](uint32_t /*cycle*/) -> stratum::Status {
            stratum::render::RendererConfig next_cfg = rt.renderer().config();
            in_alt_gpu_config = !in_alt_gpu_config;
            next_cfg.width = in_alt_gpu_config ? 480u : 320u;
            next_cfg.height = in_alt_gpu_config ? 270u : 180u;
            next_cfg.upscaler_quality = in_alt_gpu_config
                ? stratum::render::UpscalerQuality::Balanced
                : stratum::render::UpscalerQuality::Quality;
            return rt.renderer().set_config(next_cfg);
        };

        stratum::test::SoakChurnDriver driver;
        STRATUM_EXPECT_TRUE(driver.attach(rt.sim_session(), scfg, hooks).has_value());

        const uint32_t sample_every = std::max(1u, scfg.sample_interval);
        const uint32_t warmup_churn_1 = (scfg.warmup_frames > 4u) ? (scfg.warmup_frames / 4u) : 0u;
        const uint32_t warmup_churn_2 = (scfg.warmup_frames > 4u) ? (scfg.warmup_frames / 2u) : 0u;
        const uint32_t warmup_gpu_3 = (scfg.warmup_frames > 4u) ? ((3u * scfg.warmup_frames) / 4u) : 0u;

        for (uint32_t f = 0u; f < scfg.frames; ++f) {
            const auto t0 = std::chrono::steady_clock::now();
            const bool at_warmup_boundary = (f == scfg.warmup_frames);
            const bool at_interval = (f > scfg.warmup_frames) && (((f - scfg.warmup_frames) % sample_every) == 0u);
            const bool at_final = (f + 1u == scfg.frames);
            const bool is_sample_frame = at_warmup_boundary || at_interval || at_final;

            const bool force_warmup = (scfg.warmup_frames > 4u && (f == warmup_churn_1 || f == warmup_churn_2));
            auto cst = driver.run_frame_churn(f, force_warmup);
            STRATUM_EXPECT_TRUE(cst.has_value());
            if (!cst) break;

            if (scfg.warmup_frames > 4u && f == warmup_gpu_3 && hooks.on_gpu_churn) {
                auto gst = hooks.on_gpu_churn(0u);
                STRATUM_EXPECT_TRUE(gst.has_value());
                if (!gst) break;
            }

            if ((is_sample_frame || (scfg.warmup_frames > 4u && f == warmup_gpu_3 + 2u)) && in_alt_gpu_config) {
                auto rst = restore_baseline_gpu_config();
                STRATUM_EXPECT_TRUE(rst.has_value());
                if (!rst) break;
            }

            auto sres = rt.step_frame(scfg.fixed_dt);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (!sres) break;

            if (scfg.nan_audit_interval > 0u &&
                ((f % scfg.nan_audit_interval) == 0u || f + 1u == scfg.frames)) {
                analyzer.add_nan_count(driver.audit_finite());
            }

            const auto t1 = std::chrono::steady_clock::now();
            analyzer.record_frame_time_ms(f, std::chrono::duration<double, std::milli>(t1 - t0).count());

            if (is_sample_frame) {
                driver.cleanup_transient_state();
                stratum::render::FrameStats fs_read{};
                (void)rt.flush_and_readback_stats(fs_read);
                const auto vs = rt.renderer().vram_stats();
                analyzer.record_sample(
                    f,
                    static_cast<uint32_t>(rt.world().alive_count()),
                    vs.tracked_used_bytes,
                    vs.tracked_peak_bytes);
            }
        }

        analyzer.set_churn_counts(driver.counts());
        driver.detach();
        rt.shutdown();
    }

    const uint64_t live_after = stratum::MemoryTracker::total_live_bytes();
    const stratum::test::SoakReport rep = analyzer.finalize(live_after);
    STRATUM_EXPECT_EQ(rep.nan_count, 0ULL);
    STRATUM_EXPECT_EQ(rep.leaked_bytes_after_teardown, 0ULL);
    STRATUM_EXPECT_TRUE(rep.vram_checked);
    STRATUM_EXPECT_TRUE(rep.warmup_vram_mb > 0.0);
    STRATUM_EXPECT_TRUE(rep.churn.entity_cycles >= 4ULL);
    STRATUM_EXPECT_TRUE(rep.churn.save_restore_cycles >= 2ULL);
    STRATUM_EXPECT_TRUE(rep.churn.fault_injections_rejected >= 2ULL);
    STRATUM_EXPECT_TRUE(rep.churn.scene_reloads >= 2ULL);
    STRATUM_EXPECT_TRUE(rep.churn.bad_reloads_rejected >= 2ULL);
    STRATUM_EXPECT_TRUE(rep.churn.gpu_churn_cycles >= 2ULL);
    STRATUM_EXPECT_TRUE(rep.churn.streaming_sweeps >= 3ULL);
    STRATUM_EXPECT_TRUE(rep.passed);
    if (!rep.passed) {
        for (const std::string& v : rep.violations) {
            std::fprintf(stderr, "  [GPU SOAK VIOLATION] %s\n", v.c_str());
        }
        std::fprintf(stderr, "  [GPU SOAK RSS SAMPLES] step=%.2fMB steady_g=%.2fMB steady_s=%.1fKiB/1k:",
                     rep.rss_driver_step_mb, rep.rss_steady_growth_mb, rep.rss_steady_slope_kb_per_1k_frames);
        for (const auto& s : rep.samples) {
            std::fprintf(stderr, " %u:%.2f", s.frame, static_cast<double>(s.rss_bytes) / (1024.0 * 1024.0));
        }
        std::fprintf(stderr, "\n");
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank8_cli_stratum_soak_aether_citadel_and_citadel_json_e2e) {
    const fs::path tmp_dir = stratum::core::os_temp_dir() /
        ("stratum_soak_cli_test_" + std::to_string(stratum::core::os_pid()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    const fs::path aether_scene =
        fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    const fs::path citadel_scene =
        fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo" / "scenes" / "citadel.stscene";
    const fs::path report_file = tmp_dir / "aether_soak_report.json";

    // 1. Live `stratum soak` on Aether Citadel courtyard (auto-discovers plugin & partition, writes JSON file)
    {
        const uint32_t cli_frames = is_software_vulkan_env() ? 100u : 450u;
        const uint32_t cli_warmup = is_software_vulkan_env() ? 30u : 150u;
        const std::string max_rss_mb = is_sanitizer_build() ? "0" : "48";
        std::vector<std::string> args = {
            STRATUM_CLI_BIN, "soak",
            "--scene", aether_scene.string(),
            "--frames", std::to_string(cli_frames),
            "--warmup", std::to_string(cli_warmup),
            "--width", "320", "--height", "180",
            "--max-rss-growth-mb", max_rss_mb,
            "--json", report_file.string()
        };
        if (is_sanitizer_build()) {
            args.push_back("--max-rss-slope-kb-per-1k");
            args.push_back("0");
        }
        std::string out;
        const int rc = run_subprocess(args, &out);
        STRATUM_EXPECT_EQ(rc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(report_file));
        auto parsed = stratum::scene::parse_json(read_text_file(report_file));
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed") && parsed->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("leaked_bytes_after_teardown") &&
                                static_cast<uint64_t>(parsed->find("leaked_bytes_after_teardown")->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(parsed->find("nan_count") &&
                                static_cast<uint64_t>(parsed->find("nan_count")->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(parsed->find("per_tag_deltas") && parsed->find("per_tag_deltas")->is_array());
        }
    }

    // 2. Live `stratum soak` on `citadel.stscene` with `--backend software --json -` (clean stdout JSON only!)
    {
        const std::string max_rss_mb = is_sanitizer_build() ? "0" : "48";
        std::vector<std::string> args = {
            STRATUM_CLI_BIN, "soak",
            "--scene", citadel_scene.string(),
            "--backend", "software",
            "--frames", "160",
            "--warmup", "40",
            "--max-rss-growth-mb", max_rss_mb,
            "--json", "-"
        };
        if (is_sanitizer_build()) {
            args.push_back("--max-rss-slope-kb-per-1k");
            args.push_back("0");
        }
        std::string json_stdout;
        const int rc = run_subprocess(args, &json_stdout);
        STRATUM_EXPECT_EQ(rc, 0);
        auto parsed = stratum::scene::parse_json(json_stdout);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed") && parsed->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("backend") && parsed->find("backend")->string_val == "software");
            STRATUM_EXPECT_TRUE(parsed->find("leaked_bytes_after_teardown") &&
                                static_cast<uint64_t>(parsed->find("leaked_bytes_after_teardown")->number_val) == 0ULL);
        }
    }

    // 3. Negative CLI check: nonexistent scene MUST exit non-zero cleanly
    {
        const int rc = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--scene", (tmp_dir / "missing_scene.stscene").string(),
            "--frames", "60"
        });
        STRATUM_EXPECT_NE(rc, 0);
    }

    // 4. Negative CLI check: --warmup >= --frames MUST exit 2 (never silently pass with 0 slope)
    {
        std::string ignored_out;
        const int rc = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--scene", citadel_scene.string(),
            "--backend", "software",
            "--frames", "60",
            "--warmup", "60",
            "--json", "-"
        }, &ignored_out);
        STRATUM_EXPECT_EQ(rc, 2);
    }

    fs::remove_all(tmp_dir, ec);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::run_all_tests();
}
