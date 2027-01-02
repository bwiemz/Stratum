#include "stratum/animation/skinning_gpu.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

std::atomic<uint64_t> g_gpu_test_dir_seq{0ULL};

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

struct NvmeGpuTestDir {
    fs::path path;
    explicit NvmeGpuTestDir(std::string_view tag) {
        const uint64_t id = g_gpu_test_dir_seq.fetch_add(1ULL, std::memory_order_relaxed);
#ifdef STRATUM_BINARY_DIR
        const fs::path root(STRATUM_BINARY_DIR);
#else
        const fs::path root = fs::current_path();
#endif
        path = root / ("_soak_gpu_test_" + std::string(tag) + "_" +
                       std::to_string(stratum::core::os_pid()) + "_" + std::to_string(id));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeGpuTestDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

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

STRATUM_TEST(gameplay_soak_gpu_vulkan_streaming_churn_save_vvl_clean) {
    NvmeGpuTestDir tmp("vk_soak");
    const bool sw_vk = is_software_vulkan_env();

    stratum::runtime::GameplaySoakConfig cfg{};
    cfg.backend = "vulkan";
    cfg.enable_gpu = true;
    cfg.render_width = 256u;
    cfg.render_height = 144u;
    cfg.render_every_n_ticks = sw_vk ? 6u : 4u;
    cfg.override_total_ticks = sw_vk ? 120ULL : 480ULL;
    cfg.warmup_ticks = sw_vk ? 30ULL : 90ULL;
    cfg.sample_interval_ticks = sw_vk ? 30ULL : 60ULL;
    cfg.save_reload_cycles = sw_vk ? 1u : 2u;
    cfg.entity_churn_interval_ticks = 30u;
    cfg.entity_churn_batch = 6u;
    cfg.combat_wave_interval_ticks = 60u;
    cfg.scene_undo_redo_interval_ticks = 90u;
    cfg.asset_churn_interval_ticks = 60u;
    cfg.stream_update_interval_ticks = 15u;
    cfg.stream_cell_grid_dim = 4u;
    cfg.work_dir = tmp.path;
    cfg.max_rss_drift_mib = is_sanitizer_build() ? 0.0 : 48.0;
    cfg.max_tracked_drift_mib = 1.0;
    cfg.max_vram_drift_mib = 16.0;
    cfg.max_vram_fragmentation_pct = 45.0;
    cfg.max_p99_ratio = sw_vk ? 8.0 : 5.0;
    cfg.require_zero_teardown_leaks = true;
    cfg.require_zero_vvl_errors = true;

    auto res = stratum::runtime::run_gameplay_soak_gpu(cfg);
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        const auto& rep = *res;
        STRATUM_EXPECT_TRUE(rep.gpu_enabled);
        STRATUM_EXPECT_EQ(rep.backend, std::string("vulkan"));
        STRATUM_EXPECT_TRUE(rep.rendered_frames >= 10ULL);
        STRATUM_EXPECT_TRUE(rep.drift.early_vram_mib > 0.0);
        STRATUM_EXPECT_TRUE(rep.drift.peak_gpu_slab_count >= 1u);
        STRATUM_EXPECT_TRUE(rep.drift.peak_gpu_descriptor_pool_count >= 1u);
        STRATUM_EXPECT_EQ(rep.vvl_error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.vvl_sync_error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.nan_count, 0ULL);
        STRATUM_EXPECT_TRUE(rep.save_reload_cycles >= cfg.save_reload_cycles);
        STRATUM_EXPECT_TRUE(rep.stream_cell_loads >= 1ULL);
        STRATUM_EXPECT_TRUE(rep.undo_redo_cycles >= 1ULL);
        STRATUM_EXPECT_EQ(rep.drift.leaked_bytes_after_teardown, 0ULL);
        STRATUM_EXPECT_TRUE(rep.passed);
        if (!rep.passed) {
            for (const std::string& v : rep.violations) {
                std::fprintf(stderr, "  [GPU GAMEPLAY SOAK VIOLATION] %s\n", v.c_str());
            }
        }
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_gpu_real_time_measures_frames_and_both_memories) {
    NvmeGpuTestDir tmp("vk_real_time");
    stratum::runtime::GameplaySoakConfig cfg{};
    cfg.backend = "vulkan";
    cfg.enable_gpu = true;
    cfg.real_time = true;
    cfg.render_width = 160u;
    cfg.render_height = 90u;
    cfg.render_every_n_ticks = 1u;
    cfg.override_total_ticks = 300ULL; // 5 seconds on the clock
    cfg.warmup_ticks = 60ULL;
    cfg.sample_interval_ticks = 60ULL;
    cfg.save_reload_cycles = 1u;
    cfg.stream_cell_grid_dim = 4u;
    cfg.work_dir = tmp.path;
    cfg.progress_report_path = tmp.path / "progress.json";
    // Test machines are shared and some render in software, so this judges what is measured, not how fast it is
    cfg.max_late_frame_pct = 0.0;
    cfg.max_longest_frame_ms = 0.0;
    cfg.max_lost_time_pct = 0.0;
    cfg.max_p99_ratio = 0.0;
    cfg.max_rss_drift_mib = is_sanitizer_build() ? 0.0 : 48.0;

    auto res = stratum::runtime::run_gameplay_soak_gpu(cfg);
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        const auto& rep = *res;
        for (const std::string& v : rep.violations) {
            std::fprintf(stderr, "  [GPU REAL-TIME SOAK VIOLATION] %s\n", v.c_str());
        }
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_TRUE(rep.completed);
        STRATUM_EXPECT_TRUE(rep.real_time.enabled);
        STRATUM_EXPECT_EQ(rep.rendered_frames, 300ULL);
        STRATUM_EXPECT_EQ(rep.real_time.frames.frames, 240ULL);
        // 240 frames of 1/60 s take 4 seconds, or longer where the machine cannot keep up
        STRATUM_EXPECT_TRUE(rep.real_time.frames.elapsed_sec > 3.9);
        STRATUM_EXPECT_TRUE(rep.real_time.frames.longest_frame_ms > 0.0);
        STRATUM_EXPECT_FALSE(rep.real_time.rss_growth_judged);
        STRATUM_EXPECT_TRUE(rep.real_time.frames.gpu_frames >= 200ULL);
        bool gpu_timed = false;
        for (const auto& s : rep.samples) {
            gpu_timed = gpu_timed || (s.avg_gpu_ms > 0.0 && s.max_gpu_ms >= s.avg_gpu_ms);
        }
        STRATUM_EXPECT_TRUE(gpu_timed);
#if defined(__linux__)
        STRATUM_EXPECT_EQ(rep.drift.cpp_heap_measured, !is_sanitizer_build());
#endif
        STRATUM_EXPECT_EQ(rep.vvl_error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.vvl_sync_error_count, 0ULL);

        auto progress = stratum::runtime::parse_gameplay_soak_report_json(read_text_file(cfg.progress_report_path));
        STRATUM_EXPECT_TRUE(progress.has_value());
        if (progress) STRATUM_EXPECT_FALSE(progress->samples.empty());
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_gpu_cli_vulkan_and_negative_budget_e2e) {
    NvmeGpuTestDir tmp("cli_vk");
    const bool sw_vk = is_software_vulkan_env();

#ifdef STRATUM_CLI_BIN
    // 1. Live `stratum soak --gameplay-soak --gpu 1 --backend vulkan --json`
    {
        const fs::path report_path = tmp.path / "cli_gpu_soak.json";
        std::vector<std::string> args = {
            STRATUM_CLI_BIN, "soak",
            "--gameplay-soak",
            "--gpu", "1",
            "--backend", "vulkan",
            "--width", "256",
            "--height", "144",
            "--ticks", sw_vk ? "100" : "240",
            "--warmup-ticks", sw_vk ? "20" : "60",
            "--sample-interval-ticks", sw_vk ? "20" : "60",
            "--render-every", sw_vk ? "5" : "4",
            "--save-cycles", "1",
            "--max-p99-ratio", sw_vk ? "10" : "5",
            "--work-dir", tmp.path.string(),
            "--output-report", report_path.string(),
            "--json"
        };
        if (is_sanitizer_build()) {
            args.push_back("--max-rss-drift-mib");
            args.push_back("0");
        }
        std::string stdout_json;
        const int rc = run_subprocess(args, &stdout_json);
        STRATUM_EXPECT_EQ(rc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(report_path));
        auto parsed = stratum::runtime::parse_gameplay_soak_report_json(stdout_json);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->passed);
            STRATUM_EXPECT_TRUE(parsed->gpu_enabled);
            STRATUM_EXPECT_TRUE(parsed->rendered_frames >= 10ULL);
            STRATUM_EXPECT_EQ(parsed->vvl_error_count, 0ULL);
            STRATUM_EXPECT_EQ(parsed->vvl_sync_error_count, 0ULL);
            STRATUM_EXPECT_EQ(parsed->drift.leaked_bytes_after_teardown, 0ULL);
        }
    }

    // 2. Negative GPU CLI: artificially tightened --max-p99-ratio MUST exit non-zero (rc=1)
    {
        std::string stdout_json;
        const int rc = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--gameplay-soak",
            "--gpu", "1",
            "--backend", "vulkan",
            "--width", "160",
            "--height", "90",
            "--ticks", "80",
            "--warmup-ticks", "20",
            "--sample-interval-ticks", "20",
            "--render-every", "8",
            "--save-cycles", "0",
            "--max-p99-ratio", "0.0001",
            "--work-dir", tmp.path.string(),
            "--json"
        }, &stdout_json);
        STRATUM_EXPECT_EQ(rc, 1);
        auto parsed = stratum::runtime::parse_gameplay_soak_report_json(stdout_json);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            STRATUM_EXPECT_FALSE(parsed->passed);
        }
    }
#endif

#ifdef STRATUM_AETHER_CITADEL_PATH
    // 3. Multi-cycle Aether Citadel Vulkan GPU soak (--soak-cycles 2)
    {
        const fs::path aether_report = tmp.path / "aether_soak_gpu.json";
        std::vector<std::string> args = {
            STRATUM_AETHER_CITADEL_PATH,
            "--headless",
            "--backend", "vulkan",
            "--width", "320",
            "--height", "180",
            "--sim-ticks", "160",
            "--soak-cycles", "2",
            "--max-p99-ratio", sw_vk ? "10" : "5",
            "--json-report", aether_report.string()
        };
        if (is_sanitizer_build()) {
            args.push_back("--max-rss-drift-mib");
            args.push_back("0");
        }
        const int rc = run_subprocess(args);
        STRATUM_EXPECT_EQ(rc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(aether_report));
        auto parsed = stratum::scene::parse_json(read_text_file(aether_report));
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed") && parsed->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("live_bytes") &&
                                static_cast<uint64_t>(parsed->find("live_bytes")->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(parsed->find("vk_validation_errors") &&
                                static_cast<uint64_t>(parsed->find("vk_validation_errors")->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(parsed->find("vk_sync_errors") &&
                                static_cast<uint64_t>(parsed->find("vk_sync_errors")->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(parsed->find("soak_cycles_completed") &&
                                static_cast<uint32_t>(parsed->find("soak_cycles_completed")->number_val) == 2u);
        }
    }
#endif

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_gpu_skinning_descriptor_recycling_and_engine_reconcile_vvl) {
    NvmeGpuTestDir tmp("skin_rec");

    // 1. Rapid GpuSkinningSystem upload/release + dst_buf destroy/recreate + generation swap across 300 frames
    //    (> kSetsPerPool = 256): proves descriptor_pool_count() == 1 and 0 VVL/SyncVal errors!
    {
        auto env_on = [](const char* name) noexcept -> bool {
            const char* v = std::getenv(name);
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        };
        stratum::rhi::VkContextConfig vcfg{};
        vcfg.enable_surface = false;
        vcfg.enable_validation = env_on("STRATUM_REQUIRE_VK_VALIDATION");
        vcfg.require_validation = vcfg.enable_validation;
        vcfg.enable_sync_validation = env_on("STRATUM_VK_SYNC_VALIDATION");

        stratum::rhi::VkContext ctx;
        auto ist = ctx.init(vcfg);
        STRATUM_EXPECT_TRUE(ist.has_value());
        if (ist) {
            stratum::animation::GpuSkinningSystem skinning;
            STRATUM_EXPECT_TRUE(skinning.init(ctx).has_value());

            std::vector<stratum::animation::SkinnedVertex> verts(16u);
            for (size_t i = 0u; i < verts.size(); ++i) {
                verts[i].base = stratum::assets::pack_vertex(
                    stratum::Float3{static_cast<float>(i) * 0.1f, 0.0f, 0.0f},
                    stratum::Float3{0.0f, 1.0f, 0.0f},
                    stratum::Float3{1.0f, 0.0f, 0.0f},
                    stratum::Float2{0.0f, 0.0f});
                verts[i].joints[0] = 0u;
                verts[i].weights[0] = 1.0f;
            }
            STRATUM_EXPECT_TRUE(skinning.upload_rest_mesh(1ULL, verts).has_value());

            auto make_dst = [&]() -> stratum::Result<stratum::rhi::GpuBuffer> {
                return ctx.create_buffer(
                    verts.size() * sizeof(stratum::assets::PackedVertex),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            };
            auto dst_res = make_dst();
            STRATUM_EXPECT_TRUE(dst_res.has_value());
            stratum::rhi::GpuBuffer dst_buf = *dst_res;
            uint64_t dst_gen = 1ULL;

            const std::array<stratum::Mat4, 2> mats{stratum::Mat4::identity(), stratum::Mat4::identity()};
            const uint32_t total_iters = is_software_vulkan_env() ? 270u : 320u;
            for (uint32_t iter = 0u; iter < total_iters; ++iter) {
                const uint32_t slot = iter % stratum::animation::GpuSkinningSystem::kMaxFramesInFlight;
                STRATUM_EXPECT_TRUE(skinning.begin_frame(slot, 4u, 0u).has_value());

                if (iter > 0u && (iter % 3u) == 0u) {
                    skinning.release_rest_mesh(1ULL);
                    STRATUM_EXPECT_TRUE(skinning.upload_rest_mesh(1ULL, verts).has_value());
                }
                if (iter > 0u && (iter % 4u) == 0u) {
                    // Alternate explicit invalidate_dst_buffer() AND generation-token-only swap
                    if ((iter % 8u) == 0u) {
                        skinning.invalidate_dst_buffer(dst_buf.buffer);
                    }
                    ctx.destroy_buffer(dst_buf);
                    auto next_dst = make_dst();
                    STRATUM_EXPECT_TRUE(next_dst.has_value());
                    dst_buf = *next_dst;
                    ++dst_gen;
                }

                auto sub_st = ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    const auto dst = skinning.dispatch(
                        cmd, slot, 1ULL, mats, dst_buf.buffer, 0u, {}, dst_gen);
                    STRATUM_EXPECT_TRUE(dst.has_value());
                    skinning.insert_post_skinning_barrier(cmd, dst_buf.buffer);
                });
                STRATUM_EXPECT_TRUE(sub_st.has_value());
            }

            STRATUM_EXPECT_EQ(skinning.descriptor_pool_count(), 1u);
            STRATUM_EXPECT_EQ(ctx.validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(ctx.validation_sync_error_count(), 0ULL);

            ctx.destroy_buffer(dst_buf);
            skinning.shutdown();
            ctx.shutdown();
        }
    }

    // 2. EngineRuntime::load_scene_document_transactional(ReconcileInPlace) preserves WorldStreamer entities
    {
        const fs::path base_path = tmp.path / "rt_base.stscene";
        const fs::path cell_path = tmp.path / "rt_cell_0_0.stscene";
        {
            stratum::scene::SceneDocument bdoc{};
            bdoc.name = "RtBase";
            stratum::scene::SceneEntity bc{};
            bc.name = "BaseCube";
            bc.id = stratum::scene::EntityId{0x301ULL, 1ULL};
            bc.mesh = "proc://cube";
            bdoc.entities.push_back(std::move(bc));
            stratum::scene::SceneCamera cam{};
            cam.name = "MainCam";
            cam.pos = {0.0f, 2.0f, 5.0f};
            cam.look_at = {0.0f, 0.0f, 0.0f};
            cam.primary = true;
            bdoc.cameras.push_back(std::move(cam));
            STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(base_path, bdoc).has_value());
        }
        {
            stratum::scene::SceneDocument cdoc{};
            cdoc.name = "RtCell00";
            stratum::scene::SceneEntity rp{};
            rp.name = "RtStreamedPillar";
            rp.id = stratum::scene::EntityId{0x402ULL, 1ULL};
            rp.mesh = "proc://cube";
            rp.pos = {2.0f, 0.0f, 2.0f};
            cdoc.entities.push_back(std::move(rp));
            STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(cell_path, cdoc).has_value());
        }
        stratum::scene::WorldPartitionManifest man{};
        man.schema_version = stratum::scene::kCurrentWorldPartitionVersion;
        man.name = "RtPart";
        man.base_scene_path = "rt_base.stscene";
        man.grid.cell_size_m = 16.0f;
        man.grid.load_radius_m = 24.0f;
        man.grid.unload_radius_m = 40.0f;
        man.grid.max_commits_per_frame = 2u;
        stratum::scene::WorldCellDesc cd{};
        cd.coord = stratum::scene::GridCoord{0, 0};
        cd.scene_path = "rt_cell_0_0.stscene";
        cd.world_bounds = stratum::AABB{stratum::Vec3(0.0f, -2.0f, 0.0f), stratum::Vec3(16.0f, 8.0f, 16.0f)};
        cd.entity_count = 1u;
        man.cells.push_back(std::move(cd));

        stratum::runtime::RuntimeConfig rcfg{};
        rcfg.backend = stratum::rhi::RhiBackendKind::Vulkan;
        rcfg.headless = true;
        rcfg.width = 160u;
        rcfg.height = 90u;
        rcfg.enable_audio = false;
        rcfg.enable_scripts = false;
        const char* vvl_env = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
        rcfg.enable_validation = (vvl_env != nullptr && vvl_env[0] != '\0' && vvl_env[0] != '0');
        rcfg.require_validation = rcfg.enable_validation;
        const char* sync_env = std::getenv("STRATUM_VK_SYNC_VALIDATION");
        rcfg.enable_sync_validation = (sync_env != nullptr && sync_env[0] != '\0' && sync_env[0] != '0');

        stratum::runtime::EngineRuntime rt;
        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_transactional(base_path, stratum::runtime::SceneTransitionMode::ReplaceWorld).has_value());
        stratum::runtime::WorldStreamerConfig wcfg{};
        wcfg.deterministic_sync = true;
        STRATUM_EXPECT_TRUE(rt.attach_world_partition(man, tmp.path, wcfg).has_value());
        rt.world_streamer()->set_primary_source(stratum::Vec3(4.0f, 1.0f, 4.0f));
        STRATUM_EXPECT_TRUE(rt.world_streamer()->update().has_value());

        const auto sit = rt.entity_map().entities.find("RtStreamedPillar");
        STRATUM_EXPECT_TRUE(sit != rt.entity_map().entities.end());
        if (sit != rt.entity_map().entities.end()) {
            const stratum::ecs::Entity pillar = sit->second;
            stratum::scene::SceneDocument edited = rt.scene_doc();
            edited.entities[0].pos.y = 1.5f;
            auto rst = rt.load_scene_document_transactional(
                edited, tmp.path, stratum::runtime::SceneTransitionMode::ReconcileInPlace);
            STRATUM_EXPECT_TRUE(rst.has_value());
            STRATUM_EXPECT_TRUE(rt.world().is_alive(pillar));
            STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("RtStreamedPillar"));
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        if (rt.renderer().is_initialized() && rt.renderer().context().is_initialized()) {
            STRATUM_EXPECT_EQ(rt.renderer().context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(rt.renderer().context().validation_sync_error_count(), 0ULL);
        }
        rt.detach_world_partition();
        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::run_all_tests();
}
