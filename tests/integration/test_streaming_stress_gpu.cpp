#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/test/soak_harness.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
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

namespace {

namespace fs = std::filesystem;
using namespace stratum;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

bool is_software_vulkan_env() noexcept {
    const char* sw = std::getenv("STRATUM_SOFTWARE_GPU");
    return sw != nullptr && sw[0] != '\0' && sw[0] != '0';
}

bool env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && std::string_view(v) == "1";
}

struct NvmeTempDirGuard {
    fs::path path;
    explicit NvmeTempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path base = fs::path(STRATUM_BINARY_DIR) / ".tmp_streaming_gpu";
        path = base / (tag + "_" + std::to_string(core::os_pid()) + "_" + std::to_string(ns));
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~NvmeTempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
        if (path.has_parent_path()) {
            fs::remove(path.parent_path(), ec);
        }
    }
};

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

// 1. Full Vulkan + WorldStreamer + AssetResidencyManager 8x8 (64-cell) Streaming Stress:
//    - 40+ MiB unique procedural meshes + textures across 64 streamed cells
//    - Strict 12 MiB GPU & CPU residency hard budget (9 MiB soft)
//    - Per-frame GPU upload byte budget (4 MiB/frame) + batched texture staging + threshold mesh compaction
//    - Cross-map teleports (cancelling in-flight async loads), zigzag detail & HLOD outer hysteresis,
//      HLOD <-> detailed cell swaps, corrupt-cell fault injection & hot-repair recovery
//    - Strict 0 VVL errors, 0 SyncVal hazards, bounded peak VRAM delta, and exact 0 live bytes on teardown!
STRATUM_TEST(streaming_stress_gpu_64cell_40mib_bounded_vram_teleports_hlod_recovery) {
    NvmeTempDirGuard tmp("gpu_64cell_40mib");
    const bool req_val = env_flag_set("STRATUM_REQUIRE_VK_VALIDATION");
    const bool req_sync = env_flag_set("STRATUM_VK_SYNC_VALIDATION");
    const bool sw_vk = is_software_vulkan_env();

    {
        test::StreamingStressConfig cfg{};
        cfg.grid_dim = 8u;
        cfg.cell_size_m = 32.0f;
        cfg.load_radius_m = 20.0f;
        cfg.unload_radius_m = 32.0f;
        cfg.hlod_radius_m = 96.0f;
        cfg.hlod_unload_radius_m = 112.0f;
        cfg.max_commits_per_frame = 2u;
        cfg.max_async_loads_in_flight = 6u;
        // 90x90 plane mesh (~388 KiB) + 256x256 RGBA8 texture (256 KiB) => ~644 KiB/cell * 64 = ~40.3 MiB!
        cfg.mesh_grid_res = 90u;
        cfg.texture_dim = 256u;

        auto wres = test::generate_streaming_stress_world(tmp.path / "world", cfg);
        STRATUM_EXPECT_TRUE(wres.has_value());
        if (!wres) return;
        const auto& winfo = *wres;
        STRATUM_EXPECT_EQ(winfo.total_cells, 64u);
        STRATUM_EXPECT_TRUE(winfo.total_dataset_bytes >= 36ULL * kMiB);

        runtime::EngineRuntime rt;
        runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.width = 320u;
        rcfg.height = 180u;
        rcfg.enable_validation = req_val;
        rcfg.require_validation = req_val;
        rcfg.enable_sync_validation = req_sync;
        rcfg.enable_audio = false;
        rcfg.headless_audio = true;
        rcfg.enable_animation = false;
        rcfg.enable_ai = false;
        rcfg.enable_scripts = false;
        rcfg.enable_particles = false;
        rcfg.enable_cloth_hair = false;
        rcfg.enable_ui = false;
        rcfg.enable_job_system = true;
        rcfg.streaming_upload_budget_bytes_per_frame = 1ULL * kMiB;
        rcfg.scene_path = winfo.base_scene_path;

        auto init_st = rt.init(rcfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (!init_st) {
            std::fprintf(stderr, "GPU streaming stress init failed: %s\n", init_st.error().message.c_str());
            return;
        }

        // Enable bindless textures upfront so NextGen PBR targets are already included in baseline_vram
        // (otherwise enabling bindless on cell 0's first texture adds fixed render-target VRAM mid-run).
        {
            render::RendererConfig rmod = rt.renderer().config();
            rmod.enable_bindless_textures = true;
            STRATUM_EXPECT_TRUE(rt.renderer().set_config(rmod).has_value());
        }

        // Strict 12 MiB hard GPU & CPU residency budget across the 40+ MiB 64-cell world!
        constexpr uint64_t kHardBudget = 12ULL * kMiB;
        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 9ULL * kMiB;
        bcfg.cpu_hard_budget_bytes = kHardBudget;
        bcfg.gpu_soft_budget_bytes = 9ULL * kMiB;
        bcfg.gpu_hard_budget_bytes = kHardBudget;
        bcfg.max_async_loads_in_flight = 6u;
        bcfg.max_evictions_per_frame = 8u;
        bcfg.min_frames_before_evict = 1u;
        bcfg.thrash_window_frames = 12u;
        rt.assets().set_residency_budget(bcfg);

        runtime::WorldStreamerConfig wcfg{};
        wcfg.auto_evict_on_unload = true;
        wcfg.deterministic_sync = false;
        STRATUM_EXPECT_TRUE(rt.attach_world_partition(winfo.manifest_path, wcfg).has_value());
        runtime::WorldStreamer* ws = rt.world_streamer();
        STRATUM_EXPECT_TRUE(ws != nullptr && ws->is_initialized());
        if (!ws) return;

        // Baseline VRAM before streaming cells
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        render::FrameStats base_fs{};
        STRATUM_EXPECT_TRUE(rt.flush_and_readback_stats(base_fs).has_value());
        const uint64_t baseline_vram = rt.renderer().vram_stats().tracked_used_bytes;

        uint64_t peak_vram_delta = 0ULL;
        uint64_t peak_gpu_asset_bytes = 0ULL;
        uint64_t peak_residency_gpu = 0ULL;
        uint64_t peak_residency_cpu = 0ULL;
        bool saw_upload_budget_amortization = false;
        std::vector<double> frame_times_ms;

        auto render_step_at = [&](Vec3 cam_pos) {
            const auto t0 = std::chrono::steady_clock::now();
            // Move primary camera with streaming source so frustum renders live streamed geometry & textures!
            rt.world().each<ecs::CameraComponent, ecs::TransformComponent>(
                [&](ecs::Entity, const ecs::CameraComponent&, ecs::TransformComponent& tf) {
                    tf.position = Float3{cam_pos.x, 12.0f, cam_pos.z + 18.0f};
                    tf.dirty = true;
                });
            ws->set_primary_source(cam_pos);
            STRATUM_EXPECT_TRUE(ws->update().has_value());
            auto fres = rt.step_frame(1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(fres.has_value());
            if (fres && fres->streaming_pending_gpu_uploads > 0u) {
                saw_upload_budget_amortization = true;
            }
            const auto t1 = std::chrono::steady_clock::now();
            frame_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

            const uint64_t cur_vram = rt.renderer().vram_stats().tracked_used_bytes;
            if (cur_vram > baseline_vram) {
                peak_vram_delta = std::max(peak_vram_delta, cur_vram - baseline_vram);
            }
            peak_gpu_asset_bytes = std::max(peak_gpu_asset_bytes, rt.renderer().gpu_asset_memory_bytes());
            const auto rs = rt.assets().residency_stats();
            peak_residency_cpu = std::max(peak_residency_cpu, rs.cpu_used_bytes);
            peak_residency_gpu = std::max(peak_residency_gpu, rs.gpu_used_bytes);
            STRATUM_EXPECT_TRUE(rs.cpu_used_bytes <= kHardBudget);
            STRATUM_EXPECT_TRUE(rs.gpu_used_bytes <= kHardBudget);
        };

        // Phase 1: Long-distance fast-travel teleports across all quadrants of the 8x8 world!
        const Vec3 teleports[12] = {
            Vec3(16.0f, 2.0f, 16.0f),
            Vec3(240.0f, 2.0f, 240.0f),
            Vec3(16.0f, 2.0f, 240.0f),
            Vec3(240.0f, 2.0f, 16.0f),
            Vec3(112.0f, 2.0f, 16.0f),
            Vec3(16.0f, 2.0f, 112.0f),
            Vec3(208.0f, 2.0f, 112.0f),
            Vec3(112.0f, 2.0f, 208.0f),
            Vec3(176.0f, 2.0f, 176.0f),
            Vec3(80.0f, 2.0f, 80.0f),
            Vec3(240.0f, 2.0f, 144.0f),
            Vec3(48.0f, 2.0f, 208.0f),
        };
        const uint32_t tp_iters = sw_vk ? 10u : 18u;
        for (uint32_t tp = 0u; tp < tp_iters; ++tp) {
            const Vec3& p = teleports[tp % 12u];
            // Alternate 1-frame interrupt teleports (cancels in-flight jobs!) and multi-frame dwell + render
            const uint32_t dwell = ((tp % 3u) == 0u) ? 1u : (sw_vk ? 3u : 4u);
            for (uint32_t d = 0u; d < dwell; ++d) {
                render_step_at(p);
            }
            if ((tp % 3u) != 0u) {
                STRATUM_EXPECT_TRUE(ws->flush_pending(true).has_value());
                render_step_at(p);
                render_step_at(p);
            }
        }

        // Phase 2: Zigzag boundary oscillation across HLOD outer hysteresis band [96..112] & detail band [20..32]
        render_step_at(Vec3(65.0f, 2.0f, 16.0f));
        STRATUM_EXPECT_TRUE(ws->flush_pending(true).has_value());
        render_step_at(Vec3(65.0f, 2.0f, 16.0f));
        STRATUM_EXPECT_EQ(ws->cell_state(scene::GridCoord{5, 0}), runtime::CellStreamState::HlodOnly);
        const uint64_t unloads_before_zz = ws->stats().total_cells_unloaded;
        const uint64_t hlod_swaps_before_zz = ws->stats().total_hlod_swaps;
        const uint32_t zz_iters = sw_vk ? 10u : 20u;
        for (uint32_t i = 0u; i < zz_iters; ++i) {
            const float x = ((i % 2u) == 0u) ? 58.0f : 65.0f;
            render_step_at(Vec3(x, 2.0f, 16.0f));
            STRATUM_EXPECT_EQ(ws->cell_state(scene::GridCoord{5, 0}), runtime::CellStreamState::HlodOnly);
        }
        STRATUM_EXPECT_EQ(ws->stats().total_cells_unloaded, unloads_before_zz);
        STRATUM_EXPECT_EQ(ws->stats().total_hlod_swaps, hlod_swaps_before_zz);

        // Phase 3: Corrupt cell fault injection + live Vulkan hot-repair recovery!
        render_step_at(Vec3(16.0f, 2.0f, 16.0f));
        STRATUM_EXPECT_TRUE(ws->flush_pending(true).has_value());
        {
            std::ofstream ofs(winfo.corrupt_target_path, std::ios::binary | std::ios::trunc);
            ofs << "scene \"GpuCorruptCell\" { entity \"Bad\" { pos: [invalid_nan, 0, 0] } \n";
        }
        const Vec3 corrupt_pos(
            (static_cast<float>(winfo.corrupt_target_coord.x) + 0.5f) * cfg.cell_size_m,
            2.0f,
            (static_cast<float>(winfo.corrupt_target_coord.z) + 0.5f) * cfg.cell_size_m);
        for (uint32_t f = 0u; f < 3u; ++f) {
            render_step_at(corrupt_pos);
        }
        STRATUM_EXPECT_TRUE(ws->flush_pending(true).has_value());
        STRATUM_EXPECT_NE(ws->cell_state(winfo.corrupt_target_coord), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(ws->stats().total_failed_loads >= 1ULL);

        // Repair cell on disk, retry, render, and verify clean recovery!
        STRATUM_EXPECT_TRUE(scene::save_stscene(winfo.corrupt_target_path, winfo.corrupt_target_valid_doc).has_value());
        ws->retry_failed_cells();
        render_step_at(corrupt_pos);
        STRATUM_EXPECT_TRUE(ws->flush_pending(true).has_value());
        render_step_at(corrupt_pos);
        STRATUM_EXPECT_EQ(ws->cell_state(winfo.corrupt_target_coord), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(ws->stats().total_corrupt_recoveries >= 1ULL);

        // Phase 4: Settle frames so all deferred GPU evictions & compactions retire naturally
        for (uint32_t s = 0u; s < 5u; ++s) {
            render_step_at(corrupt_pos);
        }
        render::FrameStats final_fs{};
        STRATUM_EXPECT_TRUE(rt.flush_and_readback_stats(final_fs).has_value());
        STRATUM_EXPECT_EQ(rt.renderer().pending_deferred_eviction_count(), 0u);

        const auto ws_stats = ws->stats();
        const auto res_stats = rt.assets().residency_stats();
        const uint64_t final_vram_delta = (rt.renderer().vram_stats().tracked_used_bytes > baseline_vram)
            ? (rt.renderer().vram_stats().tracked_used_bytes - baseline_vram) : 0ULL;

        std::printf(
            "  [GPU Streaming Stress] dev=%s | dataset=%.1fMiB | loaded=%llu unloaded=%llu cxl=%llu "
            "hlod_swaps=%llu corrupt_rec=%llu evict=%llu | peak_res_gpu=%.2fMiB peak_gpu_asset=%.2fMiB "
            "peak_vram_delta=%.2fMiB final_vram_delta=%.2fMiB final_gpu_asset=%.2fMiB | "
            "up_meshes=%zu up_tex=%zu | amort=%s\n",
            rt.renderer().context().device_properties().deviceName,
            static_cast<double>(winfo.total_dataset_bytes) / static_cast<double>(kMiB),
            static_cast<unsigned long long>(ws_stats.total_cells_committed),
            static_cast<unsigned long long>(ws_stats.total_cells_unloaded),
            static_cast<unsigned long long>(ws_stats.total_loads_cancelled),
            static_cast<unsigned long long>(ws_stats.total_hlod_swaps),
            static_cast<unsigned long long>(ws_stats.total_corrupt_recoveries),
            static_cast<unsigned long long>(res_stats.evictions_total),
            static_cast<double>(peak_residency_gpu) / static_cast<double>(kMiB),
            static_cast<double>(peak_gpu_asset_bytes) / static_cast<double>(kMiB),
            static_cast<double>(peak_vram_delta) / static_cast<double>(kMiB),
            static_cast<double>(final_vram_delta) / static_cast<double>(kMiB),
            static_cast<double>(rt.renderer().gpu_asset_memory_bytes()) / static_cast<double>(kMiB),
            rt.renderer().uploaded_mesh_count(),
            rt.renderer().uploaded_texture_count(),
            saw_upload_budget_amortization ? "yes" : "n/a");

        STRATUM_EXPECT_TRUE(ws_stats.total_cells_committed >= 10ULL);
        STRATUM_EXPECT_TRUE(ws_stats.total_cells_unloaded >= 6ULL);
        STRATUM_EXPECT_TRUE(ws_stats.total_hlod_swaps >= 4ULL);
        STRATUM_EXPECT_TRUE(res_stats.evictions_total >= 12ULL);
        STRATUM_EXPECT_TRUE(saw_upload_budget_amortization);
        // Peak & final live Vulkan VRAM MUST remain strictly bounded well below the 40+ MiB dataset!
        STRATUM_EXPECT_TRUE(peak_residency_cpu <= kHardBudget);
        STRATUM_EXPECT_TRUE(peak_residency_gpu <= kHardBudget);
        STRATUM_EXPECT_TRUE(peak_vram_delta <= 26ULL * kMiB);
        STRATUM_EXPECT_TRUE(final_vram_delta <= 14ULL * kMiB);
        STRATUM_EXPECT_TRUE(peak_gpu_asset_bytes <= 26ULL * kMiB);

        if (rt.renderer().context().validation_enabled()) {
            STRATUM_EXPECT_EQ(rt.renderer().context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(rt.renderer().context().validation_sync_error_count(), 0ULL);
        }

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 2. CLI `stratum soak --streaming-stress` E2E verification (Vulkan + Software JSON report)
STRATUM_TEST(streaming_stress_gpu_cli_soak_streaming_stress_e2e) {
    NvmeTempDirGuard tmp("cli_stream_stress");
    {
        // Software mode
        std::string sw_json;
        const int rc_sw = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--streaming-stress",
            "--backend", "software",
            "--grid", "8",
            "--frames", "80",
            "--budget-mb", "10",
            "--teleports", "8",
            "--work-dir", tmp.path.string(),
            "--json", "-"
        }, &sw_json);
        STRATUM_EXPECT_EQ(rc_sw, 0);
        auto parsed_sw = scene::parse_json(sw_json);
        STRATUM_EXPECT_TRUE(parsed_sw.has_value() && parsed_sw->is_object());
        if (parsed_sw) {
            STRATUM_EXPECT_TRUE(parsed_sw->find("passed") && parsed_sw->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed_sw->find("total_cells")->number_val), 64u);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed_sw->find("live_bytes")->number_val), 0ULL);
            STRATUM_EXPECT_TRUE(parsed_sw->find("corrupt_cell_recoveries")->number_val >= 1.0);
        }

        // Vulkan GPU mode
        std::string vk_json;
        const int rc_vk = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--streaming-stress",
            "--backend", "vulkan",
            "--grid", "6",
            "--frames", is_software_vulkan_env() ? "36" : "70",
            "--budget-mb", "10",
            "--teleports", "6",
            "--width", "256",
            "--height", "144",
            "--work-dir", tmp.path.string(),
            "--json", "-"
        }, &vk_json);
        STRATUM_EXPECT_EQ(rc_vk, 0);
        auto parsed_vk = scene::parse_json(vk_json);
        STRATUM_EXPECT_TRUE(parsed_vk.has_value() && parsed_vk->is_object());
        if (parsed_vk) {
            STRATUM_EXPECT_TRUE(parsed_vk->find("passed") && parsed_vk->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed_vk->find("total_cells")->number_val), 36u);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed_vk->find("live_bytes")->number_val), 0ULL);
            STRATUM_EXPECT_TRUE(parsed_vk->find("peak_gpu_residency_bytes")->number_val > 0.0);
            STRATUM_EXPECT_TRUE(parsed_vk->find("corrupt_cell_recoveries")->number_val >= 1.0);
        }

        // Small-grid edge case (--grid 2, Vulkan + Software): must unload, reload, and recover corrupt cell!
        std::string vk_g2_json;
        const int rc_vk2 = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--streaming-stress",
            "--backend", "vulkan",
            "--grid", "2",
            "--frames", "24",
            "--budget-mb", "8",
            "--teleports", "4",
            "--width", "256",
            "--height", "144",
            "--work-dir", tmp.path.string(),
            "--json", "-"
        }, &vk_g2_json);
        STRATUM_EXPECT_EQ(rc_vk2, 0);
        auto parsed_g2 = scene::parse_json(vk_g2_json);
        STRATUM_EXPECT_TRUE(parsed_g2.has_value() && parsed_g2->is_object());
        if (parsed_g2) {
            STRATUM_EXPECT_TRUE(parsed_g2->find("passed") && parsed_g2->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed_g2->find("total_cells")->number_val), 4u);
            STRATUM_EXPECT_TRUE(parsed_g2->find("cells_unloaded")->number_val >= 1.0);
            STRATUM_EXPECT_TRUE(parsed_g2->find("corrupt_cell_recoveries")->number_val >= 1.0);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(parsed_g2->find("live_bytes")->number_val), 0ULL);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// 3. TerrainRenderer fence-deferred buffer destruction + VkDescriptorPool chunk growth (>256 sets)
//    + Renderer consecutive-frame defer_evict_mesh fence safety + wait_all dead-VRAM compaction
STRATUM_TEST(streaming_stress_gpu_terrain_deferred_destroy_pool_growth_and_mesh_compact) {
    const bool req_val = env_flag_set("STRATUM_REQUIRE_VK_VALIDATION");
    const bool req_sync = env_flag_set("STRATUM_VK_SYNC_VALIDATION");
    {
        runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.width = 256u;
        rcfg.height = 144u;
        rcfg.enable_validation = req_val;
        rcfg.require_validation = req_val;
        rcfg.enable_sync_validation = req_sync;
        rcfg.enable_audio = false;
        rcfg.headless_audio = true;
        rcfg.enable_animation = false;
        rcfg.enable_ai = false;
        rcfg.enable_scripts = false;
        rcfg.enable_particles = false;
        rcfg.enable_cloth_hair = false;
        rcfg.enable_ui = false;
        rcfg.enable_job_system = true;

        runtime::EngineRuntime rt;
        auto ist = rt.init(rcfg);
        if (!ist) {
            std::printf("  [SKIP] Vulkan unavailable for terrain/mesh deferred stress: %s\n",
                        ist.error().message.c_str());
            return;
        }

        // Camera + sun
        {
            const ecs::Entity cam_e = rt.world().create_entity();
            ecs::TransformComponent ctf{};
            ctf.position = Float3{0.0f, 18.0f, 32.0f};
            rt.world().add_component<ecs::TransformComponent>(cam_e, ctf);
            ecs::CameraComponent cc{};
            cc.primary = true;
            rt.world().add_component<ecs::CameraComponent>(cam_e, cc);

            const ecs::Entity sun_e = rt.world().create_entity();
            ecs::TransformComponent stf{};
            stf.position = Float3{0.0f, 50.0f, 0.0f};
            rt.world().add_component<ecs::TransformComponent>(sun_e, stf);
            ecs::DirectionalLightComponent lc{};
            lc.direction = Float3{-0.3f, -1.0f, -0.3f};
            lc.intensity = 2.0f;
            rt.world().add_component<ecs::DirectionalLightComponent>(sun_e, lc);
        }

        // Part A: 135 simultaneous TerrainComponent entities * 2 frame slots = 270 UBO descriptor sets (>256 pool chunk)
        auto td = std::make_shared<terrain::TerrainData>();
        STRATUM_EXPECT_TRUE(td->create_flat(17u, 17u, 8.0f, 8.0f, 0.0f, 4.0f).has_value());

        std::vector<ecs::Entity> terrain_ents;
        terrain_ents.reserve(160u);
        auto spawn_terrain = [&](uint32_t idx) {
            const ecs::Entity e = rt.world().create_entity();
            const float tx = static_cast<float>(idx % 15u) * 10.0f - 70.0f;
            const float tz = static_cast<float>(idx / 15u) * 10.0f - 45.0f;
            ecs::TransformComponent ttf{};
            ttf.position = Float3{tx, 0.0f, tz};
            rt.world().add_component<ecs::TransformComponent>(e, ttf);
            ecs::TerrainComponent tc{};
            tc.terrain_data = td;
            tc.lod_max_depth = 1u;
            tc.leaf_grid_cells = 16u;
            tc.visible = true;
            tc.cast_shadows = false;
            rt.world().add_component<ecs::TerrainComponent>(e, std::move(tc));
            terrain_ents.push_back(e);
        };

        for (uint32_t i = 0u; i < 135u; ++i) {
            spawn_terrain(i);
        }
        // Step 3 frames across both frame slots -> forces 2nd VkDescriptorPool allocation (>256 sets)
        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_EQ(rt.renderer().terrain_gpu_stats().terrain_count, 135u);

        // Stream/churn terrain entities while GPU frames are actively in flight (exercises deferred_destroys_ + slot reuse)
        uint32_t next_idx = 135u;
        for (int wave = 0; wave < 6; ++wave) {
            const size_t drop = std::min<size_t>(25u, terrain_ents.size());
            for (size_t k = 0u; k < drop; ++k) {
                rt.world().destroy_entity(terrain_ents.back());
                terrain_ents.pop_back();
            }
            for (int add = 0; add < 8; ++add) {
                spawn_terrain(next_idx++);
            }
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }

        // Destroy all remaining terrain entities and step frames so fence-deferred destroys retire cleanly
        for (ecs::Entity e : terrain_ents) {
            rt.world().destroy_entity(e);
        }
        terrain_ents.clear();
        for (int f = 0; f < 4; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_EQ(rt.renderer().terrain_gpu_stats().terrain_count, 0u);

        // Part B: Consecutive-frame defer_evict_mesh fence safety + flush_deferred_evictions(true) uncompacted VRAM compact
        auto mA = rt.assets().load_mesh("proc://cube");
        auto mB = rt.assets().load_mesh("proc://sphere");
        auto mC = rt.assets().load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(mA.has_value() && mB.has_value() && mC.has_value());

        auto spawn_mesh = [&](float x, uint64_t mid) -> ecs::Entity {
            const ecs::Entity e = rt.world().create_entity();
            ecs::TransformComponent tf{};
            tf.position = Float3{x, 1.0f, 0.0f};
            rt.world().add_component<ecs::TransformComponent>(e, tf);
            ecs::MeshRendererComponent mr{};
            mr.mesh_asset_id = mid;
            rt.world().add_component<ecs::MeshRendererComponent>(e, mr);
            rt.world().add_component<ecs::MaterialComponent>(e, ecs::MaterialComponent{});
            return e;
        };

        const ecs::Entity eA = spawn_mesh(-4.0f, *mA);
        const ecs::Entity eB = spawn_mesh(0.0f, *mB);
        const ecs::Entity eC = spawn_mesh(4.0f, *mC);
        (void)eB;

        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

        // Evict mA on frame N (tiny proc mesh -> below 8-mesh / 256 KiB compaction threshold)
        rt.world().destroy_entity(eA);
        STRATUM_EXPECT_TRUE(rt.assets().unload_mesh(*mA));
        STRATUM_EXPECT_TRUE(rt.renderer().defer_evict_mesh(*mA));
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

        // Evict mC on frame N+1 while frame N+1 drew mC -> MUST NOT retire mC prematurely on frame N+2!
        rt.world().destroy_entity(eC);
        STRATUM_EXPECT_TRUE(rt.assets().unload_mesh(*mC));
        STRATUM_EXPECT_TRUE(rt.renderer().defer_evict_mesh(*mC));
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        // mC's retire_at_frame is still in the future on this frame -> still pending!
        STRATUM_EXPECT_TRUE(rt.renderer().pending_deferred_eviction_count() >= 1u);

        // Step 2 more frames so both mA and mC retire into uncompacted dead slots (below compaction threshold)
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        auto fs_before_res = rt.step_frame(1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(fs_before_res.has_value());
        STRATUM_EXPECT_EQ(rt.renderer().pending_deferred_eviction_count(), 0u);
        const uint64_t compacts_before = fs_before_res ? fs_before_res->streaming_mesh_compactions_total : 0ULL;

        // Explicit wait_all flush MUST compact uncompacted dead mesh VRAM (even when deferred queue is empty!)
        (void)rt.renderer().flush_deferred_evictions(true);
        auto fs_after_res = rt.step_frame(1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(fs_after_res.has_value());
        if (fs_after_res) {
            STRATUM_EXPECT_TRUE(fs_after_res->streaming_mesh_compactions_total > compacts_before);
        }

        if (rt.renderer().context().validation_enabled()) {
            STRATUM_EXPECT_EQ(rt.renderer().context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(rt.renderer().context().validation_sync_error_count(), 0ULL);
        }

        rt.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
