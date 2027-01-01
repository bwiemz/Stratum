#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

std::atomic<uint64_t> g_test_dir_seq{0ULL};

bool is_sanitizer_or_debug_build() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(NDEBUG)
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

// NVMe-backed work directory inside build tree (never /tmp tmpfs), cleaned up on scope exit.
struct NvmeTestDir {
    fs::path path;
    explicit NvmeTestDir(std::string_view tag) {
        const uint64_t id = g_test_dir_seq.fetch_add(1ULL, std::memory_order_relaxed);
#ifdef STRATUM_BINARY_DIR
        const fs::path root(STRATUM_BINARY_DIR);
#else
        const fs::path root = fs::current_path();
#endif
        path = root / ("_soak_cpu_test_" + std::string(tag) + "_" +
                       std::to_string(stratum::core::os_pid()) + "_" + std::to_string(id));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeTestDir() {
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

stratum::runtime::GameplaySoakReport make_synthetic_passing_report() {
    stratum::runtime::GameplaySoakReport rep{};
    rep.schema_version = stratum::runtime::kGameplaySoakReportSchemaVersion;
    rep.backend = "cpu";
    rep.gpu_device_name = "";
    rep.gpu_enabled = false;
    rep.requested_hours = 4.0;
    rep.simulated_hours = 4.0;
    rep.total_ticks = 864000ULL;
    rep.warmup_ticks = 3600ULL;
    rep.wall_elapsed_sec = 42.5;
    rep.rendered_frames = 0ULL;
    rep.save_reload_cycles = 16ULL;
    rep.stream_cell_loads = 320ULL;
    rep.stream_cell_unloads = 312ULL;
    rep.asset_evictions = 960ULL;
    rep.combat_waves_completed = 1440ULL;
    rep.raycasts_executed = 86400ULL;
    rep.trigger_callbacks_fired = 7200ULL;
    rep.motion_matching_searches = 96000ULL;
    rep.ik_solves = 144000ULL;
    rep.undo_redo_cycles = 480ULL;
    rep.audio_voices_spawned = 8640ULL;
    rep.particle_bursts = 1440ULL;
    rep.nan_count = 0ULL;
    rep.vvl_error_count = 0ULL;
    rep.vvl_sync_error_count = 0ULL;
    rep.aborted_catastrophic_rss = false;
    for (uint64_t i = 0ULL; i < 6ULL; ++i) {
        stratum::runtime::SoakSamplePoint sp{};
        sp.sim_ticks = 3600ULL + i * 172080ULL;
        sp.sim_hours = static_cast<double>(sp.sim_ticks) / stratum::runtime::kGameplaySoakTicksPerHour60Hz;
        sp.tracked_live_bytes = 2048ULL * 1024ULL;
        sp.rss_mib = 128.0 + 0.1 * static_cast<double>(i);
        sp.vram_used_mib = 0.0;
        sp.vram_fragmentation_pct = 0.0;
        sp.ecs_live_entities = 24u;
        sp.ecs_slot_capacity = 32u;
        sp.ecs_archetype_count = 8u;
        sp.ecs_recycled_count = 1000ULL * (i + 1ULL);
        sp.asset_resident_bytes = 1024ULL * 1024ULL;
        sp.p50_tick_ms = 0.04;
        sp.p99_tick_ms = 0.10;
        sp.save_reload_cycles = i * 3ULL;
        sp.stream_cell_loads = i * 50ULL;
        sp.stream_cell_unloads = i * 48ULL;
        rep.samples.push_back(sp);
    }
    rep.drift = stratum::runtime::compute_gameplay_soak_drift(
        rep.samples, rep.warmup_ticks, 0ULL, false, 32.0);
    rep.passed = true;
    return rep;
}

// Samples of an hour-long real-time run, one per minute after a minute of warm-up
std::vector<stratum::runtime::SoakSamplePoint> make_hour_of_samples(const std::function<double(double)>& rss_mib_at_minute) {
    std::vector<stratum::runtime::SoakSamplePoint> out;
    for (uint64_t m = 1ULL; m <= 61ULL; ++m) {
        stratum::runtime::SoakSamplePoint sp{};
        sp.sim_ticks = m * 3600ULL;
        sp.rss_mib = rss_mib_at_minute(static_cast<double>(m - 1ULL));
        sp.tracked_live_bytes = 1024ULL * 1024ULL;
        out.push_back(sp);
    }
    return out;
}

bool has_violation(const stratum::runtime::GameplaySoakReport& rep, std::string_view text) {
    return std::ranges::any_of(rep.violations, [&](const std::string& v) { return v.find(text) != std::string::npos; });
}

stratum::runtime::GameplaySoakConfig small_soak_config(const fs::path& dir, uint64_t ticks) {
    stratum::runtime::GameplaySoakConfig cfg{};
    cfg.override_total_ticks = ticks;
    cfg.warmup_ticks = 30ULL;
    cfg.sample_interval_ticks = 30ULL;
    cfg.save_reload_cycles = 1u;
    cfg.work_dir = dir;
    cfg.max_rss_drift_mib = 0.0;
    cfg.max_p99_ratio = 0.0;
    // A shared test machine can hold up any frame, so the time limits are tested with exact numbers instead
    cfg.max_late_frame_pct = 0.0;
    cfg.max_longest_frame_ms = 0.0;
    cfg.max_lost_time_pct = 0.0;
    return cfg;
}

} // namespace

STRATUM_TEST(gameplay_soak_cpu_multi_system_accelerated_and_zero_leaks) {
    NvmeTestDir tmp("accel");
    const bool slow_build = is_sanitizer_or_debug_build();

    stratum::runtime::GameplaySoakConfig cfg{};
    cfg.backend = "cpu";
    cfg.enable_gpu = false;
    cfg.override_total_ticks = slow_build ? 480ULL : 1800ULL;
    cfg.warmup_ticks = slow_build ? 80ULL : 240ULL;
    cfg.sample_interval_ticks = slow_build ? 80ULL : 240ULL;
    cfg.save_reload_cycles = slow_build ? 2u : 3u;
    cfg.entity_churn_interval_ticks = 40u;
    cfg.entity_churn_batch = 6u;
    cfg.combat_wave_interval_ticks = 120u;
    cfg.scene_undo_redo_interval_ticks = 240u;
    cfg.asset_churn_interval_ticks = 180u;
    cfg.stream_update_interval_ticks = 15u;
    cfg.stream_cell_grid_dim = 4u;
    cfg.work_dir = tmp.path;
    cfg.max_tracked_drift_mib = 1.0;
    cfg.max_p99_ratio = slow_build ? 6.0 : 4.0;
    cfg.max_rss_drift_mib = is_sanitizer_build() ? 0.0 : 32.0;

    auto res = stratum::runtime::run_gameplay_soak(cfg);
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        const auto& rep = *res;
        STRATUM_EXPECT_EQ(rep.total_ticks, cfg.override_total_ticks);
        STRATUM_EXPECT_EQ(rep.nan_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.drift.leaked_bytes_after_teardown, 0ULL);
        STRATUM_EXPECT_TRUE(rep.save_reload_cycles >= cfg.save_reload_cycles);
        STRATUM_EXPECT_TRUE(rep.stream_cell_loads >= 1ULL);
        STRATUM_EXPECT_TRUE(rep.stream_cell_loads >= rep.stream_cell_unloads);
        STRATUM_EXPECT_TRUE(
            (rep.stream_cell_loads - rep.stream_cell_unloads) <=
            static_cast<uint64_t>(cfg.stream_cell_grid_dim) * cfg.stream_cell_grid_dim);
        STRATUM_EXPECT_TRUE(rep.asset_evictions >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.combat_waves_completed >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.raycasts_executed >= 20ULL);
        STRATUM_EXPECT_TRUE(rep.trigger_callbacks_fired >= 1ULL);
        STRATUM_EXPECT_TRUE(rep.motion_matching_searches >= 1ULL);
        STRATUM_EXPECT_TRUE(rep.ik_solves >= 20ULL);
        STRATUM_EXPECT_TRUE(rep.undo_redo_cycles >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.audio_voices_spawned >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.particle_bursts >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.drift.total_ecs_recycled >= 12ULL);
        STRATUM_EXPECT_TRUE(rep.drift.max_ecs_slot_capacity < 256u);
        STRATUM_EXPECT_TRUE(rep.samples.size() >= 4u);
        STRATUM_EXPECT_TRUE(rep.passed);
        if (!rep.passed) {
            for (const std::string& v : rep.violations) {
                std::fprintf(stderr, "  [CPU GAMEPLAY SOAK VIOLATION] %s\n", v.c_str());
            }
        }

        // Strict deterministic JSON round-trip check
        const std::string json_txt = stratum::runtime::format_gameplay_soak_report_json(rep, 2);
        auto parsed = stratum::runtime::parse_gameplay_soak_report_json(json_txt);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            STRATUM_EXPECT_EQ(parsed->total_ticks, rep.total_ticks);
            STRATUM_EXPECT_EQ(parsed->save_reload_cycles, rep.save_reload_cycles);
            STRATUM_EXPECT_EQ(parsed->samples.size(), rep.samples.size());
            STRATUM_EXPECT_EQ(parsed->passed, rep.passed);
            STRATUM_EXPECT_EQ(parsed->drift.leaked_bytes_after_teardown, 0ULL);
        }
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_software_rhi_rendering_zero_leaks) {
    NvmeTestDir tmp("sw_rhi");

    stratum::runtime::GameplaySoakConfig cfg{};
    cfg.backend = "software";
    cfg.enable_gpu = false;
    cfg.render_width = 128u;
    cfg.render_height = 72u;
    cfg.render_every_n_ticks = 60u;
    cfg.override_total_ticks = 240ULL;
    cfg.warmup_ticks = 60ULL;
    cfg.sample_interval_ticks = 60ULL;
    cfg.save_reload_cycles = 1u;
    cfg.entity_churn_interval_ticks = 60u;
    cfg.combat_wave_interval_ticks = 120u;
    cfg.scene_undo_redo_interval_ticks = 120u;
    cfg.asset_churn_interval_ticks = 120u;
    cfg.work_dir = tmp.path;
    cfg.max_rss_drift_mib = is_sanitizer_build() ? 0.0 : 32.0;
    cfg.max_p99_ratio = 8.0;

    auto res = stratum::runtime::run_gameplay_soak(cfg);
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        STRATUM_EXPECT_EQ(res->backend, std::string("software"));
        STRATUM_EXPECT_TRUE(res->rendered_frames >= 4ULL);
        STRATUM_EXPECT_EQ(res->drift.leaked_bytes_after_teardown, 0ULL);
        STRATUM_EXPECT_TRUE(res->passed);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_negative_fault_injection_drift_leak_p99_rss_nan) {
    NvmeTestDir tmp("neg");

    // 1. Live tracked memory leak injection MUST fail tracked_drift_mib AND teardown leak check
    {
        constexpr size_t kLeakChunk = 65536u;
        std::vector<void*> leaked_ptrs;

        stratum::runtime::GameplaySoakConfig cfg{};
        cfg.backend = "cpu";
        cfg.override_total_ticks = 200ULL;
        cfg.warmup_ticks = 40ULL;
        cfg.sample_interval_ticks = 40ULL;
        cfg.save_reload_cycles = 0u;
        cfg.entity_churn_interval_ticks = 0u;
        cfg.combat_wave_interval_ticks = 0u;
        cfg.scene_undo_redo_interval_ticks = 0u;
        cfg.asset_churn_interval_ticks = 0u;
        cfg.enable_streaming = false;
        cfg.work_dir = tmp.path;
        cfg.max_rss_drift_mib = 0.0;
        cfg.max_p99_ratio = 0.0;
        cfg.max_tracked_drift_mib = 0.20;
        cfg.require_zero_teardown_leaks = true;

        stratum::runtime::GameplaySoakHooks hooks{};
        hooks.on_after_tick = [&](stratum::runtime::SimulationSession&, uint64_t tick) -> stratum::Status {
            if (tick >= 40ULL && (tick % 10ULL) == 0ULL) {
                void* p = stratum::tracked_alloc(kLeakChunk, 16u, stratum::MemoryTag::Particles);
                if (!p) {
                    return std::unexpected(stratum::make_error(
                        stratum::ErrorCode::OutOfMemory, "injected leak alloc failed"));
                }
                leaked_ptrs.push_back(p);
            }
            return {};
        };

        auto res = stratum::runtime::run_gameplay_soak(cfg, std::move(hooks));
        for (void* p : leaked_ptrs) {
            stratum::tracked_free(p, kLeakChunk, stratum::MemoryTag::Particles);
        }
        leaked_ptrs.clear();

        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_FALSE(res->passed);
            STRATUM_EXPECT_TRUE(res->drift.tracked_drift_mib > 0.5);
            STRATUM_EXPECT_TRUE(res->drift.leaked_bytes_after_teardown >= 16ULL * kLeakChunk);
            bool saw_tracked = false;
            bool saw_teardown = false;
            for (const std::string& v : res->violations) {
                if (v.find("tracked_drift_mib") != std::string::npos) saw_tracked = true;
                if (v.find("leaked_bytes_after_teardown") != std::string::npos) saw_teardown = true;
            }
            STRATUM_EXPECT_TRUE(saw_tracked);
            STRATUM_EXPECT_TRUE(saw_teardown);
        }
    }

    // 2. NaN transform fault injection MUST fail with nan_count > 0 and 0 teardown leaks
    {
        stratum::runtime::GameplaySoakConfig cfg{};
        cfg.backend = "cpu";
        cfg.override_total_ticks = 120ULL;
        cfg.warmup_ticks = 20ULL;
        cfg.sample_interval_ticks = 50ULL;
        cfg.save_reload_cycles = 0u;
        cfg.entity_churn_interval_ticks = 0u;
        cfg.combat_wave_interval_ticks = 0u;
        cfg.scene_undo_redo_interval_ticks = 0u;
        cfg.asset_churn_interval_ticks = 0u;
        cfg.enable_streaming = false;
        cfg.work_dir = tmp.path;
        cfg.max_rss_drift_mib = 0.0;
        cfg.max_p99_ratio = 0.0;

        stratum::runtime::GameplaySoakHooks hooks{};
        hooks.on_after_tick = [](stratum::runtime::SimulationSession& sim, uint64_t tick) -> stratum::Status {
            if (tick == 40ULL) {
                const stratum::ecs::Entity e = sim.world().create_entity();
                stratum::ecs::TransformComponent tf{};
                tf.position = {std::nanf(""), 0.0f, 0.0f};
                sim.world().add_component(e, tf);
            }
            return {};
        };

        auto res = stratum::runtime::run_gameplay_soak(cfg, std::move(hooks));
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_FALSE(res->passed);
            STRATUM_EXPECT_TRUE(res->nan_count > 0ULL);
            STRATUM_EXPECT_EQ(res->drift.leaked_bytes_after_teardown, 0ULL);
        }
    }

    // 3. Catastrophic RSS limit breach (1 MiB) MUST abort immediately and fail cleanly with 0 leaks
    {
        stratum::runtime::GameplaySoakConfig cfg{};
        cfg.backend = "cpu";
        cfg.override_total_ticks = 2400ULL;
        cfg.warmup_ticks = 100ULL;
        cfg.sample_interval_ticks = 600ULL;
        cfg.save_reload_cycles = 0u;
        cfg.enable_streaming = false;
        cfg.work_dir = tmp.path;
        cfg.catastrophic_rss_limit_mib = 1ULL;
        cfg.max_rss_drift_mib = 0.0;
        cfg.max_p99_ratio = 0.0;

        auto res = stratum::runtime::run_gameplay_soak(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_TRUE(res->aborted_catastrophic_rss);
            STRATUM_EXPECT_FALSE(res->passed);
            STRATUM_EXPECT_TRUE(res->total_ticks <= 600ULL);
            STRATUM_EXPECT_EQ(res->drift.leaked_bytes_after_teardown, 0ULL);
        }
    }

    // 4. Synthetic drift/P99/VRAM/fragmentation/VVL negative threshold checks MUST fail strictly
    {
        auto rep = make_synthetic_passing_report();
        rep.gpu_enabled = true;
        rep.samples.back().rss_mib = rep.samples.front().rss_mib + 50.0;
        rep.samples[rep.samples.size() - 2u].rss_mib = rep.samples.front().rss_mib + 40.0;
        rep.samples.back().vram_used_mib = 96.0;
        rep.samples[rep.samples.size() - 2u].vram_used_mib = 88.0;
        rep.samples.front().vram_used_mib = 40.0;
        rep.samples[1u].vram_used_mib = 40.0;
        rep.samples.back().vram_fragmentation_pct = 55.0;
        rep.samples.back().p99_tick_ms = 0.50;
        rep.samples[rep.samples.size() - 2u].p99_tick_ms = 0.45;
        rep.vvl_error_count = 1ULL;
        rep.vvl_sync_error_count = 2ULL;

        stratum::runtime::GameplaySoakConfig strict_cfg{};
        strict_cfg.max_rss_drift_mib = 10.0;
        strict_cfg.max_vram_drift_mib = 8.0;
        strict_cfg.max_vram_fragmentation_pct = 25.0;
        strict_cfg.max_p99_ratio = 2.0;
        strict_cfg.require_zero_vvl_errors = true;

        rep.drift = stratum::runtime::compute_gameplay_soak_drift(
            rep.samples, rep.warmup_ticks, 0ULL, true, strict_cfg.max_rss_drift_mib);
        rep.violations.clear();
        stratum::runtime::evaluate_gameplay_soak_gates(rep, strict_cfg);
        STRATUM_EXPECT_FALSE(rep.passed);

        bool saw_rss = false;
        bool saw_vram = false;
        bool saw_frag = false;
        bool saw_p99 = false;
        bool saw_vvl = false;
        bool saw_sync = false;
        for (const std::string& v : rep.violations) {
            if (v.find("rss_drift_mib") != std::string::npos) saw_rss = true;
            if (v.find("vram_drift_mib") != std::string::npos) saw_vram = true;
            if (v.find("peak_vram_fragmentation_pct") != std::string::npos) saw_frag = true;
            if (v.find("p99_degradation_ratio") != std::string::npos) saw_p99 = true;
            if (v.find("vvl_error_count") != std::string::npos) saw_vvl = true;
            if (v.find("vvl_sync_error_count") != std::string::npos) saw_sync = true;
        }
        STRATUM_EXPECT_TRUE(saw_rss);
        STRATUM_EXPECT_TRUE(saw_vram);
        STRATUM_EXPECT_TRUE(saw_frag);
        STRATUM_EXPECT_TRUE(saw_p99);
        STRATUM_EXPECT_TRUE(saw_vvl);
        STRATUM_EXPECT_TRUE(saw_sync);
    }

    // 4a. A software GPU keeps its video memory in the process: growth that the video memory gate judges must not count
    // against the RSS gate as well, but everything beyond it still must. The first numbers are from a CI run on llvmpipe.
    {
        const auto judge = [](double rss_rise, double vram_rise, bool software, double max_vram_drift = 32.0) {
            auto rep = make_synthetic_passing_report();
            rep.gpu_enabled = true;
            rep.gpu_is_software = software;
            for (size_t i = 0u; i < rep.samples.size(); ++i) {
                const bool late = i * 2u >= rep.samples.size();
                rep.samples[i].rss_mib = 300.0 + (late ? rss_rise : 0.0);
                rep.samples[i].vram_used_mib = 100.0 + (late ? vram_rise : 0.0);
            }
            stratum::runtime::GameplaySoakConfig gate{};
            gate.max_rss_drift_mib = 64.0;
            gate.max_vram_drift_mib = max_vram_drift;
            rep.drift = stratum::runtime::compute_gameplay_soak_drift(
                rep.samples, rep.warmup_ticks, 0ULL, true, gate.max_rss_drift_mib);
            rep.violations.clear();
            stratum::runtime::evaluate_gameplay_soak_gates(rep, gate);
            return rep.passed;
        };
        STRATUM_EXPECT_TRUE(judge(64.42, 23.08, true));
        STRATUM_EXPECT_FALSE(judge(64.42, 23.08, false)); // a real GPU has memory of its own
        STRATUM_EXPECT_FALSE(judge(88.0, 23.08, true));   // 64.92 MiB are not video memory
        STRATUM_EXPECT_FALSE(judge(64.42, 0.0, true));
        STRATUM_EXPECT_TRUE(judge(50.0, -23.08, true));   // shrinking video memory is not held against the process
        STRATUM_EXPECT_FALSE(judge(40.0, 33.0, true));    // and its own gate still works
        STRATUM_EXPECT_FALSE(judge(520.0, 500.0, true, 0.0)); // with that gate off, the RSS gate judges everything

        auto rep = make_synthetic_passing_report();
        rep.gpu_is_software = true;
        stratum::scene::JsonValue json = stratum::runtime::gameplay_soak_report_to_json(rep);
        auto back = stratum::runtime::parse_gameplay_soak_report_json(stratum::scene::dump_json(json, 2));
        STRATUM_EXPECT_TRUE(back.has_value() && back->gpu_is_software);
        std::string old = stratum::scene::dump_json(json, 2);
        const size_t key = old.find("\"gpu_is_software\"");
        STRATUM_EXPECT_TRUE(key != std::string::npos);
        if (key == std::string::npos) return;
        old.erase(key, old.find('\n', key) - key); // a report from before the field existed
        back = stratum::runtime::parse_gameplay_soak_report_json(old);
        STRATUM_EXPECT_TRUE(back.has_value() && !back->gpu_is_software);
    }

    // 4b. Zero-baseline P99 degradation MUST NOT bypass the P99 failure gate!
    {
        auto rep = make_synthetic_passing_report();
        for (size_t i = 0u; i < rep.samples.size(); ++i) {
            rep.samples[i].p99_tick_ms = (i < 3u) ? 0.0 : 0.75;
        }
        stratum::runtime::GameplaySoakConfig strict_cfg{};
        strict_cfg.max_p99_ratio = 2.0;
        rep.drift = stratum::runtime::compute_gameplay_soak_drift(
            rep.samples, rep.warmup_ticks, 0ULL, false, 32.0);
        STRATUM_EXPECT_TRUE(rep.drift.early_p99_tick_ms == 0.0);
        STRATUM_EXPECT_TRUE(rep.drift.p99_degradation_ratio > 1e6);
        rep.violations.clear();
        stratum::runtime::evaluate_gameplay_soak_gates(rep, strict_cfg);
        STRATUM_EXPECT_FALSE(rep.passed);
        bool saw_p99 = false;
        for (const std::string& v : rep.violations) {
            if (v.find("p99_degradation_ratio") != std::string::npos) saw_p99 = true;
        }
        STRATUM_EXPECT_TRUE(saw_p99);
    }

    // 4c. Short windows: one scheduler burst is not degradation, a slowdown larger than a burst is
    {
        auto passes = [](uint64_t window_ticks, double early_ms, double late_ms, double max_ratio) {
            auto rep = make_synthetic_passing_report();
            for (size_t i = 0u; i < rep.samples.size(); ++i) {
                rep.samples[i].sim_ticks = window_ticks * (i + 1u);
                rep.samples[i].p99_tick_ms = (i < 3u) ? early_ms : late_ms;
            }
            rep.warmup_ticks = window_ticks;
            stratum::runtime::GameplaySoakConfig cfg{};
            cfg.max_p99_ratio = max_ratio;
            rep.drift = stratum::runtime::compute_gameplay_soak_drift(
                rep.samples, rep.warmup_ticks, 0ULL, false, 32.0);
            rep.violations.clear();
            stratum::runtime::evaluate_gameplay_soak_gates(rep, cfg);
            return rep.passed;
        };
        // Recorded in a run that shared its CPU: 0.13 ms ticks, ratio 9.6
        STRATUM_EXPECT_TRUE(passes(240ULL, 0.1337, 1.2825, 4.0));
        STRATUM_EXPECT_FALSE(passes(240ULL, 0.1337, 4.0, 4.0));
        STRATUM_EXPECT_FALSE(passes(80ULL, 0.1337, 6.0, 4.0));
        // Over windows of a long soak the same rise is a real slowdown
        STRATUM_EXPECT_FALSE(passes(36000ULL, 0.1337, 1.2825, 4.0));
        STRATUM_EXPECT_TRUE(passes(36000ULL, 0.1337, 0.2, 4.0));
        // A limit below 1 is judged on the ratio alone, also when the late ticks are faster
        STRATUM_EXPECT_FALSE(passes(240ULL, 0.1, 0.1, 0.5));
        STRATUM_EXPECT_FALSE(passes(240ULL, 0.1, 0.08, 0.5));
        STRATUM_EXPECT_TRUE(passes(240ULL, 0.1, 0.04, 0.5));
    }

    // 5. Invalid, overflowing, and over-cap config parameters rejected with InvalidArgument (never truncated/UB)
    {
        stratum::runtime::GameplaySoakConfig bad{};
        bad.simulated_hours = 0.0;
        bad.override_total_ticks = 0ULL;
        STRATUM_EXPECT_EQ(stratum::runtime::resolve_gameplay_soak_total_ticks(bad), 0ULL);
        auto r = stratum::runtime::run_gameplay_soak(bad);
        STRATUM_EXPECT_FALSE(r.has_value());
        if (!r) {
            STRATUM_EXPECT_EQ(r.error().code, stratum::ErrorCode::InvalidArgument);
        }

        // Overflowing hours (1e30) must NOT UB in std::llround
        stratum::runtime::GameplaySoakConfig huge_h{};
        huge_h.simulated_hours = 1e30;
        STRATUM_EXPECT_EQ(stratum::runtime::resolve_gameplay_soak_total_ticks(huge_h), 0ULL);
        auto r_huge = stratum::runtime::run_gameplay_soak(huge_h);
        STRATUM_EXPECT_FALSE(r_huge.has_value());
        if (!r_huge) {
            STRATUM_EXPECT_EQ(r_huge.error().code, stratum::ErrorCode::InvalidArgument);
        }

        // Hours exceeding max_absolute_iterations (24h = 5,184,000 > 2,000,000) must be rejected, not silently truncated
        stratum::runtime::GameplaySoakConfig over_h{};
        over_h.simulated_hours = 24.0;
        STRATUM_EXPECT_EQ(stratum::runtime::resolve_gameplay_soak_total_ticks(over_h), 0ULL);
        auto r_over = stratum::runtime::run_gameplay_soak(over_h);
        STRATUM_EXPECT_FALSE(r_over.has_value());
        if (!r_over) {
            STRATUM_EXPECT_EQ(r_over.error().code, stratum::ErrorCode::InvalidArgument);
        }

        // Override ticks exceeding max_absolute_iterations must also be rejected
        stratum::runtime::GameplaySoakConfig over_t{};
        over_t.override_total_ticks = over_t.max_absolute_iterations + 1ULL;
        STRATUM_EXPECT_EQ(stratum::runtime::resolve_gameplay_soak_total_ticks(over_t), 0ULL);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_json_parser_strictness) {
    const auto rep = make_synthetic_passing_report();
    const std::string good_json = stratum::runtime::format_gameplay_soak_report_json(rep, 2);

    // 1. Valid report parses identically
    {
        auto parsed = stratum::runtime::parse_gameplay_soak_report_json(good_json);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            STRATUM_EXPECT_EQ(parsed->schema_version, 1u);
            STRATUM_EXPECT_EQ(parsed->total_ticks, 864000ULL);
            STRATUM_EXPECT_EQ(parsed->samples.size(), rep.samples.size());
            STRATUM_EXPECT_NEAR(parsed->drift.p99_degradation_ratio, 1.0, 1e-6);
            STRATUM_EXPECT_TRUE(parsed->passed);
        }
    }

    // 2. Malformed JSON & non-object root rejected
    STRATUM_EXPECT_FALSE(stratum::runtime::parse_gameplay_soak_report_json("{not valid").has_value());
    STRATUM_EXPECT_FALSE(stratum::runtime::parse_gameplay_soak_report_json("[]").has_value());

    // 3. Helper mutating JSON object to test strict rejection cases
    auto expect_rejected = [&](auto mutator) {
        auto jv = stratum::scene::parse_json(good_json);
        STRATUM_EXPECT_TRUE(jv.has_value());
        if (!jv) return;
        mutator(*jv);
        const std::string mutated = stratum::scene::dump_json(*jv, 0);
        auto res = stratum::runtime::parse_gameplay_soak_report_json(mutated);
        STRATUM_EXPECT_FALSE(res.has_value());
    };

    expect_rejected([](stratum::scene::JsonValue& j) { j.set("schema_version", 99.0); });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("unknown_root_key", 1.0); });
    expect_rejected([](stratum::scene::JsonValue& j) {
        std::erase_if(j.object_val, [](const auto& kv) { return kv.first == "backend"; });
    });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("total_ticks", -10.0); });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("total_ticks", 12.5); });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("live_bytes", 999.0); });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("mode", std::string("wrong_mode")); });
    expect_rejected([](stratum::scene::JsonValue& j) {
        std::erase_if(j.object_val, [](const auto& kv) { return kv.first == "mode"; });
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* v = j.find("violations")) v->push_back(std::string("injected_violation"));
    });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("passed", false); });
    expect_rejected([](stratum::scene::JsonValue& j) { j.set("warmup_ticks", 999999.0); });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* s = j.find("samples"); s && s->array_val.size() >= 2u) {
            s->array_val[1].set("sim_ticks", 100.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* s = j.find("samples"); s && !s->array_val.empty()) {
            s->array_val.back().set("sim_ticks", 999999.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* s = j.find("samples"); s && !s->array_val.empty()) {
            s->array_val.back().set("save_reload_cycles", 999.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* s = j.find("samples"); s && !s->array_val.empty()) {
            s->array_val.back().set("stream_cell_loads", 9999.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* s = j.find("samples"); s && !s->array_val.empty()) {
            s->array_val.back().set("vvl_error_count", 1.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* d = j.find("drift")) {
            d->set("late_gpu_slab_count", 5.0);
            d->set("peak_gpu_slab_count", 2.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* d = j.find("drift")) {
            d->set("late_gpu_descriptor_pool_count", 4.0);
            d->set("peak_gpu_descriptor_pool_count", 1.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* d = j.find("drift")) d->set("unknown_drift_key", 1.0);
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* s = j.find("samples"); s && !s->array_val.empty()) {
            s->array_val[0].set("unknown_sample_key", 1.0);
        }
    });
    expect_rejected([](stratum::scene::JsonValue& j) {
        if (auto* v = j.find("violations")) v->push_back(42.0);
    });

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_cli_and_aether_citadel_multicycle_cpu_e2e) {
    NvmeTestDir tmp("cli_e2e");

#ifdef STRATUM_CLI_BIN
    // 1. Live `stratum soak --gameplay-soak --json` CPU run (clean stdout JSON + --output-report)
    {
        const fs::path report_path = tmp.path / "cli_cpu_soak_report.json";
        std::vector<std::string> args = {
            STRATUM_CLI_BIN, "soak",
            "--gameplay-soak",
            "--backend", "cpu",
            "--ticks", "360",
            "--warmup-ticks", "60",
            "--sample-interval-ticks", "60",
            "--save-cycles", "2",
            "--work-dir", tmp.path.string(),
            "--output-report", report_path.string(),
            "--json"
        };
        if (is_sanitizer_build()) {
            args.push_back("--max-rss-drift-mib");
            args.push_back("0");
            args.push_back("--max-p99-ratio");
            args.push_back("10");
        }
        std::string stdout_json;
        const int rc = run_subprocess(args, &stdout_json);
        STRATUM_EXPECT_EQ(rc, 0);
        STRATUM_EXPECT_TRUE(fs::exists(report_path));

        auto parsed_stdout = stratum::runtime::parse_gameplay_soak_report_json(stdout_json);
        STRATUM_EXPECT_TRUE(parsed_stdout.has_value());
        if (parsed_stdout) {
            STRATUM_EXPECT_TRUE(parsed_stdout->passed);
            STRATUM_EXPECT_EQ(parsed_stdout->total_ticks, 360ULL);
            STRATUM_EXPECT_EQ(parsed_stdout->drift.leaked_bytes_after_teardown, 0ULL);
        }
        auto parsed_file = stratum::runtime::parse_gameplay_soak_report_json(read_text_file(report_path));
        STRATUM_EXPECT_TRUE(parsed_file.has_value());
    }

    // 2. Negative CLI: artificially tightened --max-p99-ratio MUST fail non-zero with valid JSON
    {
        std::string stdout_json;
        const int rc = run_subprocess({
            STRATUM_CLI_BIN, "soak",
            "--gameplay-soak",
            "--backend", "cpu",
            "--ticks", "180",
            "--warmup-ticks", "30",
            "--sample-interval-ticks", "30",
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

    // 3. Negative CLI: invalid --hours, overflow --hours, over-cap --hours, and stray positional args
    for (const std::vector<std::string>& bad_args : std::vector<std::vector<std::string>>{
             {STRATUM_CLI_BIN, "soak", "--gameplay-soak", "--hours", "-1.5", "--json"},
             {STRATUM_CLI_BIN, "soak", "--gameplay-soak", "--hours", "1e30", "--json"},
             {STRATUM_CLI_BIN, "soak", "--gameplay-soak", "--hours", "24", "--json"},
             {STRATUM_CLI_BIN, "soak", "--gameplay-soak", "not_a_flag", "--ticks", "60", "--json"}}) {
        std::string stdout_json;
        const int rc = run_subprocess(bad_args, &stdout_json);
        STRATUM_EXPECT_EQ(rc, 2);
        auto parsed = stratum::scene::parse_json(stdout_json);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed") && !parsed->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("error") && parsed->find("error")->is_string() &&
                                !parsed->find("error")->string_val.empty());
        }
    }
#endif

#ifdef STRATUM_AETHER_CITADEL_PATH
    // 4. Multi-cycle Aether Citadel sustained playthrough soak (--soak-cycles 2, Software RHI)
    {
        const fs::path aether_report = tmp.path / "aether_soak_cpu.json";
        std::vector<std::string> args = {
            STRATUM_AETHER_CITADEL_PATH,
            "--headless",
            "--backend", "software",
            "--width", "320",
            "--height", "180",
            "--sim-ticks", "160",
            "--soak-cycles", "2",
            "--json-report", aether_report.string()
        };
        if (is_sanitizer_build()) {
            args.push_back("--max-rss-drift-mib");
            args.push_back("0");
            args.push_back("--max-p99-ratio");
            args.push_back("10");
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
            STRATUM_EXPECT_TRUE(parsed->find("soak_cycles_completed") &&
                                static_cast<uint32_t>(parsed->find("soak_cycles_completed")->number_val) == 2u);
            if (const auto* sr = parsed->find("soak_report")) {
                auto rep_res = stratum::runtime::parse_gameplay_soak_report_json(
                    stratum::scene::dump_json(*sr, 0));
                STRATUM_EXPECT_TRUE(rep_res.has_value());
                if (rep_res) {
                    STRATUM_EXPECT_TRUE(rep_res->passed);
                    STRATUM_EXPECT_EQ(rep_res->drift.leaked_bytes_after_teardown, 0ULL);
                }
            }
        }
    }
#endif

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_residency_and_reconcile_edge_cases_cpu) {
    // 1. AssetRegistry::is_restreamable_uri & AssetResidencyManager record cleanup on unpin / fail / abort
    {
        stratum::assets::AssetRegistry reg;
        auto cube_res = reg.load_mesh("proc://cube");
        STRATUM_EXPECT_TRUE(cube_res.has_value());
        const uint64_t cube_id = *cube_res;

        // Custom runtime-only proc:// mesh is NOT supported by generate_procedural_mesh -> non-restreamable!
        const uint64_t custom_id = reg.register_mesh("proc://aether_hero_biped", stratum::assets::make_cube_mesh());
        const auto cube_rec = reg.residency_manager().record(cube_id, stratum::assets::AssetKind::Mesh);
        const auto custom_rec = reg.residency_manager().record(custom_id, stratum::assets::AssetKind::Mesh);
        STRATUM_EXPECT_TRUE(cube_rec.has_value() && cube_rec->source.restreamable);
        STRATUM_EXPECT_TRUE(custom_rec.has_value() && !custom_rec->source.restreamable);

        // Pin -> unload while pinned (record retained while pin_count > 0) -> unpin must erase record!
        reg.pin_asset(custom_id, stratum::assets::AssetKind::Mesh);
        STRATUM_EXPECT_TRUE(reg.unload_mesh(custom_id));
        STRATUM_EXPECT_TRUE(reg.residency_manager().record(custom_id, stratum::assets::AssetKind::Mesh).has_value());
        reg.unpin_asset(custom_id, stratum::assets::AssetKind::Mesh);
        STRATUM_EXPECT_FALSE(reg.residency_manager().record(custom_id, stratum::assets::AssetKind::Mesh).has_value());

        // on_load_failed & on_evict_aborted(still_resident=false) erase non-restreamable records
        auto& rm = reg.residency_manager();
        stratum::assets::AssetSourceDesc non_restream{};
        non_restream.uri = "soak://transient_fail";
        non_restream.kind = stratum::assets::AssetKind::Mesh;
        non_restream.restreamable = false;
        rm.on_queued(90001ULL, stratum::assets::AssetKind::Mesh, &non_restream);
        rm.on_load_failed(90001ULL, stratum::assets::AssetKind::Mesh);
        STRATUM_EXPECT_FALSE(rm.record(90001ULL, stratum::assets::AssetKind::Mesh).has_value());

        rm.on_resident(90002ULL, stratum::assets::AssetKind::Mesh, 512ULL, 0ULL, &non_restream);
        rm.on_evicting(90002ULL, stratum::assets::AssetKind::Mesh);
        rm.on_evict_aborted(90002ULL, stratum::assets::AssetKind::Mesh, false);
        STRATUM_EXPECT_FALSE(rm.record(90002ULL, stratum::assets::AssetKind::Mesh).has_value());

        // Restreamable proc://cube stays tracked when evicted so it can re-stream cleanly
        const auto ev = reg.evict_unused({}, {});
        STRATUM_EXPECT_TRUE(ev.evicted_meshes >= 1u);
        const auto cube_after = rm.record(cube_id, stratum::assets::AssetKind::Mesh);
        STRATUM_EXPECT_TRUE(cube_after.has_value());
        STRATUM_EXPECT_EQ(cube_after->state, stratum::assets::ResidencyState::Unloaded);
    }

    // 2. StagedScene::commit_reconcile unlinks hierarchy cleanly & SimulationSession merges caller + streamer sets
    {
        NvmeTestDir tmp("rec_edge");
        const fs::path base_path = tmp.path / "base.stscene";
        const fs::path cell_path = tmp.path / "cell_0_0.stscene";
        {
            stratum::scene::SceneDocument bdoc{};
            bdoc.name = "Base";
            stratum::scene::SceneEntity bp{};
            bp.name = "BaseParent";
            bp.id = stratum::scene::EntityId{0x101ULL, 1ULL};
            bp.mesh = "proc://cube";
            bdoc.entities.push_back(std::move(bp));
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
            cdoc.name = "Cell00";
            stratum::scene::SceneEntity sp{};
            sp.name = "StreamedProp";
            sp.id = stratum::scene::EntityId{0x202ULL, 1ULL};
            sp.mesh = "proc://cube";
            sp.pos = {1.0f, 0.0f, 1.0f};
            cdoc.entities.push_back(std::move(sp));
            STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(cell_path, cdoc).has_value());
        }

        stratum::scene::WorldPartitionManifest man{};
        man.schema_version = stratum::scene::kCurrentWorldPartitionVersion;
        man.name = "EdgePart";
        man.base_scene_path = "base.stscene";
        man.grid.cell_size_m = 16.0f;
        man.grid.load_radius_m = 24.0f;
        man.grid.unload_radius_m = 40.0f;
        man.grid.max_commits_per_frame = 2u;
        stratum::scene::WorldCellDesc cd{};
        cd.coord = stratum::scene::GridCoord{0, 0};
        cd.scene_path = "cell_0_0.stscene";
        cd.world_bounds = stratum::AABB{stratum::Vec3(0.0f, -2.0f, 0.0f), stratum::Vec3(16.0f, 8.0f, 16.0f)};
        cd.entity_count = 1u;
        man.cells.push_back(std::move(cd));

        stratum::runtime::SimulationSession sim;
        stratum::runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(sim.load_scene_transactional(base_path, stratum::runtime::SceneTransitionMode::ReplaceWorld).has_value());
        stratum::runtime::WorldStreamerConfig wcfg{};
        wcfg.deterministic_sync = true;
        STRATUM_EXPECT_TRUE(sim.attach_world_partition(man, tmp.path, wcfg).has_value());
        sim.world_streamer()->set_primary_source(stratum::Vec3(4.0f, 1.0f, 4.0f));
        STRATUM_EXPECT_TRUE(sim.world_streamer()->update().has_value());

        const auto base_it = sim.entity_map().entities.find("BaseParent");
        const auto stream_it = sim.entity_map().entities.find("StreamedProp");
        STRATUM_EXPECT_TRUE(base_it != sim.entity_map().entities.end());
        STRATUM_EXPECT_TRUE(stream_it != sim.entity_map().entities.end());
        if (base_it != sim.entity_map().entities.end() && stream_it != sim.entity_map().entities.end()) {
            const stratum::ecs::Entity base_parent = base_it->second;
            const stratum::ecs::Entity streamed_prop = stream_it->second;

            // Create an extra caller-protected entity parented under BaseParent!
            const stratum::ecs::Entity caller_prot = sim.world().create_entity();
            stratum::ecs::NameComponent nc{};
            nc.set_name("CallerProtectedChild");
            sim.world().add_component(caller_prot, nc);
            sim.world().add_component(caller_prot, stratum::ecs::TransformComponent{});
            sim.entity_map().entities["CallerProtectedChild"] = caller_prot;
            stratum::ecs::attach_child(sim.world(), caller_prot, base_parent);

            // Reconcile a mutated base scene that removes BaseParent while passing ONLY caller_prot in protected_entities.
            // Both caller_prot AND StreamedProp (via WorldStreamer merge!) must survive, and caller_prot must NOT
            // keep a dangling HierarchyComponent::parent pointing to destroyed BaseParent!
            stratum::scene::SceneDocument next_doc = sim.scene_doc();
            next_doc.entities.clear();
            std::unordered_set<uint64_t> caller_set{caller_prot.packed()};
            stratum::scene::ReconcileOptions ropts{true, true, &caller_set};
            auto rst = sim.load_scene_document_transactional(
                next_doc, tmp.path, stratum::runtime::SceneTransitionMode::ReconcileInPlace, ropts, false);
            STRATUM_EXPECT_TRUE(rst.has_value());

            STRATUM_EXPECT_FALSE(sim.world().is_alive(base_parent));
            STRATUM_EXPECT_TRUE(sim.world().is_alive(caller_prot));
            STRATUM_EXPECT_TRUE(sim.world().is_alive(streamed_prop));
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("CallerProtectedChild"));
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("StreamedProp"));
            if (const auto* hc = sim.world().get<stratum::ecs::HierarchyComponent>(caller_prot)) {
                STRATUM_EXPECT_FALSE(hc->parent.is_valid());
            }
        }
        sim.detach_world_partition();
        sim.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_real_time_keeps_wall_clock_time) {
    NvmeTestDir tmp("realtime");
    auto cfg = small_soak_config(tmp.path, 150ULL);
    cfg.real_time = true;
    cfg.progress_report_path = tmp.path / "progress.json";

    const auto t0 = std::chrono::steady_clock::now();
    auto res = stratum::runtime::run_gameplay_soak(cfg);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    STRATUM_EXPECT_TRUE(res.has_value());
    if (!res) return;
    STRATUM_EXPECT_TRUE(sec >= 2.49); // 150 ticks at 60 per second
    STRATUM_EXPECT_TRUE(res->passed);
    STRATUM_EXPECT_TRUE(res->completed);
    STRATUM_EXPECT_TRUE(res->real_time.enabled);
    STRATUM_EXPECT_NEAR(res->real_time.target_hz, 60.0, 1e-3);
    STRATUM_EXPECT_EQ(res->real_time.frames.frames, 120ULL); // without the warm-up
    STRATUM_EXPECT_TRUE(res->real_time.frames.elapsed_sec >= 1.95);
    STRATUM_EXPECT_FALSE(res->real_time.rss_growth_judged);  // too short

    auto back = stratum::runtime::parse_gameplay_soak_report_json(
        stratum::runtime::format_gameplay_soak_report_json(*res));
    STRATUM_EXPECT_TRUE(back.has_value());
    if (back) {
        STRATUM_EXPECT_EQ(back->real_time.frames.frames, 120ULL);
        STRATUM_EXPECT_EQ(back->samples.size(), res->samples.size());
        STRATUM_EXPECT_TRUE(back->completed);
    }

    // Rendering every 2nd tick is a game at 30 FPS: the same 60 ticks per second, half as many deadlines
    auto half_cfg = small_soak_config(tmp.path, 90ULL);
    half_cfg.real_time = true;
    half_cfg.render_every_n_ticks = 2u;
    const auto h0 = std::chrono::steady_clock::now();
    auto half = stratum::runtime::run_gameplay_soak(half_cfg);
    const double half_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
    STRATUM_EXPECT_TRUE(half.has_value());
    if (half) {
        STRATUM_EXPECT_TRUE(half_sec >= 1.49);
        STRATUM_EXPECT_NEAR(half->real_time.target_hz, 30.0, 1e-3);
        STRATUM_EXPECT_EQ(half->real_time.frames.frames, (half->total_ticks - half->warmup_ticks) / 2ULL);
    }
    STRATUM_EXPECT_EQ(stratum::runtime::real_time_ticks_per_frame(0u), 1u);
    STRATUM_EXPECT_EQ(stratum::runtime::real_time_ticks_per_frame(6u), 6u);
    STRATUM_EXPECT_EQ(stratum::runtime::real_time_ticks_per_frame(60u), 1u);

    // The progress report of an unfinished run is readable and never counts as passed
    auto progress = stratum::runtime::parse_gameplay_soak_report_json(read_text_file(cfg.progress_report_path));
    STRATUM_EXPECT_TRUE(progress.has_value());
    if (progress) {
        STRATUM_EXPECT_FALSE(progress->completed);
        STRATUM_EXPECT_FALSE(progress->passed);
        STRATUM_EXPECT_TRUE(has_violation(*progress, "incomplete_run"));
        STRATUM_EXPECT_TRUE(progress->samples.size() >= 2u);
    }
    STRATUM_EXPECT_FALSE(fs::exists(tmp.path / "progress.json.tmp"));
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_keeps_its_report_when_the_run_breaks_off) {
    NvmeTestDir tmp("broken");
    const auto cfg = small_soak_config(tmp.path, 300ULL);

    stratum::runtime::GameplaySoakHooks failing{};
    failing.on_after_tick = [](stratum::runtime::SimulationSession&, uint64_t tick) -> stratum::Status {
        if (tick == 200ULL) {
            return std::unexpected(stratum::make_error(stratum::ErrorCode::VulkanError, "device lost (injected)"));
        }
        return {};
    };
    auto res = stratum::runtime::run_gameplay_soak(cfg, std::move(failing));
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        STRATUM_EXPECT_FALSE(res->passed);
        STRATUM_EXPECT_FALSE(res->completed);
        STRATUM_EXPECT_EQ(res->total_ticks, 200ULL);
        STRATUM_EXPECT_TRUE(res->samples.size() >= 5u);
        STRATUM_EXPECT_TRUE(has_violation(*res, "runtime_error after 200 ticks: device lost (injected)"));
        auto back = stratum::runtime::parse_gameplay_soak_report_json(
            stratum::runtime::format_gameplay_soak_report_json(*res));
        STRATUM_EXPECT_TRUE(back.has_value() && back->runtime_error == "device lost (injected)");
    }

    uint64_t asked = 0ULL;
    stratum::runtime::GameplaySoakHooks stopping{};
    stopping.stop_requested = [&asked] { return ++asked > 150ULL; };
    auto stopped = stratum::runtime::run_gameplay_soak(cfg, std::move(stopping));
    STRATUM_EXPECT_TRUE(stopped.has_value());
    if (stopped) {
        STRATUM_EXPECT_FALSE(stopped->passed);
        STRATUM_EXPECT_EQ(stopped->total_ticks, 150ULL);
        STRATUM_EXPECT_TRUE(has_violation(*stopped, "incomplete_run: ended after 150 ticks"));
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gameplay_soak_real_time_gates) {
    using stratum::runtime::compute_soak_real_time_metrics;
    stratum::runtime::GameplaySoakConfig cfg{};
    cfg.max_p99_ratio = 0.0;
    const auto judge = [&cfg](const stratum::runtime::RealTimeStats& frames,
                              std::vector<stratum::runtime::SoakSamplePoint> samples) {
        stratum::runtime::GameplaySoakReport rep{};
        rep.total_ticks = samples.back().sim_ticks;
        rep.warmup_ticks = 3600ULL;
        rep.samples = std::move(samples);
        rep.drift = stratum::runtime::compute_gameplay_soak_drift(rep.samples, rep.warmup_ticks, 0ULL, false, 32.0);
        rep.real_time = compute_soak_real_time_metrics(frames, 60.0, rep.samples, rep.warmup_ticks);
        stratum::runtime::evaluate_gameplay_soak_gates(rep, cfg);
        return rep;
    };
    stratum::runtime::RealTimeStats good{};
    good.frames = 216000ULL;
    good.late_frames = 100ULL;
    good.longest_frame_ms = 40.0;
    good.elapsed_sec = 3600.0;
    const auto flat = [](double) { return 300.0; };
    STRATUM_EXPECT_TRUE(judge(good, make_hour_of_samples(flat)).passed);

    auto late = good;
    late.late_frames = 4320ULL; // 2 %
    STRATUM_EXPECT_TRUE(has_violation(judge(late, make_hour_of_samples(flat)), "late_frame_pct=2.000"));
    auto freeze = good;
    freeze.longest_frame_ms = 900.0;
    STRATUM_EXPECT_TRUE(has_violation(judge(freeze, make_hour_of_samples(flat)), "longest_frame_ms=900.00"));
    auto behind = good;
    behind.lost_ms = 36000.0; // 1 %
    STRATUM_EXPECT_TRUE(has_violation(judge(behind, make_hour_of_samples(flat)), "lost_time_pct=1.000"));
    STRATUM_EXPECT_TRUE(has_violation(judge({}, make_hour_of_samples(flat)), "real_time_frames=0"));
    auto slow_gpu = good;
    slow_gpu.gpu_frames = 1000ULL;
    slow_gpu.slow_gpu_frames = 9ULL;
    slow_gpu.longest_gpu_frame_ms = 40.0;
    STRATUM_EXPECT_TRUE(judge(slow_gpu, make_hour_of_samples(flat)).passed);
    slow_gpu.slow_gpu_frames = 20ULL;
    slow_gpu.longest_gpu_frame_ms = 400.0;
    const auto slow_rep = judge(slow_gpu, make_hour_of_samples(flat));
    STRATUM_EXPECT_TRUE(has_violation(slow_rep, "slow_gpu_frame_pct=2.000 (20 of 1000)"));
    STRATUM_EXPECT_TRUE(has_violation(slow_rep, "longest_gpu_frame_ms=400.00"));

    // 24 MiB per hour stays below the 32 MiB drift limit, but never ends
    const auto leak = judge(good, make_hour_of_samples([](double m) { return 300.0 + 0.4 * m; }));
    STRATUM_EXPECT_TRUE(leak.real_time.rss_growth_judged);
    STRATUM_EXPECT_NEAR(leak.real_time.rss_growth_mib_per_hour, 24.0, 1e-6);
    STRATUM_EXPECT_EQ(leak.violations.size(), 1u);
    STRATUM_EXPECT_TRUE(has_violation(leak, "rss_growth_mib_per_hour=24.000"));

    // A single early step is over by the second half
    const auto step = judge(good, make_hour_of_samples([](double m) { return m < 3.0 ? 300.0 : 325.0; }));
    STRATUM_EXPECT_NEAR(step.real_time.rss_growth_mib_per_hour, 0.0, 1e-6);
    STRATUM_EXPECT_TRUE(step.passed);

    // So is one in the middle of the second half, such as a driver that recompiles its shaders late
    for (const double when : {33.0, 40.0, 45.0, 46.0, 58.0}) {
        const auto jump = judge(good, make_hour_of_samples([when](double m) { return m < when ? 300.0 : 324.0; }));
        STRATUM_EXPECT_TRUE(jump.real_time.rss_growth_judged);
        STRATUM_EXPECT_TRUE(jump.real_time.rss_growth_mib_per_hour < 1.0);
        STRATUM_EXPECT_TRUE(jump.passed);
    }
    // Steps that keep coming are a leak
    const auto stairs = judge(good, make_hour_of_samples([](double m) { return 290.0 + 2.0 * std::floor(m / 5.0); }));
    STRATUM_EXPECT_TRUE(has_violation(stairs, "rss_growth_mib_per_hour="));

    // The engine's heap shows a leak even while the driver gives memory back
    auto hidden = make_hour_of_samples(flat);
    for (size_t i = 0u; i < hidden.size(); ++i) hidden[i].cpp_heap_mib = 50.0 + 0.4 * static_cast<double>(i);
    const auto heap_leak = judge(good, hidden);
    STRATUM_EXPECT_TRUE(heap_leak.real_time.cpp_heap_growth_mib_per_hour > 20.0);
    STRATUM_EXPECT_TRUE(has_violation(heap_leak, "cpp_heap_growth_mib_per_hour="));

    // Frame times may change while the machine saves power, as long as they stay well inside the frame
    cfg.max_p99_ratio = 2.5;
    auto slower = make_hour_of_samples(flat);
    for (size_t i = 0u; i < slower.size(); ++i) slower[i].p99_tick_ms = i < 30u ? 0.5 : 5.0;
    STRATUM_EXPECT_TRUE(judge(good, slower).passed);
    for (size_t i = 30u; i < slower.size(); ++i) slower[i].p99_tick_ms = 12.0;
    STRATUM_EXPECT_TRUE(has_violation(judge(good, slower), "p99_degradation_ratio"));
}

STRATUM_TEST(gameplay_soak_judges_engine_and_driver_memory_separately) {
    const auto judge = [](double rss_growth, double heap_growth, bool software_gpu, bool measured, bool steady = false) {
        stratum::runtime::GameplaySoakReport rep{};
        rep.gpu_enabled = true;
        rep.gpu_is_software = software_gpu;
        rep.total_ticks = 1000ULL;
        for (uint64_t i = 0ULL; i <= 10ULL; ++i) {
            const double steps = i < 3ULL ? 0.0 : (i < 4ULL ? 0.5 : 1.0); // Two, both in the first half
            const double f = steady ? static_cast<double>(i) / 10.0 : steps;
            stratum::runtime::SoakSamplePoint sp{};
            sp.sim_ticks = i * 100ULL;
            sp.rss_mib = 300.0 + rss_growth * f;
            sp.cpp_heap_mib = measured ? 50.0 + heap_growth * f : 0.0;
            rep.samples.push_back(sp);
        }
        stratum::runtime::GameplaySoakConfig cfg{};
        rep.drift = stratum::runtime::compute_gameplay_soak_drift(rep.samples, 0ULL, 0ULL, true, cfg.max_rss_drift_mib);
        stratum::runtime::evaluate_gameplay_soak_gates(rep, cfg);
        return rep;
    };
    STRATUM_EXPECT_TRUE(judge(120.0, 0.1, false, true).passed);                                   // all driver
    STRATUM_EXPECT_TRUE(has_violation(judge(60.0, 40.0, false, true), "cpp_heap_drift_mib=40.000")); // a leak
    STRATUM_EXPECT_TRUE(has_violation(judge(250.0, 0.0, false, true), "driver_rss_drift_mib=250.000"));
    // Outside the C++ heap, growth that goes on is a leak as well, such as Vulkan objects that are never destroyed
    const auto objects = judge(80.0, 0.0, false, true, true);
    STRATUM_EXPECT_TRUE(has_violation(objects, "driver_rss_lasting_growth_mib=80.000"));
    STRATUM_EXPECT_TRUE(judge(25.0, 0.0, false, true, true).passed);
    STRATUM_EXPECT_NEAR(judge(120.0, 0.1, false, true).drift.driver_rss_lasting_growth_mib, 0.0, 1e-9);
    STRATUM_EXPECT_TRUE(has_violation(judge(120.0, 0.1, true, true), "rss_drift_mib=120.000"));   // no driver process memory
    // Software Vulkan allocates through the same C++ allocator, so a count does not replace the allowance for one step
    for (const bool counted : {false, true}) {
        stratum::runtime::GameplaySoakReport rep{};
        rep.gpu_enabled = true;
        rep.gpu_is_software = true;
        rep.total_ticks = 1000ULL;
        for (uint64_t i = 0ULL; i <= 10ULL; ++i) {
            stratum::runtime::SoakSamplePoint sp{};
            sp.sim_ticks = i * 100ULL;
            sp.rss_mib = i < 5ULL ? 300.0 : 340.0;
            sp.cpp_heap_mib = !counted ? 0.0 : (i < 5ULL ? 50.0 : 90.0);
            rep.samples.push_back(sp);
        }
        stratum::runtime::GameplaySoakConfig cfg{};
        rep.drift = stratum::runtime::compute_gameplay_soak_drift(rep.samples, 0ULL, 0ULL, true, cfg.max_rss_drift_mib);
        stratum::runtime::evaluate_gameplay_soak_gates(rep, cfg);
        STRATUM_EXPECT_NEAR(rep.drift.rss_driver_step_mib, 40.0, 1e-9);
        STRATUM_EXPECT_TRUE(rep.passed);
    }
    STRATUM_EXPECT_TRUE(has_violation(judge(120.0, 0.0, false, false), "rss_drift_mib=120.000")); // not measured
    STRATUM_EXPECT_NEAR(judge(120.0, 5.0, false, true).drift.cpp_heap_drift_mib, 5.0, 1e-9);
}

#if !defined(_WIN32) && defined(STRATUM_CLI_BIN)
STRATUM_TEST(soak_command_real_time_report_survives_an_interrupt) {
    NvmeTestDir tmp("sigint");
    const fs::path report = tmp.path / "report.json";
    const std::vector<std::string> args{STRATUM_CLI_BIN, "soak", "--gameplay-soak", "--real-time", "--backend", "cpu",
                                        "--minutes", "10", "--warmup-ticks", "30", "--sample-interval-ticks", "30",
                                        "--work-dir", tmp.path.string(), "--output-report", report.string()};
    const pid_t pid = ::fork();
    STRATUM_EXPECT_TRUE(pid >= 0);
    if (pid < 0) return;
    if (pid == 0) {
        if (::freopen("/dev/null", "w", stdout) == nullptr || ::freopen("/dev/null", "w", stderr) == nullptr) {
            ::_exit(126);
        }
        std::vector<char*> argv;
        for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }
    // The first progress report appears at the end of the warm-up
    for (int i = 0; i < 600 && !fs::exists(report); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    STRATUM_EXPECT_TRUE(fs::exists(report));
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    STRATUM_EXPECT_EQ(::kill(pid, SIGINT), 0);
    int status = 0;
    STRATUM_EXPECT_EQ(::waitpid(pid, &status, 0), pid);
    STRATUM_EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 1); // ended in order, but not passed

    auto rep = stratum::runtime::parse_gameplay_soak_report_json(read_text_file(report));
    STRATUM_EXPECT_TRUE(rep.has_value());
    if (rep) {
        STRATUM_EXPECT_FALSE(rep->completed);
        STRATUM_EXPECT_TRUE(rep->total_ticks > 30ULL && rep->total_ticks < 36000ULL);
        STRATUM_EXPECT_TRUE(rep->real_time.frames.frames > 0ULL);
        STRATUM_EXPECT_EQ(rep->drift.leaked_bytes_after_teardown, 0ULL);
        STRATUM_EXPECT_TRUE(has_violation(*rep, "incomplete_run"));
    }
}
#endif

int main() {
    return stratum::run_all_tests();
}
