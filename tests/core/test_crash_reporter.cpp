#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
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
        static std::atomic<uint64_t> counter{0};
        path = core::os_temp_dir() /
               (std::string("stratum_") + prefix + "_" +
                std::to_string(core::os_pid()) + "_" +
                std::to_string(counter.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return {};
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

bool json_logs_contain(const JsonValue* logs_arr, std::string_view needle) {
    if (!logs_arr || !logs_arr->is_array()) {
        return false;
    }
    for (const JsonValue& item : logs_arr->array_val) {
        if (!item.is_object()) continue;
        const JsonValue* msg = item.find("message");
        if (msg && msg->is_string() && msg->string_val.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

int run_child_crash_mode(std::string_view kind, const fs::path& crash_dir) {
    set_log_stderr_only(true);
    set_log_level(LogLevel::Info);
    clear_log_ring();

    core::CrashReporterConfig cfg{};
    cfg.crash_dir = crash_dir;
    cfg.force_install_under_sanitizer = false;
    if (auto st = core::install_crash_reporter(cfg); !st) {
        return 70;
    }

    core::CrashContext bc{};
    bc.scene_path = "citadel_test.stscene";
    bc.fixed_tick = 42ULL;
    bc.frame_index = 128ULL;
    bc.backend = "software";
    bc.last_mcp_tool = "scene.patch";
    bc.last_action = "child_crash_probe";
    core::set_crash_context(bc);

    // Intentionally keep a tracked allocation live at crash time so the crash report's
    // MemoryTracker snapshot proves non-zero live_bytes & per-tag Assets accounting.
    void* live_probe = tracked_alloc(4096u, 16u, MemoryTag::Assets);
    (void)live_probe;

    log_info("CrashProbe", "CRASH_SENTINEL_ALPHA \"quoted\" \\path\\line");
    log_warn("CrashProbe", "CRASH_SENTINEL_BETA_42 kind={}", kind);

    auto st = core::trigger_test_crash_signal(kind);
    if (!st) {
        return 71;
    }
    return 72;
}

} // namespace

STRATUM_TEST(log_ring_buffer_wraparound_and_multithreaded_tsan) {
    const LogLevel prev_level = get_log_level();
    const bool prev_stderr = is_log_stderr_only();
    set_log_stderr_only(true);
    set_log_level(LogLevel::Info);
    clear_log_ring();

    // Emit 320 sequential messages -> ring capacity 256 retains exact latest 256 (65..320).
    for (uint32_t i = 1u; i <= 320u; ++i) {
        log_info("RingWrap", "seq_msg_{}", i);
    }

    STRATUM_EXPECT_EQ(log_ring_total_written(), 320ULL);
    const std::vector<LogRingEntry> entries = recent_log_entries();
    STRATUM_EXPECT_EQ(entries.size(), kLogRingCapacity);
    STRATUM_EXPECT_EQ(std::string_view(entries.front().category), std::string_view("RingWrap"));
    STRATUM_EXPECT_EQ(std::string_view(entries.front().message), std::string_view("seq_msg_65"));
    STRATUM_EXPECT_EQ(std::string_view(entries.back().message), std::string_view("seq_msg_320"));

    // Strictly monotonic sequence numbers across the ring window.
    for (size_t i = 1u; i < entries.size(); ++i) {
        STRATUM_EXPECT_EQ(entries[i].seq, entries[i - 1u].seq + 1ULL);
    }

    // Async-signal-safe snapshot must match normal reader identically under quiescent state.
    LogRingEntry sig_buf[kLogRingCapacity]{};
    const size_t sig_count = snapshot_log_ring_async_signal_safe(sig_buf, kLogRingCapacity);
    STRATUM_EXPECT_EQ(sig_count, kLogRingCapacity);
    STRATUM_EXPECT_EQ(sig_buf[0].seq, entries.front().seq);
    STRATUM_EXPECT_EQ(std::string_view(sig_buf[0].message), std::string_view("seq_msg_65"));
    STRATUM_EXPECT_EQ(sig_buf[sig_count - 1u].seq, entries.back().seq);
    STRATUM_EXPECT_EQ(std::string_view(sig_buf[sig_count - 1u].message), std::string_view("seq_msg_320"));

    // Verify bounded truncation on overly long category & message (never overflows).
    const std::string long_cat(80u, 'C');
    const std::string long_msg(600u, 'M');
    log_message(LogLevel::Warn, long_cat, long_msg);
    const auto latest_one = recent_log_entries(1u);
    STRATUM_EXPECT_EQ(latest_one.size(), 1u);
    STRATUM_EXPECT_EQ(std::strlen(latest_one[0].category), kLogCategoryCapacity - 1u);
    STRATUM_EXPECT_EQ(std::strlen(latest_one[0].message), kLogMessageCapacity - 1u);
    STRATUM_EXPECT_EQ(static_cast<uint8_t>(latest_one[0].level), static_cast<uint8_t>(LogLevel::Warn));

    // Multi-threaded concurrent writers + concurrent readers (TSan stress).
    clear_log_ring();
    constexpr int kWriters = 4;
    constexpr int kPerWriter = 80;
    std::atomic<bool> writers_done{false};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(kWriters + 2));

    for (int w = 0; w < kWriters; ++w) {
        threads.emplace_back([w]() {
            for (int i = 0; i < kPerWriter; ++i) {
                log_info("MTLog", "writer={} iter={}", w, i);
            }
        });
    }
    for (int r = 0; r < 2; ++r) {
        threads.emplace_back([&writers_done]() {
            while (!writers_done.load(std::memory_order_acquire)) {
                const auto snap = recent_log_entries(64u);
                STRATUM_EXPECT_TRUE(snap.size() <= 64u);
                for (size_t i = 1u; i < snap.size(); ++i) {
                    STRATUM_EXPECT_TRUE(snap[i].seq > snap[i - 1u].seq);
                }
            }
        });
    }
    for (int w = 0; w < kWriters; ++w) {
        threads[static_cast<size_t>(w)].join();
    }
    writers_done.store(true, std::memory_order_release);
    for (size_t r = static_cast<size_t>(kWriters); r < threads.size(); ++r) {
        threads[r].join();
    }

    STRATUM_EXPECT_EQ(log_ring_total_written(), static_cast<uint64_t>(kWriters * kPerWriter));
    const auto after_mt = recent_log_entries();
    STRATUM_EXPECT_EQ(after_mt.size(), kLogRingCapacity);
    for (size_t i = 1u; i < after_mt.size(); ++i) {
        STRATUM_EXPECT_EQ(after_mt[i].seq, after_mt[i - 1u].seq + 1ULL);
    }

    set_log_level(prev_level);
    set_log_stderr_only(prev_stderr);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(breadcrumbs_and_non_fatal_diagnostic_snapshot) {
    TempDir tmp("diag_snap");
    const LogLevel prev_level = get_log_level();
    const bool prev_stderr = is_log_stderr_only();
    set_log_stderr_only(true);
    set_log_level(LogLevel::Info);
    clear_log_ring();

    core::CrashReporterConfig cfg{};
    cfg.crash_dir = tmp.path;
    STRATUM_EXPECT_TRUE(core::install_crash_reporter(cfg).has_value());
    STRATUM_EXPECT_TRUE(core::is_crash_reporter_installed());
    STRATUM_EXPECT_EQ(core::are_fatal_handlers_active(), !core::is_compiled_with_sanitizer());

    core::clear_crash_breadcrumbs();
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::ScenePath, "levels/citadel_diag.stscene");
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::Backend, "vulkan");
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastMcpTool, "diagnostic.snapshot");
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastAction, "unit_diag_action");
    core::set_crash_breadcrumb_tick(99ULL);
    core::set_crash_breadcrumb_frame(250ULL);

    const core::CrashContext bc_read = core::get_crash_breadcrumbs();
    STRATUM_EXPECT_EQ(bc_read.scene_path, std::string("levels/citadel_diag.stscene"));
    STRATUM_EXPECT_EQ(bc_read.backend, std::string("vulkan"));
    STRATUM_EXPECT_EQ(bc_read.last_mcp_tool, std::string("diagnostic.snapshot"));
    STRATUM_EXPECT_EQ(bc_read.last_action, std::string("unit_diag_action"));
    STRATUM_EXPECT_EQ(bc_read.fixed_tick, 99ULL);
    STRATUM_EXPECT_EQ(bc_read.frame_index, 250ULL);

    // Record a profiler frame + CPU scope so snapshot captures profiler metrics too.
    core::Profiler::set_enabled(true);
    core::Profiler::begin_frame();
    {
        STRATUM_PROFILE_CAT("DiagProbeScope", "core");
        log_info("DiagTest", "NON_FATAL_SENTINEL_12345 \"escape\" \\test\\");
    }
    core::Profiler::end_frame();

    // Hold a tracked Scene allocation during capture, then free it immediately after.
    void* probe_mem = tracked_alloc(2048u, 16u, MemoryTag::Scene);
    const fs::path snap_path = tmp.path / "nested" / "diag_test.stcrash.json";
    auto snap_res = core::capture_diagnostic_snapshot(snap_path, "unit_test_non_fatal");
    tracked_free(probe_mem, 2048u, MemoryTag::Scene);

    core::Profiler::shutdown();
    core::shutdown_crash_reporter();
    STRATUM_EXPECT_FALSE(core::is_crash_reporter_installed());
    STRATUM_EXPECT_FALSE(core::are_fatal_handlers_active());

    STRATUM_EXPECT_TRUE(snap_res.has_value());
    STRATUM_EXPECT_TRUE(fs::exists(snap_path));
    STRATUM_EXPECT_TRUE(snap_res->pid > 0ULL);
    STRATUM_EXPECT_TRUE(snap_res->stack_frame_count > 0u);
    STRATUM_EXPECT_TRUE(snap_res->log_entry_count > 0u);
    STRATUM_EXPECT_TRUE(snap_res->total_live_bytes >= 2048ULL);
    STRATUM_EXPECT_TRUE(snap_res->profiler_included);

    // Verify atomic write left zero stray .tmp.* files in output directory.
    size_t tmp_files = 0u;
    for (const auto& entry : fs::directory_iterator(snap_path.parent_path())) {
        if (entry.path().filename().string().find(".tmp") != std::string::npos) {
            ++tmp_files;
        }
    }
    STRATUM_EXPECT_EQ(tmp_files, 0u);

    // Parse full .stcrash.json with Stratum's strict RFC-8259 JSON parser.
    const std::string raw = read_text_file(snap_path);
    auto parsed = scene::parse_json(raw);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed && parsed->is_object()) {
        const JsonValue& root = *parsed;
        STRATUM_EXPECT_TRUE(root.find("fatal") && root.find("fatal")->is_bool() && !root.find("fatal")->bool_val);
        STRATUM_EXPECT_TRUE(root.find("signal_number") && root.find("signal_number")->number_val == 0.0);
        STRATUM_EXPECT_TRUE(root.find("signal_name") && root.find("signal_name")->string_val == "NONE");
        STRATUM_EXPECT_TRUE(root.find("reason") && root.find("reason")->string_val == "unit_test_non_fatal");
        STRATUM_EXPECT_TRUE(root.find("engine_version") && !root.find("engine_version")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("build_config") && !root.find("build_config")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("os") && !root.find("os")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("arch") && !root.find("arch")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("pid") && root.find("pid")->number_val > 0.0);

        const JsonValue* frames = root.find("stack_frames");
        STRATUM_EXPECT_TRUE(frames && frames->is_array() && !frames->array_val.empty());
        if (frames && !frames->array_val.empty()) {
            const JsonValue* addr = frames->array_val[0].find("address");
            STRATUM_EXPECT_TRUE(addr && addr->is_string() && addr->string_val.starts_with("0x"));
        }

        const JsonValue* bc = root.find("breadcrumbs");
        STRATUM_EXPECT_TRUE(bc && bc->is_object());
        if (bc && bc->is_object()) {
            STRATUM_EXPECT_EQ(bc->find("scene_path")->string_val, std::string("levels/citadel_diag.stscene"));
            STRATUM_EXPECT_EQ(bc->find("fixed_tick")->number_val, 99.0);
            STRATUM_EXPECT_EQ(bc->find("frame_index")->number_val, 250.0);
            STRATUM_EXPECT_EQ(bc->find("backend")->string_val, std::string("vulkan"));
            STRATUM_EXPECT_EQ(bc->find("last_mcp_tool")->string_val, std::string("diagnostic.snapshot"));
            STRATUM_EXPECT_EQ(bc->find("last_action")->string_val, std::string("unit_diag_action"));
        }

        const JsonValue* mem = root.find("memory_tracker");
        STRATUM_EXPECT_TRUE(mem && mem->is_object());
        if (mem && mem->is_object()) {
            STRATUM_EXPECT_TRUE(mem->find("total_live_bytes")->number_val >= 2048.0);
            const JsonValue* per_tag = mem->find("per_tag");
            STRATUM_EXPECT_TRUE(per_tag && per_tag->is_object());
            if (per_tag && per_tag->is_object()) {
                const JsonValue* scene_tag = per_tag->find("Scene");
                STRATUM_EXPECT_TRUE(scene_tag && scene_tag->is_object() &&
                                    scene_tag->find("live_bytes")->number_val >= 2048.0);
            }
        }

        const JsonValue* prof = root.find("profiler");
        STRATUM_EXPECT_TRUE(prof && prof->is_object());
        if (prof && prof->is_object()) {
            STRATUM_EXPECT_TRUE(prof->find("total_frames_recorded")->number_val >= 1.0);
            const JsonValue* zones = prof->find("cpu_zones");
            STRATUM_EXPECT_TRUE(zones && zones->is_array() && !zones->array_val.empty());
        }

        STRATUM_EXPECT_TRUE(json_logs_contain(root.find("recent_logs"), "NON_FATAL_SENTINEL_12345"));
    }

    // Invalid signal kind is cleanly rejected without terminating.
    auto bad_sig = core::trigger_test_crash_signal("not_a_real_signal");
    STRATUM_EXPECT_FALSE(bad_sig.has_value());

    // Repeated install / shutdown cycles leave zero leaked bytes.
    for (int i = 0; i < 3; ++i) {
        core::ScopedCrashReporter scoped(cfg);
        STRATUM_EXPECT_TRUE(scoped.installed());
    }

    set_log_level(prev_level);
    set_log_stderr_only(prev_stderr);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(concurrent_diagnostic_snapshots_tsan_and_transactional_reconfig) {
    TempDir tmp("diag_mt_reconfig");
    const LogLevel prev_level = get_log_level();
    const bool prev_stderr = is_log_stderr_only();
    set_log_stderr_only(true);
    set_log_level(LogLevel::Info);

    // 1. Transactional install_crash_reporter() reconfiguration failure must preserve prior active reporter.
    const fs::path good_dir = tmp.path / "good_crash_dir";
    core::CrashReporterConfig good_cfg{};
    good_cfg.crash_dir = good_dir;
    STRATUM_EXPECT_TRUE(core::install_crash_reporter(good_cfg).has_value());
    STRATUM_EXPECT_TRUE(core::is_crash_reporter_installed());
    const bool expected_fatal_active = !core::is_compiled_with_sanitizer();
    STRATUM_EXPECT_EQ(core::are_fatal_handlers_active(), expected_fatal_active);
    STRATUM_EXPECT_EQ(core::crash_reporter_dir(), good_dir);

    // (a) Oversized path (>= 512 chars) must fail without tearing down active handlers.
    core::CrashReporterConfig too_long_cfg{};
    too_long_cfg.crash_dir = tmp.path / std::string(600u, 'x');
    STRATUM_EXPECT_FALSE(core::install_crash_reporter(too_long_cfg).has_value());
    STRATUM_EXPECT_TRUE(core::is_crash_reporter_installed());
    STRATUM_EXPECT_EQ(core::are_fatal_handlers_active(), expected_fatal_active);
    STRATUM_EXPECT_EQ(core::crash_reporter_dir(), good_dir);

    // (b) Existing regular file path used as crash_dir must fail without tearing down active handlers.
    const fs::path regular_file = tmp.path / "not_a_directory.txt";
    {
        std::ofstream ofs(regular_file, std::ios::binary | std::ios::trunc);
        ofs << "blocker";
    }
    core::CrashReporterConfig bad_dir_cfg{};
    bad_dir_cfg.crash_dir = regular_file;
    STRATUM_EXPECT_FALSE(core::install_crash_reporter(bad_dir_cfg).has_value());
    STRATUM_EXPECT_TRUE(core::is_crash_reporter_installed());
    STRATUM_EXPECT_EQ(core::are_fatal_handlers_active(), expected_fatal_active);
    STRATUM_EXPECT_EQ(core::crash_reporter_dir(), good_dir);

    // 2. Concurrent multi-threaded capture_diagnostic_snapshot() stress test (TSan-clean RSS buffer).
    constexpr int kThreads = 4;
    constexpr int kIters = 4;
    std::atomic<int> success_count{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(kThreads));
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                core::set_crash_breadcrumb_frame(static_cast<uint64_t>(t * 100 + i));
                log_info("ConcurrentSnap", "thread={} iter={}", t, i);
                const fs::path out_p = tmp.path /
                    ("mt_snap_t" + std::to_string(t) + "_" + std::to_string(i) + ".stcrash.json");
                auto res = core::capture_diagnostic_snapshot(out_p, "mt_concurrent_snapshot");
                if (res && res->process_rss_bytes > 0ULL && res->stack_frame_count > 0u) {
                    const std::string text = read_text_file(out_p);
                    auto parsed = scene::parse_json(text);
                    if (parsed && parsed->is_object() &&
                        parsed->find("fatal") && !parsed->find("fatal")->bool_val &&
                        parsed->find("process_rss_bytes") &&
                        parsed->find("process_rss_bytes")->number_val > 0.0) {
                        success_count.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    STRATUM_EXPECT_EQ(success_count.load(std::memory_order_relaxed), kThreads * kIters);

    core::shutdown_crash_reporter();
    STRATUM_EXPECT_FALSE(core::is_crash_reporter_installed());
    STRATUM_EXPECT_FALSE(core::are_fatal_handlers_active());

    set_log_level(prev_level);
    set_log_stderr_only(prev_stderr);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(child_process_fatal_sigabrt_and_sigsegv_crash_reports) {
    if constexpr (core::is_compiled_with_sanitizer()) {
        // Under ASan/TSan, fatal crash handlers are intentionally not hijacked so sanitizer
        // diagnostics remain authoritative. Non-fatal snapshots & ring buffer are tested above.
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
        return;
    }

    const fs::path self_exe = core::os_executable_path();
    STRATUM_EXPECT_TRUE(!self_exe.empty() && fs::exists(self_exe));
    if (self_exe.empty()) {
        return;
    }

    auto verify_crash_signal = [&](const char* kind, const char* expected_signal_name, int expected_posix_sig) {
        TempDir tmp(kind);
#if !defined(_WIN32)
        // Verify genuine WIFSIGNALED termination (signal unblocked before re-raise, never masked to _exit).
        const std::string exe_s = self_exe.string();
        const std::string arg1 = std::string("--child-crash=") + kind;
        const std::string arg2 = "--crash-dir";
        const std::string arg3 = tmp.path.string();
        char* const argv_child[] = {
            const_cast<char*>(exe_s.c_str()),
            const_cast<char*>(arg1.c_str()),
            const_cast<char*>(arg2.c_str()),
            const_cast<char*>(arg3.c_str()),
            nullptr
        };
        const pid_t cpid = ::fork();
        STRATUM_EXPECT_TRUE(cpid >= 0);
        if (cpid == 0) {
            ::execv(exe_s.c_str(), argv_child);
            ::_exit(127);
        }
        int wstatus = 0;
        while (::waitpid(cpid, &wstatus, 0) < 0) {
            if (errno != EINTR) {
                break;
            }
        }
        STRATUM_EXPECT_TRUE(WIFSIGNALED(wstatus));
        if (WIFSIGNALED(wstatus)) {
            STRATUM_EXPECT_EQ(WTERMSIG(wstatus), expected_posix_sig);
        }
#else
        (void)expected_posix_sig;
        std::string child_out;
        auto rc = core::os_run_process(
            self_exe,
            {std::string("--child-crash=") + kind, "--crash-dir", tmp.path.string()},
            &child_out);
        STRATUM_EXPECT_TRUE(rc.has_value());
        if (rc) {
            STRATUM_EXPECT_NE(*rc, 0);
        }
#endif

        // Locate generated crash_<timestamp>_<pid>.stcrash.json and verify zero .tmp leftovers.
        std::vector<fs::path> reports;
        size_t tmp_leftovers = 0u;
        for (const auto& entry : fs::directory_iterator(tmp.path)) {
            const std::string fn = entry.path().filename().string();
            if (fn.ends_with(".tmp")) {
                ++tmp_leftovers;
            } else if (fn.starts_with("crash_") && fn.ends_with(".stcrash.json")) {
                reports.push_back(entry.path());
            }
        }
        STRATUM_EXPECT_EQ(tmp_leftovers, 0u);
        STRATUM_EXPECT_EQ(reports.size(), 1u);
        if (reports.empty()) {
            return;
        }

        const std::string raw = read_text_file(reports[0]);
        STRATUM_EXPECT_FALSE(raw.empty());
        auto parsed = scene::parse_json(raw);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (!parsed || !parsed->is_object()) {
            return;
        }

        const JsonValue& root = *parsed;
        STRATUM_EXPECT_TRUE(root.find("fatal") && root.find("fatal")->is_bool() && root.find("fatal")->bool_val);
        STRATUM_EXPECT_TRUE(root.find("signal_name") &&
                            root.find("signal_name")->string_val == expected_signal_name);
        STRATUM_EXPECT_TRUE(root.find("signal_number") && root.find("signal_number")->number_val != 0.0);
        STRATUM_EXPECT_TRUE(root.find("engine_version") && !root.find("engine_version")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("build_config") && !root.find("build_config")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("os") && !root.find("os")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("arch") && !root.find("arch")->string_val.empty());
        STRATUM_EXPECT_TRUE(root.find("pid") && root.find("pid")->number_val > 0.0);
        STRATUM_EXPECT_TRUE(root.find("process_rss_bytes") && root.find("process_rss_bytes")->number_val > 0.0);

        const JsonValue* frames = root.find("stack_frames");
        STRATUM_EXPECT_TRUE(frames && frames->is_array() && !frames->array_val.empty());
        if (frames && !frames->array_val.empty()) {
            const JsonValue* addr = frames->array_val[0].find("address");
            STRATUM_EXPECT_TRUE(addr && addr->is_string() && addr->string_val.starts_with("0x"));
        }

        const JsonValue* bc = root.find("breadcrumbs");
        STRATUM_EXPECT_TRUE(bc && bc->is_object());
        if (bc && bc->is_object()) {
            STRATUM_EXPECT_EQ(bc->find("scene_path")->string_val, std::string("citadel_test.stscene"));
            STRATUM_EXPECT_EQ(bc->find("fixed_tick")->number_val, 42.0);
            STRATUM_EXPECT_EQ(bc->find("frame_index")->number_val, 128.0);
            STRATUM_EXPECT_EQ(bc->find("backend")->string_val, std::string("software"));
            STRATUM_EXPECT_EQ(bc->find("last_mcp_tool")->string_val, std::string("scene.patch"));
            STRATUM_EXPECT_EQ(bc->find("last_action")->string_val, std::string("child_crash_probe"));
        }

        const JsonValue* mem = root.find("memory_tracker");
        STRATUM_EXPECT_TRUE(mem && mem->is_object());
        if (mem && mem->is_object()) {
            STRATUM_EXPECT_TRUE(mem->find("total_live_bytes")->number_val >= 4096.0);
            const JsonValue* per_tag = mem->find("per_tag");
            STRATUM_EXPECT_TRUE(per_tag && per_tag->is_object());
            if (per_tag && per_tag->is_object()) {
                const JsonValue* assets_tag = per_tag->find("Assets");
                STRATUM_EXPECT_TRUE(assets_tag && assets_tag->is_object() &&
                                    assets_tag->find("live_bytes")->number_val >= 4096.0);
            }
        }

        const JsonValue* logs = root.find("recent_logs");
        STRATUM_EXPECT_TRUE(json_logs_contain(logs, "CRASH_SENTINEL_ALPHA"));
        STRATUM_EXPECT_TRUE(json_logs_contain(logs, "CRASH_SENTINEL_BETA_42"));
    };

    verify_crash_signal("abort", "SIGABRT", SIGABRT);
    verify_crash_signal("segv", "SIGSEGV", SIGSEGV);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    std::string child_kind;
    fs::path crash_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        constexpr std::string_view kPrefix = "--child-crash=";
        if (arg.starts_with(kPrefix)) {
            child_kind = std::string(arg.substr(kPrefix.size()));
        } else if (arg == "--crash-dir" && i + 1 < argc) {
            crash_dir = fs::path(argv[++i]);
        }
    }
    if (!child_kind.empty()) {
        return run_child_crash_mode(child_kind, crash_dir);
    }
    return stratum::run_all_tests();
}
