#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <process.h>
#if defined(_MSC_VER)
#include <crtdbg.h>
#pragma comment(lib, "psapi.lib")
#endif
#else
#include <unistd.h>
#if defined(__linux__)
#include <fcntl.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif
#endif

namespace stratum::test {

inline constexpr size_t kMaxStoredFailuresPerTest = 256u;
inline constexpr size_t kMaxTotalFailuresPerTest = 4096u;
inline constexpr uint64_t kRssWarnDeltaMiB = 256ull;

#if defined(__SANITIZE_THREAD__)
inline constexpr bool kTsanCompiledIn = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
inline constexpr bool kTsanCompiledIn = true;
#else
inline constexpr bool kTsanCompiledIn = false;
#endif
#else
inline constexpr bool kTsanCompiledIn = false;
#endif

#if defined(__SANITIZE_ADDRESS__)
inline constexpr bool kAsanCompiledIn = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
inline constexpr bool kAsanCompiledIn = true;
#else
inline constexpr bool kAsanCompiledIn = false;
#endif
#else
inline constexpr bool kAsanCompiledIn = false;
#endif

inline constexpr uint64_t kDefaultMaxRssMiB = kTsanCompiledIn ? 6144ull : 4096ull;

struct TestFailure {
    const char* file;
    int line;
    std::string message;
};

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& test_registry() {
    static std::vector<TestCase> cases;
    return cases;
}

inline std::vector<TestFailure>*& current_failures() {
    static std::vector<TestFailure>* ptr = nullptr;
    return ptr;
}

inline std::atomic<const char*>& current_test_name() {
    static std::atomic<const char*> name{"<unknown>"};
    return name;
}

inline std::atomic<size_t>& current_failure_count() {
    static std::atomic<size_t> count{0u};
    return count;
}

inline std::mutex& failure_mutex() {
    static std::mutex mtx;
    return mtx;
}

struct TestRegistrar {
    TestRegistrar(const char* name, void (*fn)()) {
        test_registry().push_back(TestCase{name, fn});
    }
};

namespace detail {

struct ProcessRss {
    uint64_t rss_kib = 0u;
    uint64_t hwm_kib = 0u;
};

// Reads process RSS and peak RSS (HWM) in KiB with ZERO heap allocations:
//   Linux:   /proc/self/status (VmRSS / VmHWM)
//   macOS:   mach_task_basic_info (resident_size / resident_size_max) + getrusage fallback
//   Windows: GetProcessMemoryInfo (WorkingSetSize / PeakWorkingSetSize)
inline ProcessRss read_process_rss_kib() noexcept {
    ProcessRss out{};
#if defined(__linux__)
    const int fd = ::open("/proc/self/status", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return out;
    }
    char buf[8192];
    size_t total = 0u;
    while (total + 1u < sizeof(buf)) {
        const ssize_t n = ::read(fd, buf + total, sizeof(buf) - 1u - total);
        if (n > 0) {
            total += static_cast<size_t>(n);
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(fd);
    buf[total] = '\0';

    auto parse_kib_field = [](const char* line, size_t line_len,
                              const char* prefix, size_t prefix_len,
                              uint64_t& dst) noexcept -> bool {
        if (line_len <= prefix_len || std::memcmp(line, prefix, prefix_len) != 0) {
            return false;
        }
        size_t i = prefix_len;
        while (i < line_len && (line[i] == ' ' || line[i] == '\t')) {
            ++i;
        }
        uint64_t val = 0u;
        bool has_digit = false;
        while (i < line_len && line[i] >= '0' && line[i] <= '9') {
            has_digit = true;
            val = val * 10u + static_cast<uint64_t>(line[i] - '0');
            ++i;
        }
        if (has_digit) {
            dst = val;
        }
        return has_digit;
    };

    bool found_rss = false;
    bool found_hwm = false;
    size_t pos = 0u;
    while (pos < total && (!found_rss || !found_hwm)) {
        size_t end = pos;
        while (end < total && buf[end] != '\n') {
            ++end;
        }
        const size_t line_len = end - pos;
        if (!found_rss && parse_kib_field(buf + pos, line_len, "VmRSS:", 6u, out.rss_kib)) {
            found_rss = true;
        } else if (!found_hwm && parse_kib_field(buf + pos, line_len, "VmHWM:", 6u, out.hwm_kib)) {
            found_hwm = true;
        }
        pos = end + 1u;
    }
#elif defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        out.rss_kib = static_cast<uint64_t>(info.resident_size) / 1024ull;
        out.hwm_kib = static_cast<uint64_t>(info.resident_size_max) / 1024ull;
    }
    if (out.rss_kib == 0u || out.hwm_kib == 0u) {
        struct rusage ru{};
        if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
            const uint64_t max_kib = static_cast<uint64_t>(ru.ru_maxrss) / 1024ull;
            if (out.hwm_kib == 0u) out.hwm_kib = max_kib;
            if (out.rss_kib == 0u) out.rss_kib = max_kib;
        }
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (::GetProcessMemoryInfo(::GetCurrentProcess(),
                               reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                               static_cast<DWORD>(sizeof(pmc)))) {
        out.rss_kib = static_cast<uint64_t>(pmc.WorkingSetSize) / 1024ull;
        out.hwm_kib = static_cast<uint64_t>(pmc.PeakWorkingSetSize) / 1024ull;
    }
#endif
    return out;
}

inline uint64_t resolve_max_rss_mib() noexcept {
    const char* env_max = std::getenv("STRATUM_TEST_MAX_RSS_MIB");
    if (env_max != nullptr && env_max[0] != '\0') {
        char* end_ptr = nullptr;
        const unsigned long long parsed = std::strtoull(env_max, &end_ptr, 10);
        if (end_ptr != env_max && parsed > 0ull) {
            return static_cast<uint64_t>(parsed);
        }
    }
    return kDefaultMaxRssMiB;
}

class RssWatchdog {
public:
    explicit RssWatchdog(uint64_t limit_mib)
        : limit_kib_(limit_mib * 1024ull) {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
        if (limit_kib_ == 0u) {
            return;
        }
        thread_ = std::thread([this]() {
            std::unique_lock<std::mutex> lock(mtx_);
            while (!stop_requested_.load(std::memory_order_acquire)) {
                cv_.wait_for(lock, std::chrono::milliseconds(200), [this]() {
                    return stop_requested_.load(std::memory_order_acquire);
                });
                if (stop_requested_.load(std::memory_order_acquire)) {
                    break;
                }
                lock.unlock();
                const ProcessRss rss = read_process_rss_kib();
                if (rss.rss_kib > limit_kib_) {
                    const char* raw_name = current_test_name().load(std::memory_order_acquire);
                    const char* safe_name = raw_name != nullptr ? raw_name : "<unknown>";
                    char msg[512];
                    const int n = std::snprintf(
                        msg, sizeof(msg),
                        "[FATAL] Test '%s' exceeded RSS limit "
                        "(VmRSS=%llu MiB, VmHWM=%llu MiB, limit=%llu MiB) -- terminating\n",
                        safe_name,
                        static_cast<unsigned long long>(rss.rss_kib / 1024ull),
                        static_cast<unsigned long long>(rss.hwm_kib / 1024ull),
                        static_cast<unsigned long long>(limit_kib_ / 1024ull));
#if defined(_WIN32)
                    if (n > 0) {
                        const DWORD len = static_cast<DWORD>(
                            static_cast<size_t>(n) < sizeof(msg)
                                ? static_cast<size_t>(n)
                                : sizeof(msg) - 1u);
                        HANDLE err_h = ::GetStdHandle(STD_ERROR_HANDLE);
                        if (err_h != nullptr && err_h != INVALID_HANDLE_VALUE) {
                            DWORD written = 0u;
                            (void)::WriteFile(err_h, msg, len, &written, nullptr);
                        }
                    }
                    ::TerminateProcess(::GetCurrentProcess(), 137u);
#else
                    if (n > 0) {
                        const size_t len = static_cast<size_t>(n) < sizeof(msg)
                                               ? static_cast<size_t>(n)
                                               : sizeof(msg) - 1u;
                        const ssize_t written = ::write(STDERR_FILENO, msg, len);
                        (void)written;
                    }
                    ::_exit(137);
#endif
                }
                lock.lock();
            }
        });
#else
        (void)limit_kib_;
#endif
    }

    ~RssWatchdog() {
        stop();
    }

    RssWatchdog(const RssWatchdog&) = delete;
    RssWatchdog& operator=(const RssWatchdog&) = delete;
    RssWatchdog(RssWatchdog&&) = delete;
    RssWatchdog& operator=(RssWatchdog&&) = delete;

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_requested_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    std::atomic<bool> stop_requested_{false};
    std::mutex mtx_;
    std::condition_variable cv_;
    std::thread thread_;
    uint64_t limit_kib_ = 0u;
};

template <typename T>
inline std::string format_value(const T& v) {
    if constexpr (requires(std::ostringstream& os, const T& x) { os << x; }) {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    } else {
        return "<value>";
    }
}

inline void record_failure(const char* file, int line, std::string msg) {
    const size_t total = current_failure_count().fetch_add(1u, std::memory_order_relaxed) + 1u;
    std::lock_guard<std::mutex> lock(failure_mutex());
    if (auto* failures = current_failures()) {
        if (failures->size() < kMaxStoredFailuresPerTest) {
            failures->push_back(TestFailure{file, line, std::move(msg)});
            return;
        }
    }
    if (total > kMaxTotalFailuresPerTest) {
        const char* raw_name = current_test_name().load(std::memory_order_acquire);
        std::fprintf(stderr,
                     "[FATAL] Test '%s' exceeded %zu assertion failures "
                     "(last at %s:%d: %s) -- aborting to prevent runaway loop/OOM\n",
                     raw_name != nullptr ? raw_name : "<unknown>", kMaxTotalFailuresPerTest,
                     file != nullptr ? file : "<unknown>", line, msg.c_str());
        std::fflush(nullptr);
        std::abort();
    }
}

template <typename A, typename B>
inline bool expect_eq(const A& a, const B& b, const char* expr_a, const char* expr_b,
                      const char* file, int line) {
    if (a == b) {
        return true;
    }
    record_failure(file, line,
                   std::string("Expected ") + expr_a + " == " + expr_b +
                   " (got " + format_value(a) + " vs " + format_value(b) + ")");
    return false;
}

template <typename A, typename B>
inline bool expect_ne(const A& a, const B& b, const char* expr_a, const char* expr_b,
                      const char* file, int line) {
    if (a != b) {
        return true;
    }
    record_failure(file, line,
                   std::string("Expected ") + expr_a + " != " + expr_b +
                   " (both " + format_value(a) + ")");
    return false;
}

inline bool expect_near(double a, double b, double eps, const char* expr_a, const char* expr_b,
                        const char* file, int line) {
    const double diff = std::abs(a - b);
    if (diff <= eps) {
        return true;
    }
    std::ostringstream oss;
    oss << "Expected |" << expr_a << " - " << expr_b << "| <= " << eps
        << " (got " << a << " vs " << b << ", diff=" << diff << ")";
    record_failure(file, line, oss.str());
    return false;
}

} // namespace detail

inline int run_all_tests() {
#if defined(_MSC_VER) && defined(_DEBUG)
    // Print failed library assertions. The default is a dialog, which blocks an unattended run until its timeout.
    for (const int kind : {_CRT_ERROR, _CRT_ASSERT}) {
        (void)::_CrtSetReportMode(kind, _CRTDBG_MODE_FILE);
        (void)::_CrtSetReportFile(kind, _CRTDBG_FILE_STDERR);
    }
#endif
    // Isolate default pipeline/shader cache writes into a per-process temp directory
    // whenever STRATUM_CACHE_DIR is unset or empty so tests NEVER pollute user home dirs.
    std::filesystem::path isolated_cache_dir;
    bool created_isolated_cache = false;
    const char* env_cd = std::getenv("STRATUM_CACHE_DIR");
    if (env_cd == nullptr || env_cd[0] == '\0') {
        std::error_code ec;
        const std::filesystem::path tmp_root = std::filesystem::temp_directory_path(ec);
        if (!ec && !tmp_root.empty()) {
            const auto stamp = static_cast<unsigned long long>(
                std::chrono::steady_clock::now().time_since_epoch().count());
#if defined(_WIN32)
            const auto pid = static_cast<unsigned long long>(::_getpid());
#else
            const auto pid = static_cast<unsigned long long>(::getpid());
#endif
            isolated_cache_dir = tmp_root /
                ("stratum_test_cache_" + std::to_string(pid) + "_" + std::to_string(stamp));
            std::filesystem::create_directories(isolated_cache_dir, ec);
            if (!ec) {
                const std::string dir_str = isolated_cache_dir.string();
#if defined(_WIN32)
                if (::_putenv_s("STRATUM_CACHE_DIR", dir_str.c_str()) == 0) {
                    created_isolated_cache = true;
                }
#else
                if (::setenv("STRATUM_CACHE_DIR", dir_str.c_str(), 1) == 0) {
                    created_isolated_cache = true;
                }
#endif
            }
        }
    }

    // Read watchdog / RSS-logging environment knobs before spawning the watchdog thread
    // so getenv/setenv never race under TSan.
    const uint64_t max_rss_mib = detail::resolve_max_rss_mib();
    const char* env_log_rss = std::getenv("STRATUM_TEST_LOG_RSS");
    const bool log_rss = (env_log_rss != nullptr && env_log_rss[0] == '1');

    detail::RssWatchdog rss_watchdog(max_rss_mib);

    // STRATUM_TEST_FILTER=<text> runs only the cases whose name contains <text>.
    const char* env_filter = std::getenv("STRATUM_TEST_FILTER");
    const std::string filter = (env_filter != nullptr) ? env_filter : "";

    uint32_t passed = 0;
    uint32_t failed = 0;
    uint32_t skipped = 0;

    for (const TestCase& tc : test_registry()) {
        if (!filter.empty() && std::string_view(tc.name).find(filter) == std::string_view::npos) {
            ++skipped;
            continue;
        }
        std::vector<TestFailure> failures;
        failures.reserve(16u);
        const detail::ProcessRss rss_before = detail::read_process_rss_kib();
        const auto started = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(failure_mutex());
            current_test_name().store(tc.name, std::memory_order_release);
            current_failure_count().store(0u, std::memory_order_relaxed);
            current_failures() = &failures;
        }
        try {
            tc.fn();
        } catch (const std::exception& e) {
            detail::record_failure("<uncaught exception>", 0, e.what());
        }
        const auto elapsed_ms = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count());
        size_t total_failures = 0u;
        {
            std::lock_guard<std::mutex> lock(failure_mutex());
            total_failures = current_failure_count().load(std::memory_order_relaxed);
            current_failures() = nullptr;
            current_test_name().store("<unknown>", std::memory_order_release);
        }

        const detail::ProcessRss rss_after = detail::read_process_rss_kib();
        const uint64_t rss_delta_kib = (rss_after.rss_kib > rss_before.rss_kib)
                                           ? (rss_after.rss_kib - rss_before.rss_kib)
                                           : 0ull;
        if (rss_delta_kib > kRssWarnDeltaMiB * 1024ull) {
            std::fprintf(stderr,
                         "[RSS-WARN] Test '%s' grew RSS by +%llu MiB "
                         "(VmRSS: %llu MiB -> %llu MiB, VmHWM: %llu MiB)\n",
                         tc.name,
                         static_cast<unsigned long long>(rss_delta_kib / 1024ull),
                         static_cast<unsigned long long>(rss_before.rss_kib / 1024ull),
                         static_cast<unsigned long long>(rss_after.rss_kib / 1024ull),
                         static_cast<unsigned long long>(rss_after.hwm_kib / 1024ull));
            std::fflush(stderr);
        } else if (log_rss) {
            std::fprintf(stderr,
                         "[RSS] %s: VmRSS %llu -> %llu MiB (delta +%llu MiB), VmHWM %llu MiB\n",
                         tc.name,
                         static_cast<unsigned long long>(rss_before.rss_kib / 1024ull),
                         static_cast<unsigned long long>(rss_after.rss_kib / 1024ull),
                         static_cast<unsigned long long>(rss_delta_kib / 1024ull),
                         static_cast<unsigned long long>(rss_after.hwm_kib / 1024ull));
            std::fflush(stderr);
        }

        if (failures.empty() && total_failures == 0u) {
            std::printf("[PASS] %s (%lld ms)\n", tc.name, elapsed_ms);
            ++passed;
        } else {
            std::printf("[FAIL] %s (%lld ms)\n", tc.name, elapsed_ms);
            for (const TestFailure& f : failures) {
                std::printf("  %s:%d: %s\n", f.file, f.line, f.message.c_str());
            }
            if (total_failures > failures.size()) {
                std::printf("  ... (%zu additional failures suppressed; stored cap=%zu, abort cap=%zu)\n",
                            total_failures - failures.size(),
                            kMaxStoredFailuresPerTest,
                            kMaxTotalFailuresPerTest);
            }
            ++failed;
        }
        // stdout is fully buffered when CTest captures it, and a suite that is killed for a timeout would lose
        // the results it already has.
        std::fflush(stdout);
    }

    rss_watchdog.stop();

    if (log_rss) {
        const detail::ProcessRss rss_final = detail::read_process_rss_kib();
        std::fprintf(stderr,
                     "[RSS-SUMMARY] Peak VmHWM: %llu MiB, final VmRSS: %llu MiB (limit=%llu MiB)\n",
                     static_cast<unsigned long long>(rss_final.hwm_kib / 1024ull),
                     static_cast<unsigned long long>(rss_final.rss_kib / 1024ull),
                     static_cast<unsigned long long>(max_rss_mib));
        std::fflush(stderr);
    }

    if (created_isolated_cache && !isolated_cache_dir.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(isolated_cache_dir, ec);
    }

    std::printf("\nSummary: %u passed, %u failed (%zu total)\n",
                passed, failed, test_registry().size());
    if (skipped > 0u) {
        std::printf("%u case(s) skipped by STRATUM_TEST_FILTER='%s'\n", skipped, filter.c_str());
        // A filter that matches nothing must not look like a passing suite.
        if (passed + failed == 0u) return 1;
    }
    return failed == 0 ? 0 : 1;
}

} // namespace stratum::test

namespace stratum {
using test::run_all_tests;
} // namespace stratum

#define STRATUM_TEST(name)                                                       \
    static void stratum_test_fn_##name();                                        \
    static ::stratum::test::TestRegistrar stratum_test_reg_##name(               \
        #name, &stratum_test_fn_##name);                                         \
    static void stratum_test_fn_##name()

#define STRATUM_EXPECT_TRUE(expr)                                                \
    do {                                                                         \
        if (!(expr)) {                                                           \
            ::stratum::test::detail::record_failure(                             \
                __FILE__, __LINE__, std::string("Expected true: ") + #expr);     \
        }                                                                        \
    } while (false)

#define STRATUM_EXPECT_FALSE(expr)                                               \
    do {                                                                         \
        if ((expr)) {                                                            \
            ::stratum::test::detail::record_failure(                             \
                __FILE__, __LINE__, std::string("Expected false: ") + #expr);    \
        }                                                                        \
    } while (false)

#define STRATUM_EXPECT_EQ(a, b)                                                  \
    ::stratum::test::detail::expect_eq((a), (b), #a, #b, __FILE__, __LINE__)

#define STRATUM_EXPECT_NE(a, b)                                                  \
    ::stratum::test::detail::expect_ne((a), (b), #a, #b, __FILE__, __LINE__)

#define STRATUM_EXPECT_NEAR(a, b, eps)                                           \
    ::stratum::test::detail::expect_near(                                        \
        static_cast<double>(a), static_cast<double>(b),                          \
        static_cast<double>(eps), #a, #b, __FILE__, __LINE__)
