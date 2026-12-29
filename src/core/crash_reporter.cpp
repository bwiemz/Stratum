#include "stratum/core/crash_reporter.hpp"

#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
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
    #include <stdlib.h>
#else
    #include <cerrno>
    #include <ctime>
    #include <dlfcn.h>
    #include <fcntl.h>
    #if defined(__APPLE__)
        #include <mach/mach.h>
        #include <sys/resource.h>
    #endif
    #include <sys/mman.h>
    #include <unistd.h>
    #if defined(__has_include)
        #if __has_include(<execinfo.h>) && !defined(__ANDROID__) && !defined(STRATUM_TARGET_WASM)
            #include <execinfo.h>
            #define STRATUM_HAS_EXECINFO 1
        #endif
        #if __has_include(<cxxabi.h>) && (defined(__GNUC__) || defined(__clang__))
            #include <cxxabi.h>
            #define STRATUM_HAS_CXXABI 1
        #endif
    #endif
#endif

namespace stratum::core {
namespace {

constexpr size_t kMaxStackFrames = 64u;
constexpr size_t kCrashDirCap = 512u;
constexpr size_t kCrashPathCap = 640u;
constexpr size_t kCrashTmpPathCap = 672u;
constexpr size_t kCrashJsonCap = 262144u; // 256 KiB static pre-allocated JSON assembly buffer
constexpr size_t kScenePathCap = 256u;
constexpr size_t kBackendCap = 32u;
constexpr size_t kMcpToolCap = 64u;
constexpr size_t kActionCap = 128u;
constexpr size_t kBuildCfgCap = 64u;
constexpr size_t kEngineVerCap = 32u;

struct StaticBreadcrumbs {
    char scene_path[kScenePathCap]{};
    char backend[kBackendCap]{};
    char last_mcp_tool[kMcpToolCap]{};
    char last_action[kActionCap]{};
    char build_config[kBuildCfgCap]{};
    char engine_version[kEngineVerCap]{};
};

// ============================================================================
// File-scope static crash state (ZERO heap allocations, NO __cxa_guard_acquire)
// ============================================================================

// Double-buffered string breadcrumbs: writers lock g_bc_mutex, mutate inactive slot,
// and publish via atomic release store. Fatal signal handler reads active slot lock-free.
StaticBreadcrumbs g_bc_buf[2];
std::atomic<uint32_t> g_bc_active{0u};
std::atomic<uint64_t> g_bc_fixed_tick{0ULL};
std::atomic<uint64_t> g_bc_frame_index{0ULL};
std::mutex g_bc_mutex;

std::mutex g_lifecycle_mutex;
std::atomic<bool> g_installed{false};
std::atomic<bool> g_fatal_handlers_active{false};
std::atomic<uint32_t> g_max_recent_logs{static_cast<uint32_t>(kLogRingCapacity)};
std::atomic<int> g_in_crash_handler{0};
std::atomic<uint64_t> g_snapshot_seq{0ULL};

// Pre-allocated fatal handler workspace (strictly touched only inside fatal handler
// after acquiring g_in_crash_handler, or during install_crash_reporter under g_lifecycle_mutex).
char g_crash_dir[kCrashDirCap]{};
char g_crash_path_buf[kCrashPathCap]{};
char g_crash_tmp_path_buf[kCrashTmpPathCap]{};
char g_crash_json_buf[kCrashJsonCap]{};
void* g_crash_frames[kMaxStackFrames]{};
LogRingEntry g_crash_logs[kLogRingCapacity]{};
#if !defined(_WIN32)
alignas(16) unsigned char g_altstack_storage[131072]{}; // 128 KiB static sigaltstack
char g_proc_status_buf[4096]{};
constexpr int kFatalSignals[] = {SIGSEGV, SIGABRT, SIGFPE, SIGILL, SIGBUS};
constexpr size_t kNumFatalSignals = sizeof(kFatalSignals) / sizeof(kFatalSignals[0]);
struct sigaction g_prev_sigactions[kNumFatalSignals]{};
bool g_has_prev_sigaction[kNumFatalSignals]{};
stack_t g_prev_altstack{};
bool g_installed_altstack = false;
#else
LPTOP_LEVEL_EXCEPTION_FILTER g_prev_exception_filter = nullptr;
using WinSignalFn = void (*)(int);
WinSignalFn g_prev_sigabrt = nullptr;
bool g_installed_win32_handlers = false;
#endif
std::terminate_handler g_prev_terminate = nullptr;
bool g_installed_terminate = false;

// ============================================================================
// Pure async-signal-safe string / integer / JSON helpers (ZERO heap, ZERO stdio)
// ============================================================================

constexpr const char* host_arch_cstr() noexcept {
#if defined(STRATUM_TARGET_WASM) || defined(__EMSCRIPTEN__)
    return "wasm32";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#elif defined(__arm__) || defined(_M_ARM)
    return "arm";
#else
    return "unknown";
#endif
}

constexpr const char* host_os_cstr() noexcept {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#else
    return "linux";
#endif
}

const char* memory_tag_cstr(MemoryTag tag) noexcept {
    switch (tag) {
        case MemoryTag::Core:       return "Core";
        case MemoryTag::ECS:        return "ECS";
        case MemoryTag::Render:     return "Render";
        case MemoryTag::Physics:    return "Physics";
        case MemoryTag::Assets:     return "Assets";
        case MemoryTag::Scene:      return "Scene";
        case MemoryTag::Temp:       return "Temp";
        case MemoryTag::Animation:  return "Animation";
        case MemoryTag::Editor:     return "Editor";
        case MemoryTag::Audio:      return "Audio";
        case MemoryTag::Scripting:  return "Scripting";
        case MemoryTag::Network:    return "Network";
        case MemoryTag::UI:         return "UI";
        case MemoryTag::Navigation: return "Navigation";
        case MemoryTag::Particles:  return "Particles";
        case MemoryTag::Terrain:    return "Terrain";
        case MemoryTag::AI:         return "AI";
        case MemoryTag::Plugin:     return "Plugin";
        case MemoryTag::Count:      return "Count";
    }
    return "Unknown";
}

const char* log_level_cstr(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
    }
    return "UNKNOWN";
}

size_t bounded_cstr_len(const char* s, size_t max_len) noexcept {
    if (!s) {
        return 0u;
    }
    size_t n = 0u;
    while (n < max_len && s[n] != '\0') {
        ++n;
    }
    return n;
}

void copy_cstr_bounded(char* dst, size_t cap, std::string_view src) noexcept {
    if (!dst || cap == 0u) {
        return;
    }
    const size_t n = std::min(src.size(), cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

struct StaticBufferWriter {
    char* buf = nullptr;
    size_t cap = 0u;
    size_t len = 0u;

    void reset(char* target, size_t capacity) noexcept {
        buf = target;
        cap = capacity;
        len = 0u;
        if (buf && cap > 0u) {
            buf[0] = '\0';
        }
    }

    [[nodiscard]] size_t remaining() const noexcept {
        return (cap > len + 1u) ? (cap - 1u - len) : 0u;
    }

    void push_char(char c) noexcept {
        if (len + 1u < cap) {
            buf[len++] = c;
            buf[len] = '\0';
        }
    }

    void append_raw(const char* s, size_t n) noexcept {
        if (!s || n == 0u) {
            return;
        }
        const size_t avail = remaining();
        const size_t to_copy = (n < avail) ? n : avail;
        if (to_copy > 0u) {
            std::memcpy(buf + len, s, to_copy);
            len += to_copy;
            buf[len] = '\0';
        }
    }

    void append_lit(const char* s) noexcept {
        if (!s) {
            return;
        }
        size_t n = 0u;
        while (s[n] != '\0') {
            ++n;
        }
        append_raw(s, n);
    }

    void append_u64(uint64_t val) noexcept {
        char tmp[24];
        size_t pos = 0u;
        if (val == 0ULL) {
            tmp[pos++] = '0';
        } else {
            while (val > 0ULL && pos < sizeof(tmp)) {
                tmp[pos++] = static_cast<char>('0' + (val % 10ULL));
                val /= 10ULL;
            }
        }
        while (pos > 0u) {
            push_char(tmp[--pos]);
        }
    }

    void append_i64(int64_t val) noexcept {
        if (val < 0) {
            push_char('-');
            // Avoid UB on INT64_MIN by converting via uint64_t subtraction.
            const uint64_t mag = 0ULL - static_cast<uint64_t>(val);
            append_u64(mag);
        } else {
            append_u64(static_cast<uint64_t>(val));
        }
    }

    void append_hex_u64(uint64_t val) noexcept {
        static constexpr char kHex[] = "0123456789abcdef";
        append_raw("0x", 2u);
        for (int shift = 60; shift >= 0; shift -= 4) {
            push_char(kHex[(val >> static_cast<unsigned>(shift)) & 0xFULL]);
        }
    }

    void append_json_string(const char* s, size_t max_len) noexcept {
        static constexpr char kHex[] = "0123456789abcdef";
        push_char('"');
        if (s) {
            const size_t n = bounded_cstr_len(s, max_len);
            for (size_t i = 0u; i < n; ++i) {
                const unsigned char ch = static_cast<unsigned char>(s[i]);
                switch (ch) {
                    case '"':  append_raw("\\\"", 2u); break;
                    case '\\': append_raw("\\\\", 2u); break;
                    case '\b': append_raw("\\b", 2u); break;
                    case '\f': append_raw("\\f", 2u); break;
                    case '\n': append_raw("\\n", 2u); break;
                    case '\r': append_raw("\\r", 2u); break;
                    case '\t': append_raw("\\t", 2u); break;
                    default:
                        if (ch < 0x20u) {
                            char esc[6] = {'\\', 'u', '0', '0',
                                           kHex[(ch >> 4u) & 0x0Fu],
                                           kHex[ch & 0x0Fu]};
                            append_raw(esc, 6u);
                        } else {
                            push_char(static_cast<char>(ch));
                        }
                        break;
                }
            }
        }
        push_char('"');
    }

    void append_json_cstr(const char* s) noexcept {
        if (!s) {
            append_raw("\"\"", 2u);
            return;
        }
        size_t n = 0u;
        while (s[n] != '\0') {
            ++n;
        }
        append_json_string(s, n);
    }
};

// Async-signal-safe process RSS reader (Linux: /proc/self/status via open/read/close
// into caller-supplied scratch buffer so fatal handler uses static storage while
// concurrent non-fatal snapshots use stack-local storage; macOS: mach_task_basic_info /
// getrusage; Win32: GetProcessMemoryInfo).
uint64_t read_process_rss_async_signal_safe(char* scratch, size_t scratch_cap) noexcept {
#if defined(_WIN32)
    (void)scratch;
    (void)scratch_cap;
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (::GetProcessMemoryInfo(::GetCurrentProcess(),
                               reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                               static_cast<DWORD>(sizeof(pmc)))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize);
    }
    return 0ULL;
#elif defined(__APPLE__)
    (void)scratch;
    (void)scratch_cap;
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS &&
        info.resident_size > 0u) {
        return static_cast<uint64_t>(info.resident_size);
    }
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        // On Darwin/macOS, ru_maxrss is reported in bytes.
        return static_cast<uint64_t>(ru.ru_maxrss);
    }
    return 0ULL;
#else
    if (!scratch || scratch_cap < 2u) {
        return 0ULL;
    }
    const int fd = ::open("/proc/self/status", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0ULL;
    }
    size_t total_read = 0u;
    while (total_read + 1u < scratch_cap) {
        const ssize_t n = ::read(fd, scratch + total_read,
                                 scratch_cap - 1u - total_read);
        if (n > 0) {
            total_read += static_cast<size_t>(n);
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(fd);
    scratch[total_read] = '\0';

    // Scan lines for "VmRSS:"
    static constexpr char kPrefix[] = "VmRSS:";
    constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
    size_t i = 0u;
    while (i < total_read) {
        const size_t line_start = i;
        while (i < total_read && scratch[i] != '\n') {
            ++i;
        }
        const size_t line_end = i;
        if (i < total_read && scratch[i] == '\n') {
            ++i;
        }
        if (line_end - line_start >= kPrefixLen &&
            std::memcmp(scratch + line_start, kPrefix, kPrefixLen) == 0) {
            size_t p = line_start + kPrefixLen;
            while (p < line_end && (scratch[p] == ' ' || scratch[p] == '\t')) {
                ++p;
            }
            uint64_t kb = 0ULL;
            bool any_digit = false;
            while (p < line_end && scratch[p] >= '0' && scratch[p] <= '9') {
                any_digit = true;
                kb = kb * 10ULL + static_cast<uint64_t>(scratch[p] - '0');
                ++p;
            }
            if (any_digit) {
                return kb * 1024ULL;
            }
        }
    }
    return 0ULL;
#endif
}

uint64_t current_unix_ms_async_signal_safe() noexcept {
#if defined(_WIN32)
    FILETIME ft{};
    ::GetSystemTimeAsFileTime(&ft);
    const uint64_t ticks = (static_cast<uint64_t>(ft.dwHighDateTime) << 32u) |
                           static_cast<uint64_t>(ft.dwLowDateTime);
    constexpr uint64_t kEpochDiff100Ns = 116444736000000000ULL;
    if (ticks <= kEpochDiff100Ns) {
        return 0ULL;
    }
    return (ticks - kEpochDiff100Ns) / 10000ULL;
#else
    struct timespec ts{};
    if (::clock_gettime(CLOCK_REALTIME, &ts) == 0 && ts.tv_sec >= 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000ULL +
               static_cast<uint64_t>(ts.tv_nsec) / 1000000ULL;
    }
    return 0ULL;
#endif
}

uint64_t current_pid_async_signal_safe() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

size_t capture_raw_backtrace(void** out_frames, size_t max_frames) noexcept {
    if (!out_frames || max_frames == 0u) {
        return 0u;
    }
#if defined(_WIN32)
    const USHORT captured = ::CaptureStackBackTrace(
        0u, static_cast<DWORD>(max_frames), out_frames, nullptr);
    return static_cast<size_t>(captured);
#elif defined(STRATUM_HAS_EXECINFO)
    const int captured = ::backtrace(out_frames, static_cast<int>(max_frames));
    return (captured > 0) ? static_cast<size_t>(captured) : 0u;
#else
    (void)out_frames;
    (void)max_frames;
    return 0u;
#endif
}

#if !defined(_WIN32)
const char* posix_signal_name(int sig) noexcept {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV";
        case SIGABRT: return "SIGABRT";
        case SIGFPE:  return "SIGFPE";
        case SIGILL:  return "SIGILL";
        case SIGBUS:  return "SIGBUS";
        default:      return "SIGNAL";
    }
}

void write_all_fd(int fd, const char* data, size_t len) noexcept {
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n > 0) {
            off += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
}
#else
const char* win32_exception_signal_name(DWORD code) noexcept {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION:     return "SIGSEGV";
        case EXCEPTION_IN_PAGE_ERROR:        return "SIGBUS";
        case EXCEPTION_ILLEGAL_INSTRUCTION:  return "SIGILL";
        case EXCEPTION_PRIV_INSTRUCTION:     return "SIGILL";
        case EXCEPTION_INT_DIVIDE_BY_ZERO:   return "SIGFPE";
        case EXCEPTION_FLT_DIVIDE_BY_ZERO:   return "SIGFPE";
        case EXCEPTION_FLT_INVALID_OPERATION:return "SIGFPE";
        case EXCEPTION_STACK_OVERFLOW:       return "SIGSEGV";
        default:                             return "SEH_EXCEPTION";
    }
}

const char* win32_exception_detail_name(DWORD code) noexcept {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION:     return "EXCEPTION_ACCESS_VIOLATION";
        case EXCEPTION_IN_PAGE_ERROR:        return "EXCEPTION_IN_PAGE_ERROR";
        case EXCEPTION_ILLEGAL_INSTRUCTION:  return "EXCEPTION_ILLEGAL_INSTRUCTION";
        case EXCEPTION_PRIV_INSTRUCTION:     return "EXCEPTION_PRIV_INSTRUCTION";
        case EXCEPTION_INT_DIVIDE_BY_ZERO:   return "EXCEPTION_INT_DIVIDE_BY_ZERO";
        case EXCEPTION_FLT_DIVIDE_BY_ZERO:   return "EXCEPTION_FLT_DIVIDE_BY_ZERO";
        case EXCEPTION_FLT_INVALID_OPERATION:return "EXCEPTION_FLT_INVALID_OPERATION";
        case EXCEPTION_STACK_OVERFLOW:       return "EXCEPTION_STACK_OVERFLOW";
        default:                             return "EXCEPTION_UNKNOWN";
    }
}
#endif

// Strictly async-signal-safe JSON formatter & atomic file writer for fatal crashes.
// Performs ZERO heap allocations, ZERO mutex locks, ZERO std::string, ZERO stdio/snprintf.
void write_fatal_crash_report_async_signal_safe(int signal_number,
                                                const char* signal_name,
                                                const char* reason) noexcept {
    const uint64_t ts_ms = current_unix_ms_async_signal_safe();
    const uint64_t pid = current_pid_async_signal_safe();
    const size_t frame_count = capture_raw_backtrace(g_crash_frames, kMaxStackFrames);

    const uint32_t max_logs_cfg = g_max_recent_logs.load(std::memory_order_relaxed);
    const size_t log_cap = std::min<size_t>(static_cast<size_t>(max_logs_cfg), kLogRingCapacity);
    const size_t log_count = snapshot_log_ring_async_signal_safe(g_crash_logs, log_cap);

#if !defined(_WIN32)
    const uint64_t rss_bytes = read_process_rss_async_signal_safe(
        g_proc_status_buf, sizeof(g_proc_status_buf));
#else
    const uint64_t rss_bytes = read_process_rss_async_signal_safe(nullptr, 0u);
#endif
    const uint32_t bc_idx = g_bc_active.load(std::memory_order_acquire) & 1u;
    const StaticBreadcrumbs& bc = g_bc_buf[bc_idx];
    const uint64_t bc_tick = g_bc_fixed_tick.load(std::memory_order_relaxed);
    const uint64_t bc_frame = g_bc_frame_index.load(std::memory_order_relaxed);

    const char* eng_ver = (bc.engine_version[0] != '\0') ? bc.engine_version : default_engine_version().data();
    const char* bld_cfg = (bc.build_config[0] != '\0') ? bc.build_config : default_build_config().data();

    // Format output paths: <dir>/crash_<ts>_<pid>.stcrash.json(.tmp)
    StaticBufferWriter path_w;
    path_w.reset(g_crash_path_buf, kCrashPathCap);
    if (g_crash_dir[0] != '\0') {
        path_w.append_lit(g_crash_dir);
        const char last_ch = g_crash_path_buf[path_w.len > 0u ? path_w.len - 1u : 0u];
        if (last_ch != '/' && last_ch != '\\') {
#if defined(_WIN32)
            path_w.push_char('\\');
#else
            path_w.push_char('/');
#endif
        }
    }
    path_w.append_lit("crash_");
    path_w.append_u64(ts_ms);
    path_w.push_char('_');
    path_w.append_u64(pid);
    path_w.append_lit(".stcrash.json");

    StaticBufferWriter tmp_w;
    tmp_w.reset(g_crash_tmp_path_buf, kCrashTmpPathCap);
    tmp_w.append_raw(g_crash_path_buf, path_w.len);
    tmp_w.append_lit(".tmp");

    // Assemble valid RFC-8259 JSON in pre-allocated static buffer.
    StaticBufferWriter jw;
    jw.reset(g_crash_json_buf, kCrashJsonCap);
    jw.append_lit("{\n");
    jw.append_lit("  \"schema_version\": 1,\n");
    jw.append_lit("  \"engine_version\": ");
    jw.append_json_string(eng_ver, kEngineVerCap);
    jw.append_lit(",\n  \"build_config\": ");
    jw.append_json_string(bld_cfg, kBuildCfgCap);
    jw.append_lit(",\n  \"os\": ");
    jw.append_json_cstr(host_os_cstr());
    jw.append_lit(",\n  \"arch\": ");
    jw.append_json_cstr(host_arch_cstr());
    jw.append_lit(",\n  \"pid\": ");
    jw.append_u64(pid);
    jw.append_lit(",\n  \"timestamp_unix_ms\": ");
    jw.append_u64(ts_ms);
    jw.append_lit(",\n  \"fatal\": true,\n");
    jw.append_lit("  \"signal_number\": ");
    jw.append_i64(static_cast<int64_t>(signal_number));
    jw.append_lit(",\n  \"signal_name\": ");
    jw.append_json_cstr(signal_name ? signal_name : "UNKNOWN");
    jw.append_lit(",\n  \"reason\": ");
    jw.append_json_cstr(reason ? reason : "fatal_crash");

    // Stack frames (raw hex addresses only -> strictly 0 malloc / 0 loader locks!)
    jw.append_lit(",\n  \"stack_frames\": [\n");
    for (size_t i = 0u; i < frame_count; ++i) {
        if (i > 0u) {
            jw.append_lit(",\n");
        }
        jw.append_lit("    {\"index\": ");
        jw.append_u64(static_cast<uint64_t>(i));
        jw.append_lit(", \"address\": \"");
        jw.append_hex_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_crash_frames[i])));
        jw.append_lit("\", \"symbol\": \"\", \"module\": \"\", \"offset\": 0}");
    }
    jw.append_lit("\n  ],\n");

    // Breadcrumbs
    jw.append_lit("  \"breadcrumbs\": {\n");
    jw.append_lit("    \"scene_path\": ");
    jw.append_json_string(bc.scene_path, kScenePathCap);
    jw.append_lit(",\n    \"fixed_tick\": ");
    jw.append_u64(bc_tick);
    jw.append_lit(",\n    \"frame_index\": ");
    jw.append_u64(bc_frame);
    jw.append_lit(",\n    \"backend\": ");
    jw.append_json_string(bc.backend, kBackendCap);
    jw.append_lit(",\n    \"last_mcp_tool\": ");
    jw.append_json_string(bc.last_mcp_tool, kMcpToolCap);
    jw.append_lit(",\n    \"last_action\": ");
    jw.append_json_string(bc.last_action, kActionCap);
    jw.append_lit(",\n    \"build_config\": ");
    jw.append_json_string(bld_cfg, kBuildCfgCap);
    jw.append_lit(",\n    \"engine_version\": ");
    jw.append_json_string(eng_ver, kEngineVerCap);
    jw.append_lit("\n  },\n");

    // MemoryTracker (pure relaxed atomic loads, 100% async-signal-safe)
    jw.append_lit("  \"memory_tracker\": {\n");
    jw.append_lit("    \"total_live_bytes\": ");
    jw.append_u64(MemoryTracker::total_live_bytes());
    jw.append_lit(",\n    \"total_peak_bytes\": ");
    jw.append_u64(MemoryTracker::total_peak_bytes());
    jw.append_lit(",\n    \"per_tag\": {\n");
    const size_t tag_count = static_cast<size_t>(MemoryTag::Count);
    for (size_t t = 0u; t < tag_count; ++t) {
        const auto tag = static_cast<MemoryTag>(t);
        const TagStats st = MemoryTracker::stats(tag);
        if (t > 0u) {
            jw.append_lit(",\n");
        }
        jw.append_lit("      ");
        jw.append_json_cstr(memory_tag_cstr(tag));
        jw.append_lit(": {\"live_bytes\": ");
        jw.append_u64(st.current_bytes);
        jw.append_lit(", \"peak_bytes\": ");
        jw.append_u64(st.peak_bytes);
        jw.append_lit(", \"total_allocs\": ");
        jw.append_u64(st.total_allocs);
        jw.append_lit(", \"total_frees\": ");
        jw.append_u64(st.total_frees);
        jw.push_char('}');
    }
    jw.append_lit("\n    }\n  },\n");

    jw.append_lit("  \"process_rss_bytes\": ");
    jw.append_u64(rss_bytes);

    // Recent logs (with headroom guard so closing brackets are ALWAYS guaranteed!)
    jw.append_lit(",\n  \"recent_logs\": [\n");
    bool emitted_any_log = false;
    for (size_t i = 0u; i < log_count; ++i) {
        if (jw.remaining() < 2048u) {
            break;
        }
        const LogRingEntry& le = g_crash_logs[i];
        if (emitted_any_log) {
            jw.append_lit(",\n");
        }
        emitted_any_log = true;
        jw.append_lit("    {\"seq\": ");
        jw.append_u64(le.seq);
        jw.append_lit(", \"timestamp_ms\": ");
        jw.append_i64(le.timestamp_ms);
        jw.append_lit(", \"level\": ");
        jw.append_json_cstr(log_level_cstr(le.level));
        jw.append_lit(", \"category\": ");
        jw.append_json_string(le.category, kLogCategoryCapacity);
        jw.append_lit(", \"message\": ");
        jw.append_json_string(le.message, kLogMessageCapacity);
        jw.push_char('}');
    }
    jw.append_lit("\n  ]\n}\n");

#if defined(_WIN32)
    HANDLE h = ::CreateFileA(
        g_crash_tmp_path_buf,
        GENERIC_WRITE,
        0,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        (void)::WriteFile(h, g_crash_json_buf, static_cast<DWORD>(jw.len), &written, nullptr);
        ::CloseHandle(h);
        (void)::MoveFileExA(g_crash_tmp_path_buf, g_crash_path_buf, MOVEFILE_REPLACE_EXISTING);
    }
#else
    const int fd = ::open(g_crash_tmp_path_buf, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd >= 0) {
        write_all_fd(fd, g_crash_json_buf, jw.len);
        (void)::close(fd);
        if (::rename(g_crash_tmp_path_buf, g_crash_path_buf) != 0) {
            // Fallback direct write if rename fails for any reason
            const int direct_fd = ::open(g_crash_path_buf, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (direct_fd >= 0) {
                write_all_fd(direct_fd, g_crash_json_buf, jw.len);
                (void)::close(direct_fd);
            }
            (void)::unlink(g_crash_tmp_path_buf);
        }
    }
    static constexpr char kNoticePrefix[] = "[StratumCrash] Wrote crash report: ";
    write_all_fd(STDERR_FILENO, kNoticePrefix, sizeof(kNoticePrefix) - 1u);
    write_all_fd(STDERR_FILENO, g_crash_path_buf, path_w.len);
    write_all_fd(STDERR_FILENO, "\n", 1u);
#endif
}

#if !defined(_WIN32)
void posix_fatal_signal_handler(int sig, siginfo_t* /*info*/, void* /*ucontext*/) noexcept {
    // Re-entrancy guard: if we crash inside the handler or concurrently, exit immediately.
    if (g_in_crash_handler.exchange(1, std::memory_order_acq_rel) == 0) {
        const char* sname = posix_signal_name(sig);
        write_fatal_crash_report_async_signal_safe(sig, sname, sname);
    }

    // Restore default disposition, unblock `sig` (masked on handler entry without SA_NODEFER),
    // and re-raise so the parent observes genuine WIFSIGNALED / WTERMSIG(status) == sig.
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    dfl.sa_flags = 0;
    (void)::sigaction(sig, &dfl, nullptr);
    sigset_t unblock{};
    sigemptyset(&unblock);
    sigaddset(&unblock, sig);
    (void)::sigprocmask(SIG_UNBLOCK, &unblock, nullptr);
    (void)::raise(sig);
    ::_exit(128 + (sig & 0x7F));
}
#else
LONG WINAPI win32_unhandled_exception_filter(EXCEPTION_POINTERS* ep) noexcept {
    const DWORD code = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionCode : 0u;
    if (g_in_crash_handler.exchange(1, std::memory_order_acq_rel) == 0) {
        write_fatal_crash_report_async_signal_safe(
            static_cast<int>(code),
            win32_exception_signal_name(code),
            win32_exception_detail_name(code));
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

void win32_abort_signal_handler(int sig) noexcept {
    if (g_in_crash_handler.exchange(1, std::memory_order_acq_rel) == 0) {
        write_fatal_crash_report_async_signal_safe(sig, "SIGABRT", "SIGABRT");
    }
    (void)std::signal(sig, SIG_DFL);
    ::_exit(128 + (sig & 0x7F));
}
#endif

void stratum_terminate_handler() noexcept {
    if (g_in_crash_handler.exchange(1, std::memory_order_acq_rel) == 0) {
        write_fatal_crash_report_async_signal_safe(SIGABRT, "TERMINATE", "std::terminate called");
    }
#if !defined(_WIN32)
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    dfl.sa_flags = 0;
    (void)::sigaction(SIGABRT, &dfl, nullptr);
    sigset_t unblock{};
    sigemptyset(&unblock);
    sigaddset(&unblock, SIGABRT);
    (void)::sigprocmask(SIG_UNBLOCK, &unblock, nullptr);
    (void)::raise(SIGABRT);
#else
    (void)std::signal(SIGABRT, SIG_DFL);
#endif
    ::_exit(134);
}

void ensure_default_breadcrumb_metadata_locked() noexcept {
    const uint32_t cur = g_bc_active.load(std::memory_order_relaxed) & 1u;
    if (g_bc_buf[cur].engine_version[0] != '\0' && g_bc_buf[cur].build_config[0] != '\0') {
        return;
    }
    const uint32_t next = cur ^ 1u;
    g_bc_buf[next] = g_bc_buf[cur];
    if (g_bc_buf[next].engine_version[0] == '\0') {
        copy_cstr_bounded(g_bc_buf[next].engine_version, kEngineVerCap, default_engine_version());
    }
    if (g_bc_buf[next].build_config[0] == '\0') {
        copy_cstr_bounded(g_bc_buf[next].build_config, kBuildCfgCap, default_build_config());
    }
    g_bc_active.store(next, std::memory_order_release);
}

void append_json_escaped(std::string& out, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (char raw_ch : s) {
        const unsigned char ch = static_cast<unsigned char>(raw_ch);
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char esc[7] = {'\\', 'u', '0', '0',
                                   kHex[(ch >> 4u) & 0x0Fu],
                                   kHex[ch & 0x0Fu], '\0'};
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
}

std::string format_hex_u64(uint64_t val) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(18u, '0');
    out[0] = '0';
    out[1] = 'x';
    for (size_t i = 0u; i < 16u; ++i) {
        const unsigned shift = static_cast<unsigned>((15u - i) * 4u);
        out[2u + i] = kHex[(val >> shift) & 0xFULL];
    }
    return out;
}

std::string format_double_clean(double v) {
    if (!std::isfinite(v)) {
        return "0.0";
    }
    char buf[64]{};
    const int n = std::snprintf(buf, sizeof(buf), "%.6f", v);
    if (n <= 0) {
        return "0.0";
    }
    return std::string(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1u))));
}

struct SymbolizedFrame {
    uint32_t index = 0u;
    uint64_t address = 0ULL;
    std::string symbol;
    std::string module;
    uint64_t offset = 0ULL;
};

std::vector<SymbolizedFrame> capture_symbolized_stack_frames() {
    void* addrs[kMaxStackFrames]{};
    const size_t n = capture_raw_backtrace(addrs, kMaxStackFrames);
    std::vector<SymbolizedFrame> frames;
    frames.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        SymbolizedFrame sf{};
        sf.index = static_cast<uint32_t>(i);
        sf.address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(addrs[i]));
#if defined(_WIN32)
        HMODULE mod = nullptr;
        if (::GetModuleHandleExA(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCSTR>(addrs[i]),
                &mod) && mod != nullptr) {
            char mod_path[512]{};
            const DWORD mlen = ::GetModuleFileNameA(mod, mod_path, static_cast<DWORD>(sizeof(mod_path)));
            if (mlen > 0u && mlen < sizeof(mod_path)) {
                sf.module.assign(mod_path, static_cast<size_t>(mlen));
            }
            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(mod);
            if (sf.address >= static_cast<uint64_t>(base_addr)) {
                sf.offset = sf.address - static_cast<uint64_t>(base_addr);
            }
        }
#elif !defined(STRATUM_TARGET_WASM)
        Dl_info dli{};
        if (::dladdr(addrs[i], &dli) != 0) {
            if (dli.dli_fname != nullptr) {
                sf.module = dli.dli_fname;
            }
            if (dli.dli_sname != nullptr) {
#if defined(STRATUM_HAS_CXXABI)
                int demangle_status = 0;
                char* demangled = abi::__cxa_demangle(dli.dli_sname, nullptr, nullptr, &demangle_status);
                if (demangle_status == 0 && demangled != nullptr) {
                    sf.symbol = demangled;
                } else {
                    sf.symbol = dli.dli_sname;
                }
                if (demangled != nullptr) {
                    std::free(demangled);
                }
#else
                sf.symbol = dli.dli_sname;
#endif
                if (dli.dli_saddr != nullptr) {
                    const uint64_t sym_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dli.dli_saddr));
                    if (sf.address >= sym_addr) {
                        sf.offset = sf.address - sym_addr;
                    }
                }
            }
        }
#endif
        frames.push_back(std::move(sf));
    }
    return frames;
}

void uninstall_handlers_locked() noexcept {
    if (g_installed_terminate) {
        std::set_terminate(g_prev_terminate);
        g_prev_terminate = nullptr;
        g_installed_terminate = false;
    }

#if !defined(_WIN32)
    for (size_t i = 0u; i < kNumFatalSignals; ++i) {
        if (g_has_prev_sigaction[i]) {
            (void)::sigaction(kFatalSignals[i], &g_prev_sigactions[i], nullptr);
            g_has_prev_sigaction[i] = false;
        }
    }
    if (g_installed_altstack) {
        if ((g_prev_altstack.ss_flags & SS_DISABLE) != 0) {
            stack_t disable_ss{};
            disable_ss.ss_flags = SS_DISABLE;
            (void)::sigaltstack(&disable_ss, nullptr);
        } else {
            (void)::sigaltstack(&g_prev_altstack, nullptr);
        }
        g_installed_altstack = false;
    }
#else
    if (g_installed_win32_handlers) {
        (void)::SetUnhandledExceptionFilter(g_prev_exception_filter);
        g_prev_exception_filter = nullptr;
        if (g_prev_sigabrt != nullptr && g_prev_sigabrt != SIG_ERR) {
            (void)std::signal(SIGABRT, g_prev_sigabrt);
        } else {
            (void)std::signal(SIGABRT, SIG_DFL);
        }
        g_prev_sigabrt = nullptr;
        g_installed_win32_handlers = false;
    }
#endif
    g_fatal_handlers_active.store(false, std::memory_order_release);
}

} // namespace

std::string_view default_engine_version() noexcept {
#ifdef STRATUM_ENGINE_VERSION
    return STRATUM_ENGINE_VERSION;
#else
    return "0.1.0";
#endif
}

std::string_view default_build_config() noexcept {
#ifdef STRATUM_BUILD_CONFIG
    constexpr std::string_view kCfg = STRATUM_BUILD_CONFIG;
    if constexpr (!kCfg.empty() && kCfg != "Unknown") {
        return kCfg;
    } else {
#if defined(NDEBUG)
        return "Release";
#else
        return "Debug";
#endif
    }
#elif defined(NDEBUG)
    return "Release";
#else
    return "Debug";
#endif
}

Status install_crash_reporter(const CrashReporterConfig& config) {
    std::scoped_lock lock(g_lifecycle_mutex);

    // Transactional validation FIRST: resolve & verify target crash directory BEFORE
    // touching any existing installed handlers so failed reconfiguration leaves prior
    // crash reporting completely intact.
    std::filesystem::path dir = config.crash_dir;
    if (dir.empty()) {
        if (const char* env_dir = std::getenv("STRATUM_CRASH_DIR"); env_dir != nullptr && env_dir[0] != '\0') {
            dir = std::filesystem::path(env_dir);
        } else {
            dir = os_temp_dir();
        }
    }

    const std::string dir_str = dir.string();
    if (dir_str.size() >= kCrashDirCap) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Crash directory path exceeds static buffer limit"));
    }

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec) || ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed creating crash directory '" + dir_str + "'" +
                (ec ? (": " + ec.message()) : std::string(" (path is not a directory)"))));
    }

    // Tear down any previous handlers only after new configuration is fully validated.
    uninstall_handlers_locked();
    g_in_crash_handler.store(0, std::memory_order_relaxed);
    copy_cstr_bounded(g_crash_dir, kCrashDirCap, dir_str);

    const uint32_t clamped_logs = std::min<uint32_t>(
        config.max_recent_logs, static_cast<uint32_t>(kLogRingCapacity));
    g_max_recent_logs.store(clamped_logs, std::memory_order_relaxed);

    // Seed metadata breadcrumbs (engine_version / build_config).
    {
        std::scoped_lock bc_lock(g_bc_mutex);
        const uint32_t cur = g_bc_active.load(std::memory_order_relaxed) & 1u;
        const uint32_t next = cur ^ 1u;
        g_bc_buf[next] = g_bc_buf[cur];
        const std::string_view ev = config.engine_version.empty()
            ? default_engine_version()
            : std::string_view(config.engine_version);
        const std::string_view bc = config.build_config.empty()
            ? default_build_config()
            : std::string_view(config.build_config);
        copy_cstr_bounded(g_bc_buf[next].engine_version, kEngineVerCap, ev);
        copy_cstr_bounded(g_bc_buf[next].build_config, kBuildCfgCap, bc);
        g_bc_active.store(next, std::memory_order_release);
    }

    const bool allow_fatal = !is_compiled_with_sanitizer() || config.force_install_under_sanitizer;
    bool fatal_active = false;

    if (allow_fatal) {
        // Pre-warm backtrace() outside any signal handler so libgcc_s is already loaded
        // and subsequent calls inside a fatal signal handler never trigger dlopen/malloc.
        void* warmup_frames[4]{};
        (void)capture_raw_backtrace(warmup_frames, 4u);

        if (config.install_signal_handlers) {
#if !defined(_WIN32)
            stack_t ss{};
            ss.ss_sp = g_altstack_storage;
            ss.ss_size = sizeof(g_altstack_storage);
            ss.ss_flags = 0;
            if (::sigaltstack(&ss, &g_prev_altstack) == 0) {
                g_installed_altstack = true;
            }

            struct sigaction sa{};
            sa.sa_sigaction = &posix_fatal_signal_handler;
            sigemptyset(&sa.sa_mask);
            sa.sa_flags = SA_SIGINFO | (g_installed_altstack ? SA_ONSTACK : 0);

            for (size_t i = 0u; i < kNumFatalSignals; ++i) {
                if (::sigaction(kFatalSignals[i], &sa, &g_prev_sigactions[i]) == 0) {
                    g_has_prev_sigaction[i] = true;
                    fatal_active = true;
                }
            }
#else
            ::_set_abort_behavior(0u, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
            g_prev_exception_filter = ::SetUnhandledExceptionFilter(&win32_unhandled_exception_filter);
            g_prev_sigabrt = std::signal(SIGABRT, &win32_abort_signal_handler);
            g_installed_win32_handlers = true;
            fatal_active = true;
#endif
        }

        if (config.install_terminate_handler) {
            g_prev_terminate = std::set_terminate(&stratum_terminate_handler);
            g_installed_terminate = true;
            fatal_active = true;
        }
    }

    g_fatal_handlers_active.store(fatal_active, std::memory_order_release);
    g_installed.store(true, std::memory_order_release);
    return {};
}

void shutdown_crash_reporter() noexcept {
    std::scoped_lock lock(g_lifecycle_mutex);
    uninstall_handlers_locked();
    g_installed.store(false, std::memory_order_release);
    g_in_crash_handler.store(0, std::memory_order_relaxed);
}

bool is_crash_reporter_installed() noexcept {
    return g_installed.load(std::memory_order_acquire);
}

bool are_fatal_handlers_active() noexcept {
    return g_fatal_handlers_active.load(std::memory_order_acquire);
}

std::filesystem::path crash_reporter_dir() {
    std::scoped_lock lock(g_lifecycle_mutex);
    if (g_crash_dir[0] != '\0') {
        return std::filesystem::path(g_crash_dir);
    }
    if (const char* env_dir = std::getenv("STRATUM_CRASH_DIR"); env_dir != nullptr && env_dir[0] != '\0') {
        return std::filesystem::path(env_dir);
    }
    return os_temp_dir();
}

void set_crash_breadcrumb(CrashBreadcrumbField field, std::string_view value) noexcept {
    std::scoped_lock lock(g_bc_mutex);
    ensure_default_breadcrumb_metadata_locked();
    const uint32_t cur = g_bc_active.load(std::memory_order_relaxed) & 1u;
    const uint32_t next = cur ^ 1u;
    g_bc_buf[next] = g_bc_buf[cur];
    switch (field) {
        case CrashBreadcrumbField::ScenePath:
            copy_cstr_bounded(g_bc_buf[next].scene_path, kScenePathCap, value);
            break;
        case CrashBreadcrumbField::Backend:
            copy_cstr_bounded(g_bc_buf[next].backend, kBackendCap, value);
            break;
        case CrashBreadcrumbField::LastMcpTool:
            copy_cstr_bounded(g_bc_buf[next].last_mcp_tool, kMcpToolCap, value);
            break;
        case CrashBreadcrumbField::LastAction:
            copy_cstr_bounded(g_bc_buf[next].last_action, kActionCap, value);
            break;
        case CrashBreadcrumbField::BuildConfig:
            copy_cstr_bounded(g_bc_buf[next].build_config, kBuildCfgCap, value);
            break;
        case CrashBreadcrumbField::EngineVersion:
            copy_cstr_bounded(g_bc_buf[next].engine_version, kEngineVerCap, value);
            break;
    }
    g_bc_active.store(next, std::memory_order_release);
}

void set_crash_breadcrumb_tick(uint64_t fixed_tick) noexcept {
    g_bc_fixed_tick.store(fixed_tick, std::memory_order_relaxed);
}

void set_crash_breadcrumb_frame(uint64_t frame_index) noexcept {
    g_bc_frame_index.store(frame_index, std::memory_order_relaxed);
}

void set_crash_context(const CrashContext& ctx) noexcept {
    std::scoped_lock lock(g_bc_mutex);
    const uint32_t cur = g_bc_active.load(std::memory_order_relaxed) & 1u;
    const uint32_t next = cur ^ 1u;
    g_bc_buf[next] = StaticBreadcrumbs{};
    copy_cstr_bounded(g_bc_buf[next].scene_path, kScenePathCap, ctx.scene_path);
    copy_cstr_bounded(g_bc_buf[next].backend, kBackendCap, ctx.backend);
    copy_cstr_bounded(g_bc_buf[next].last_mcp_tool, kMcpToolCap, ctx.last_mcp_tool);
    copy_cstr_bounded(g_bc_buf[next].last_action, kActionCap, ctx.last_action);
    copy_cstr_bounded(
        g_bc_buf[next].build_config,
        kBuildCfgCap,
        ctx.build_config.empty() ? default_build_config() : std::string_view(ctx.build_config));
    copy_cstr_bounded(
        g_bc_buf[next].engine_version,
        kEngineVerCap,
        ctx.engine_version.empty() ? default_engine_version() : std::string_view(ctx.engine_version));
    g_bc_active.store(next, std::memory_order_release);

    g_bc_fixed_tick.store(ctx.fixed_tick, std::memory_order_relaxed);
    g_bc_frame_index.store(ctx.frame_index, std::memory_order_relaxed);
}

void clear_crash_breadcrumbs() noexcept {
    std::scoped_lock lock(g_bc_mutex);
    const uint32_t cur = g_bc_active.load(std::memory_order_relaxed) & 1u;
    const uint32_t next = cur ^ 1u;
    g_bc_buf[next] = StaticBreadcrumbs{};
    copy_cstr_bounded(g_bc_buf[next].engine_version, kEngineVerCap, default_engine_version());
    copy_cstr_bounded(g_bc_buf[next].build_config, kBuildCfgCap, default_build_config());
    g_bc_active.store(next, std::memory_order_release);

    g_bc_fixed_tick.store(0ULL, std::memory_order_relaxed);
    g_bc_frame_index.store(0ULL, std::memory_order_relaxed);
}

CrashContext get_crash_breadcrumbs() {
    CrashContext out{};
    {
        std::scoped_lock lock(g_bc_mutex);
        ensure_default_breadcrumb_metadata_locked();
        const uint32_t cur = g_bc_active.load(std::memory_order_relaxed) & 1u;
        const StaticBreadcrumbs& bc = g_bc_buf[cur];
        out.scene_path = bc.scene_path;
        out.backend = bc.backend;
        out.last_mcp_tool = bc.last_mcp_tool;
        out.last_action = bc.last_action;
        out.build_config = bc.build_config;
        out.engine_version = bc.engine_version;
    }
    out.fixed_tick = g_bc_fixed_tick.load(std::memory_order_relaxed);
    out.frame_index = g_bc_frame_index.load(std::memory_order_relaxed);
    return out;
}

Result<DiagnosticSnapshotResult> capture_diagnostic_snapshot(
    const std::filesystem::path& out_path,
    std::string_view reason) {
    if (out_path.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "capture_diagnostic_snapshot requires a non-empty output path"));
    }

    const uint64_t ts_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    const uint64_t pid = os_pid();

    const CrashContext bc = get_crash_breadcrumbs();
    const std::vector<SymbolizedFrame> frames = capture_symbolized_stack_frames();
    const uint32_t max_logs_cfg = g_max_recent_logs.load(std::memory_order_relaxed);
    const std::vector<LogRingEntry> logs = recent_log_entries(
        std::min<size_t>(static_cast<size_t>(max_logs_cfg), kLogRingCapacity));
    char status_buf[4096]{};
    const uint64_t rss_bytes = read_process_rss_async_signal_safe(status_buf, sizeof(status_buf));
    const uint64_t total_live = MemoryTracker::total_live_bytes();
    const uint64_t total_peak = MemoryTracker::total_peak_bytes();

    const bool prof_active = Profiler::is_enabled() || (Profiler::frame_count() > 0ULL);
    ProfilerSnapshot prof_snap{};
    if (prof_active) {
        prof_snap = Profiler::snapshot(60u);
    }

    const std::string_view eng_ver = bc.engine_version.empty()
        ? default_engine_version()
        : std::string_view(bc.engine_version);
    const std::string_view bld_cfg = bc.build_config.empty()
        ? default_build_config()
        : std::string_view(bc.build_config);

    std::string json;
    json.reserve(16384u);
    json += "{\n";
    json += "  \"schema_version\": 1,\n";
    json += "  \"engine_version\": ";
    append_json_escaped(json, eng_ver);
    json += ",\n  \"build_config\": ";
    append_json_escaped(json, bld_cfg);
    json += ",\n  \"os\": ";
    append_json_escaped(json, host_os_cstr());
    json += ",\n  \"arch\": ";
    append_json_escaped(json, host_arch_cstr());
    json += ",\n  \"pid\": " + std::to_string(pid);
    json += ",\n  \"timestamp_unix_ms\": " + std::to_string(ts_ms);
    json += ",\n  \"fatal\": false,\n";
    json += "  \"signal_number\": 0,\n";
    json += "  \"signal_name\": \"NONE\",\n";
    json += "  \"reason\": ";
    append_json_escaped(json, reason.empty() ? std::string_view("diagnostic_snapshot") : reason);

    // Stack frames (symbolized)
    json += ",\n  \"stack_frames\": [\n";
    for (size_t i = 0u; i < frames.size(); ++i) {
        const SymbolizedFrame& f = frames[i];
        if (i > 0u) {
            json += ",\n";
        }
        json += "    {\"index\": " + std::to_string(f.index);
        json += ", \"address\": \"" + format_hex_u64(f.address) + "\"";
        json += ", \"symbol\": ";
        append_json_escaped(json, f.symbol);
        json += ", \"module\": ";
        append_json_escaped(json, f.module);
        json += ", \"offset\": " + std::to_string(f.offset) + "}";
    }
    json += "\n  ],\n";

    // Breadcrumbs
    json += "  \"breadcrumbs\": {\n";
    json += "    \"scene_path\": ";
    append_json_escaped(json, bc.scene_path);
    json += ",\n    \"fixed_tick\": " + std::to_string(bc.fixed_tick);
    json += ",\n    \"frame_index\": " + std::to_string(bc.frame_index);
    json += ",\n    \"backend\": ";
    append_json_escaped(json, bc.backend);
    json += ",\n    \"last_mcp_tool\": ";
    append_json_escaped(json, bc.last_mcp_tool);
    json += ",\n    \"last_action\": ";
    append_json_escaped(json, bc.last_action);
    json += ",\n    \"build_config\": ";
    append_json_escaped(json, bld_cfg);
    json += ",\n    \"engine_version\": ";
    append_json_escaped(json, eng_ver);
    json += "\n  },\n";

    // MemoryTracker per-tag stats
    json += "  \"memory_tracker\": {\n";
    json += "    \"total_live_bytes\": " + std::to_string(total_live);
    json += ",\n    \"total_peak_bytes\": " + std::to_string(total_peak);
    json += ",\n    \"per_tag\": {\n";
    const size_t tag_count = static_cast<size_t>(MemoryTag::Count);
    for (size_t t = 0u; t < tag_count; ++t) {
        const auto tag = static_cast<MemoryTag>(t);
        const TagStats st = MemoryTracker::stats(tag);
        if (t > 0u) {
            json += ",\n";
        }
        json += "      ";
        append_json_escaped(json, memory_tag_cstr(tag));
        json += ": {\"live_bytes\": " + std::to_string(st.current_bytes) +
                ", \"peak_bytes\": " + std::to_string(st.peak_bytes) +
                ", \"total_allocs\": " + std::to_string(st.total_allocs) +
                ", \"total_frees\": " + std::to_string(st.total_frees) + "}";
    }
    json += "\n    }\n  },\n";

    json += "  \"process_rss_bytes\": " + std::to_string(rss_bytes) + ",\n";

    // Profiler summary
    json += "  \"profiler\": {\n";
    json += std::string("    \"enabled\": ") + (Profiler::is_enabled() ? "true" : "false");
    json += ",\n    \"total_frames_recorded\": " + std::to_string(prof_snap.total_frames_recorded);
    json += ",\n    \"total_cpu_events\": " + std::to_string(prof_snap.total_cpu_events);
    json += ",\n    \"total_gpu_spans\": " + std::to_string(prof_snap.total_gpu_spans);
    json += ",\n    \"avg_frame_ms\": " + format_double_clean(prof_snap.avg_frame_ms);
    json += ",\n    \"min_frame_ms\": " + format_double_clean(prof_snap.min_frame_ms);
    json += ",\n    \"max_frame_ms\": " + format_double_clean(prof_snap.max_frame_ms);
    json += ",\n    \"p95_frame_ms\": " + format_double_clean(prof_snap.p95_frame_ms);
    json += ",\n    \"cpu_zones\": [\n";
    const size_t max_zones = std::min<size_t>(prof_snap.cpu_zones.size(), 16u);
    for (size_t i = 0u; i < max_zones; ++i) {
        const ProfileZoneSummary& z = prof_snap.cpu_zones[i];
        if (i > 0u) {
            json += ",\n";
        }
        json += "      {\"name\": ";
        append_json_escaped(json, z.name);
        json += ", \"category\": ";
        append_json_escaped(json, z.category);
        json += ", \"call_count\": " + std::to_string(z.call_count);
        json += ", \"avg_inclusive_ms\": " + format_double_clean(z.avg_inclusive_ms);
        json += ", \"avg_exclusive_ms\": " + format_double_clean(z.avg_exclusive_ms);
        json += ", \"p95_ms\": " + format_double_clean(z.p95_ms) + "}";
    }
    json += "\n    ],\n    \"gpu_passes\": [\n";
    const size_t max_gpu = std::min<size_t>(prof_snap.gpu_passes.size(), 16u);
    for (size_t i = 0u; i < max_gpu; ++i) {
        const ProfileGpuPassSummary& gp = prof_snap.gpu_passes[i];
        if (i > 0u) {
            json += ",\n";
        }
        json += "      {\"name\": ";
        append_json_escaped(json, gp.name);
        json += ", \"call_count\": " + std::to_string(gp.call_count);
        json += ", \"avg_ms\": " + format_double_clean(gp.avg_ms);
        json += ", \"max_ms\": " + format_double_clean(gp.max_ms) + "}";
    }
    json += "\n    ]\n  },\n";

    // Recent logs
    json += "  \"recent_logs\": [\n";
    for (size_t i = 0u; i < logs.size(); ++i) {
        const LogRingEntry& le = logs[i];
        if (i > 0u) {
            json += ",\n";
        }
        json += "    {\"seq\": " + std::to_string(le.seq);
        json += ", \"timestamp_ms\": " + std::to_string(le.timestamp_ms);
        json += ", \"level\": ";
        append_json_escaped(json, log_level_cstr(le.level));
        json += ", \"category\": ";
        append_json_escaped(json, le.category);
        json += ", \"message\": ";
        append_json_escaped(json, le.message);
        json += "}";
    }
    json += "\n  ]\n}\n";

    // Atomic file write: parent dir -> <out_path>.tmp.<pid>.<seq> -> os_atomic_replace_file
    if (out_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating parent directory for snapshot '" + out_path.string() + "': " + ec.message()));
        }
    }

    const uint64_t seq = g_snapshot_seq.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
    std::filesystem::path tmp_path = out_path;
    tmp_path += ".tmp." + std::to_string(pid) + "." + std::to_string(seq);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed opening temporary snapshot file '" + tmp_path.string() + "'"));
        }
        ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed writing temporary snapshot file '" + tmp_path.string() + "'"));
        }
    }

    if (auto rep_st = os_atomic_replace_file(tmp_path, out_path); !rep_st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return std::unexpected(rep_st.error());
    }

    return DiagnosticSnapshotResult{
        .output_path = out_path,
        .pid = pid,
        .timestamp_unix_ms = ts_ms,
        .stack_frame_count = static_cast<uint32_t>(frames.size()),
        .log_entry_count = static_cast<uint32_t>(logs.size()),
        .total_live_bytes = total_live,
        .process_rss_bytes = rss_bytes,
        .profiler_included = prof_active,
    };
}

Status trigger_test_crash_signal(std::string_view signal_kind) {
    if (signal_kind == "abort" || signal_kind == "SIGABRT") {
        std::abort();
    }
    if (signal_kind == "segv" || signal_kind == "SIGSEGV") {
        // Trigger a genuine hardware access violation / page fault without C++ null-deref UB
        // by writing to an explicitly protected NOACCESS / PROT_NONE virtual page.
#if defined(_WIN32)
        void* guard_page = ::VirtualAlloc(nullptr, 4096u, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
        if (guard_page != nullptr) {
            volatile uint8_t* ptr = static_cast<volatile uint8_t*>(guard_page);
            *ptr = 0x5Au;
        }
        ::RaiseException(EXCEPTION_ACCESS_VIOLATION, EXCEPTION_NONCONTINUABLE, 0u, nullptr);
#elif defined(__APPLE__)
        // On Darwin/XNU, writing to an mmap(PROT_NONE) page delivers SIGBUS
        // (KERN_PROTECTION_FAILURE) rather than SIGSEGV. Raise SIGSEGV directly so
        // SA_SIGINFO | SA_ONSTACK SIGSEGV delivery is exercised consistently on macOS.
        (void)::raise(SIGSEGV);
#else
        void* guard_page = ::mmap(nullptr, 4096u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (guard_page != MAP_FAILED && guard_page != nullptr) {
            volatile uint8_t* ptr = static_cast<volatile uint8_t*>(guard_page);
            *ptr = 0x5Au;
        }
        (void)::raise(SIGSEGV);
#endif
        return std::unexpected(make_error(ErrorCode::Internal, "Test SEGV signal did not terminate process"));
    }
    return std::unexpected(make_error(
        ErrorCode::InvalidArgument,
        "Unsupported test crash signal '" + std::string(signal_kind) + "' (expected 'abort' or 'segv')"));
}

} // namespace stratum::core
