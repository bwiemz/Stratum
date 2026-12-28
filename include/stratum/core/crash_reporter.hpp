#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/log.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace stratum::core {

struct CrashReporterConfig {
    // Directory where fatal `crash_<timestamp>_<pid>.stcrash.json` reports are written.
    // Empty defaults to STRATUM_CRASH_DIR environment variable, or core::os_temp_dir().
    std::filesystem::path crash_dir;
    std::string engine_version;
    std::string build_config;
    bool install_signal_handlers = true;
    bool install_terminate_handler = true;
    // Automatically disabled under ASan/TSan so sanitizer fatal diagnostics are never hijacked.
    bool force_install_under_sanitizer = false;
    uint32_t max_recent_logs = static_cast<uint32_t>(kLogRingCapacity);
};

struct CrashContext {
    std::string scene_path;
    uint64_t fixed_tick = 0;
    uint64_t frame_index = 0;
    std::string backend;
    std::string last_mcp_tool;
    std::string last_action;
    std::string build_config;
    std::string engine_version;
};

enum class CrashBreadcrumbField : uint8_t {
    ScenePath = 0,
    Backend,
    LastMcpTool,
    LastAction,
    BuildConfig,
    EngineVersion
};

struct DiagnosticSnapshotResult {
    std::filesystem::path output_path;
    uint64_t pid = 0;
    uint64_t timestamp_unix_ms = 0;
    uint32_t stack_frame_count = 0;
    uint32_t log_entry_count = 0;
    uint64_t total_live_bytes = 0;
    uint64_t process_rss_bytes = 0;
    bool profiler_included = false;
};

[[nodiscard]] constexpr bool is_compiled_with_sanitizer() noexcept {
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

[[nodiscard]] std::string_view default_engine_version() noexcept;
[[nodiscard]] std::string_view default_build_config() noexcept;

// Installs fatal crash reporting (POSIX sigaction + static sigaltstack + std::terminate,
// or Win32 SetUnhandledExceptionFilter + SIGABRT handler). Safe to call repeatedly.
// Uses purely static storage -> zero MemoryTracker live bytes.
[[nodiscard]] Status install_crash_reporter(const CrashReporterConfig& config = {});

// Restores prior signal/SEH/terminate handlers cleanly.
void shutdown_crash_reporter() noexcept;

[[nodiscard]] bool is_crash_reporter_installed() noexcept;
[[nodiscard]] bool are_fatal_handlers_active() noexcept;
[[nodiscard]] std::filesystem::path crash_reporter_dir();

// Thread-safe & async-signal-readable breadcrumb setters.
void set_crash_breadcrumb(CrashBreadcrumbField field, std::string_view value) noexcept;
void set_crash_breadcrumb_tick(uint64_t fixed_tick) noexcept;
void set_crash_breadcrumb_frame(uint64_t frame_index) noexcept;
void set_crash_context(const CrashContext& ctx) noexcept;
void clear_crash_breadcrumbs() noexcept;
[[nodiscard]] CrashContext get_crash_breadcrumbs();

// Captures a non-fatal atomic `.stcrash.json` diagnostic snapshot (via .tmp.<pid>.<seq> +
// core::os_atomic_replace_file) with symbolized stack frames, breadcrumbs, MemoryTracker
// per-tag stats, process RSS, recent log ring entries, and active Profiler summary.
// Always safe under ASan/TSan and never terminates the process.
[[nodiscard]] Result<DiagnosticSnapshotResult> capture_diagnostic_snapshot(
    const std::filesystem::path& out_path,
    std::string_view reason = "diagnostic_snapshot");

// Triggers a controlled fatal signal for CLI/test verification ("abort" or "segv").
// Returns InvalidArgument if `signal_kind` is unrecognized.
[[nodiscard]] Status trigger_test_crash_signal(std::string_view signal_kind);

class ScopedCrashReporter {
public:
    explicit ScopedCrashReporter(const CrashReporterConfig& cfg = {}) {
        installed_ = install_crash_reporter(cfg).has_value();
    }
    ~ScopedCrashReporter() noexcept {
        if (installed_) {
            shutdown_crash_reporter();
        }
    }

    ScopedCrashReporter(const ScopedCrashReporter&) = delete;
    ScopedCrashReporter& operator=(const ScopedCrashReporter&) = delete;

    [[nodiscard]] bool installed() const noexcept { return installed_; }

private:
    bool installed_ = false;
};

} // namespace stratum::core
