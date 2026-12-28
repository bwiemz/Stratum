#pragma once

#include <cstddef>
#include <cstdint>
#include <format>
#include <string_view>
#include <vector>

namespace stratum {

enum class LogLevel : uint8_t {
    Trace = 0,
    Info = 1,
    Warn = 2,
    Error = 3
};

inline constexpr size_t kLogRingCapacity = 256u;
inline constexpr size_t kLogCategoryCapacity = 32u;
inline constexpr size_t kLogMessageCapacity = 256u;

struct LogRingEntry {
    uint64_t seq = 0;
    int64_t timestamp_ms = 0;
    LogLevel level = LogLevel::Info;
    char category[kLogCategoryCapacity]{};
    char message[kLogMessageCapacity]{};
};

[[nodiscard]] constexpr std::string_view log_level_name(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
    }
    return "UNKNOWN";
}

void set_log_level(LogLevel level) noexcept;
[[nodiscard]] LogLevel get_log_level() noexcept;

// Forces all log levels (including Trace/Info) to stderr so stdout remains clean
// for machine protocols such as stdio JSON-RPC 2.0 (stratum mcp) or CLI --json.
void set_log_stderr_only(bool enabled) noexcept;
[[nodiscard]] bool is_log_stderr_only() noexcept;

void log_message(LogLevel level, std::string_view category, std::string_view message);

// Returns up to `max_entries` most recent log entries in chronological order (oldest -> newest).
// Thread-safe and TSan-clean.
[[nodiscard]] std::vector<LogRingEntry> recent_log_entries(size_t max_entries = kLogRingCapacity);

// Clears the in-memory log ring buffer logically (thread-safe).
void clear_log_ring() noexcept;

// Total entries written to the in-memory log ring buffer since startup or last clear.
[[nodiscard]] uint64_t log_ring_total_written() noexcept;

// Async-signal-safe snapshot of recent log entries into a caller-provided static buffer.
// Acquires NO mutexes and performs NO heap allocations. Returns the number of entries copied
// in chronological order (oldest -> newest). Intended for fatal crash signal handlers.
[[nodiscard]] size_t snapshot_log_ring_async_signal_safe(LogRingEntry* out_entries,
                                                         size_t max_entries) noexcept;

template <typename... Args>
inline void log_trace(std::string_view category, std::format_string<Args...> fmt, Args&&... args) {
    if (static_cast<uint8_t>(get_log_level()) <= static_cast<uint8_t>(LogLevel::Trace)) {
        log_message(LogLevel::Trace, category, std::format(fmt, std::forward<Args>(args)...));
    }
}

template <typename... Args>
inline void log_info(std::string_view category, std::format_string<Args...> fmt, Args&&... args) {
    if (static_cast<uint8_t>(get_log_level()) <= static_cast<uint8_t>(LogLevel::Info)) {
        log_message(LogLevel::Info, category, std::format(fmt, std::forward<Args>(args)...));
    }
}

template <typename... Args>
inline void log_warn(std::string_view category, std::format_string<Args...> fmt, Args&&... args) {
    if (static_cast<uint8_t>(get_log_level()) <= static_cast<uint8_t>(LogLevel::Warn)) {
        log_message(LogLevel::Warn, category, std::format(fmt, std::forward<Args>(args)...));
    }
}

template <typename... Args>
inline void log_error(std::string_view category, std::format_string<Args...> fmt, Args&&... args) {
    if (static_cast<uint8_t>(get_log_level()) <= static_cast<uint8_t>(LogLevel::Error)) {
        log_message(LogLevel::Error, category, std::format(fmt, std::forward<Args>(args)...));
    }
}

} // namespace stratum

namespace stratum::core {
using stratum::LogLevel;
using stratum::LogRingEntry;
using stratum::clear_log_ring;
using stratum::get_log_level;
using stratum::is_log_stderr_only;
using stratum::kLogCategoryCapacity;
using stratum::kLogMessageCapacity;
using stratum::kLogRingCapacity;
using stratum::log_error;
using stratum::log_info;
using stratum::log_level_name;
using stratum::log_message;
using stratum::log_ring_total_written;
using stratum::log_trace;
using stratum::log_warn;
using stratum::recent_log_entries;
using stratum::set_log_level;
using stratum::set_log_stderr_only;
using stratum::snapshot_log_ring_async_signal_safe;
} // namespace stratum::core
