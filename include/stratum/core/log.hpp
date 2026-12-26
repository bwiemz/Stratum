#pragma once

#include <cstdint>
#include <format>
#include <string_view>

namespace stratum {

enum class LogLevel : uint8_t {
    Trace = 0,
    Info = 1,
    Warn = 2,
    Error = 3
};

void set_log_level(LogLevel level) noexcept;
[[nodiscard]] LogLevel get_log_level() noexcept;

// Forces all log levels (including Trace/Info) to stderr so stdout remains clean
// for machine protocols such as stdio JSON-RPC 2.0 (stratum mcp).
void set_log_stderr_only(bool enabled) noexcept;
[[nodiscard]] bool is_log_stderr_only() noexcept;

void log_message(LogLevel level, std::string_view category, std::string_view message);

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
using stratum::get_log_level;
using stratum::is_log_stderr_only;
using stratum::log_error;
using stratum::log_info;
using stratum::log_message;
using stratum::log_trace;
using stratum::log_warn;
using stratum::set_log_level;
using stratum::set_log_stderr_only;
} // namespace stratum::core
