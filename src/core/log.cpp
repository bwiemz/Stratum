#include "stratum/core/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>

namespace stratum {
namespace {

std::atomic<uint8_t> g_min_level{static_cast<uint8_t>(LogLevel::Info)};
std::atomic<bool> g_stderr_only{false};
std::mutex g_log_mutex;

const char* level_label(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Error: return "ERROR";
    }
    return "UNKWN";
}

} // namespace

void set_log_level(LogLevel level) noexcept {
    g_min_level.store(static_cast<uint8_t>(level), std::memory_order_relaxed);
}

LogLevel get_log_level() noexcept {
    return static_cast<LogLevel>(g_min_level.load(std::memory_order_relaxed));
}

void set_log_stderr_only(bool enabled) noexcept {
    g_stderr_only.store(enabled, std::memory_order_relaxed);
}

bool is_log_stderr_only() noexcept {
    return g_stderr_only.load(std::memory_order_relaxed);
}

void log_message(LogLevel level, std::string_view category, std::string_view message) {
    if (static_cast<uint8_t>(level) < g_min_level.load(std::memory_order_relaxed)) {
        return;
    }

    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();

    std::scoped_lock lock(g_log_mutex);
    const bool force_stderr = g_stderr_only.load(std::memory_order_relaxed);
    FILE* out = (force_stderr || level == LogLevel::Error || level == LogLevel::Warn) ? stderr : stdout;
    std::fprintf(out, "[%lld.%03lld] [%s] [%.*s] %.*s\n",
                 static_cast<long long>(ms / 1000),
                 static_cast<long long>(ms % 1000),
                 level_label(level),
                 static_cast<int>(category.size()), category.data(),
                 static_cast<int>(message.size()), message.data());
    if (force_stderr) {
        std::fflush(out);
    }
}

} // namespace stratum
