#include "stratum/core/log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace stratum {
namespace {

static_assert((kLogRingCapacity & (kLogRingCapacity - 1u)) == 0u,
              "kLogRingCapacity must be a power of 2");
constexpr uint64_t kLogRingMask = static_cast<uint64_t>(kLogRingCapacity - 1u);

struct LogRingSlot {
    // Sequence lock version for async-signal-safe crash snapshots:
    // even = quiescent/valid, odd = write in progress.
    std::atomic<uint64_t> version{0};
    uint64_t seq = 0;
    int64_t timestamp_ms = 0;
    uint8_t level = static_cast<uint8_t>(LogLevel::Info);
    char category[kLogCategoryCapacity]{};
    char message[kLogMessageCapacity]{};
};

// File-scope static storage (zero heap allocations on hot path, no __cxa_guard_acquire).
LogRingSlot g_log_ring[kLogRingCapacity];
std::atomic<uint64_t> g_log_write_seq{0};
std::atomic<uint64_t> g_log_epoch_floor{0};
std::mutex g_log_ring_mutex;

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

void copy_truncated(char* dst, size_t cap, std::string_view src) noexcept {
    if (cap == 0u) {
        return;
    }
    const size_t n = std::min(src.size(), cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

void push_log_ring(int64_t timestamp_ms,
                   LogLevel level,
                   std::string_view category,
                   std::string_view message) noexcept {
    std::scoped_lock ring_lock(g_log_ring_mutex);
    const uint64_t next_seq = g_log_write_seq.load(std::memory_order_relaxed) + 1ULL;
    LogRingSlot& slot = g_log_ring[(next_seq - 1ULL) & kLogRingMask];

    const uint64_t v = slot.version.load(std::memory_order_relaxed);
    slot.version.store(v + 1ULL, std::memory_order_release);
    std::atomic_signal_fence(std::memory_order_acq_rel);

    slot.seq = next_seq;
    slot.timestamp_ms = timestamp_ms;
    slot.level = static_cast<uint8_t>(level);
    copy_truncated(slot.category, kLogCategoryCapacity, category);
    copy_truncated(slot.message, kLogMessageCapacity, message);

    std::atomic_signal_fence(std::memory_order_release);
    slot.version.store(v + 2ULL, std::memory_order_release);
    g_log_write_seq.store(next_seq, std::memory_order_release);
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

    push_log_ring(static_cast<int64_t>(ms), level, category, message);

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

std::vector<LogRingEntry> recent_log_entries(size_t max_entries) {
    std::vector<LogRingEntry> out;
    if (max_entries == 0u) {
        return out;
    }

    std::scoped_lock ring_lock(g_log_ring_mutex);
    const uint64_t total = g_log_write_seq.load(std::memory_order_relaxed);
    const uint64_t floor_seq = g_log_epoch_floor.load(std::memory_order_relaxed);
    if (total <= floor_seq) {
        return out;
    }

    const uint64_t avail = std::min<uint64_t>(total - floor_seq, static_cast<uint64_t>(kLogRingCapacity));
    const size_t count = static_cast<size_t>(std::min<uint64_t>(avail, static_cast<uint64_t>(max_entries)));
    const uint64_t start_seq = total - static_cast<uint64_t>(count) + 1ULL;

    out.reserve(count);
    for (uint64_t s = start_seq; s <= total; ++s) {
        const LogRingSlot& slot = g_log_ring[(s - 1ULL) & kLogRingMask];
        LogRingEntry entry{};
        entry.seq = slot.seq;
        entry.timestamp_ms = slot.timestamp_ms;
        entry.level = static_cast<LogLevel>(slot.level);
        std::memcpy(entry.category, slot.category, kLogCategoryCapacity);
        entry.category[kLogCategoryCapacity - 1u] = '\0';
        std::memcpy(entry.message, slot.message, kLogMessageCapacity);
        entry.message[kLogMessageCapacity - 1u] = '\0';
        out.push_back(entry);
    }
    return out;
}

void clear_log_ring() noexcept {
    std::scoped_lock ring_lock(g_log_ring_mutex);
    const uint64_t total = g_log_write_seq.load(std::memory_order_relaxed);
    g_log_epoch_floor.store(total, std::memory_order_release);
}

uint64_t log_ring_total_written() noexcept {
    const uint64_t total = g_log_write_seq.load(std::memory_order_acquire);
    const uint64_t floor_seq = g_log_epoch_floor.load(std::memory_order_acquire);
    return (total > floor_seq) ? (total - floor_seq) : 0ULL;
}

size_t snapshot_log_ring_async_signal_safe(LogRingEntry* out_entries,
                                           size_t max_entries) noexcept {
    if (!out_entries || max_entries == 0u) {
        return 0u;
    }

    const uint64_t total = g_log_write_seq.load(std::memory_order_acquire);
    const uint64_t floor_seq = g_log_epoch_floor.load(std::memory_order_acquire);
    if (total <= floor_seq) {
        return 0u;
    }

    const uint64_t avail = std::min<uint64_t>(total - floor_seq, static_cast<uint64_t>(kLogRingCapacity));
    const size_t want = static_cast<size_t>(std::min<uint64_t>(avail, static_cast<uint64_t>(max_entries)));
    const uint64_t start_seq = total - static_cast<uint64_t>(want) + 1ULL;

    size_t copied = 0u;
    for (uint64_t s = start_seq; s <= total && copied < max_entries; ++s) {
        const LogRingSlot& slot = g_log_ring[(s - 1ULL) & kLogRingMask];
        const uint64_t v1 = slot.version.load(std::memory_order_acquire);
        if (v1 == 0ULL || (v1 & 1ULL) != 0ULL) {
            continue;
        }
        std::atomic_signal_fence(std::memory_order_acquire);

        LogRingEntry tmp{};
        tmp.seq = slot.seq;
        tmp.timestamp_ms = slot.timestamp_ms;
        tmp.level = static_cast<LogLevel>(slot.level);
        std::memcpy(tmp.category, slot.category, kLogCategoryCapacity);
        tmp.category[kLogCategoryCapacity - 1u] = '\0';
        std::memcpy(tmp.message, slot.message, kLogMessageCapacity);
        tmp.message[kLogMessageCapacity - 1u] = '\0';

        std::atomic_signal_fence(std::memory_order_acquire);
        const uint64_t v2 = slot.version.load(std::memory_order_acquire);
        if (v1 == v2 && tmp.seq == s) {
            out_entries[copied++] = tmp;
        }
    }
    return copied;
}

} // namespace stratum
