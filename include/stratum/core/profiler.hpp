#pragma once

#include "stratum/core/error.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::core {

struct ProfileEventRecord {
    std::string name;
    std::string category;
    uint32_t tid = 0;
    uint32_t depth = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    uint64_t self_ns = 0;
    uint64_t frame_index = 0;
};

struct ProfileGpuSpanRecord {
    std::string name;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    uint64_t frame_index = 0;
};

struct ProfileCounterRecord {
    std::string name;
    double value = 0.0;
    uint64_t timestamp_ns = 0;
    uint64_t frame_index = 0;
};

struct ProfileZoneSummary {
    std::string name;
    std::string category;
    uint64_t call_count = 0;
    double total_inclusive_ms = 0.0;
    double total_exclusive_ms = 0.0;
    double avg_inclusive_ms = 0.0;
    double avg_exclusive_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double p95_ms = 0.0;
};

struct ProfileGpuPassSummary {
    std::string name;
    uint64_t call_count = 0;
    double total_ms = 0.0;
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct ProfileFrameSummary {
    uint64_t frame_index = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    double frame_ms = 0.0;
    uint32_t cpu_event_count = 0;
    uint32_t gpu_span_count = 0;
    uint32_t counter_count = 0;
};

struct ProfilerSnapshot {
    uint64_t total_frames_recorded = 0;
    uint64_t total_cpu_events = 0;
    uint64_t total_gpu_spans = 0;
    uint64_t total_counters = 0;
    uint64_t dropped_events = 0;
    double avg_frame_ms = 0.0;
    double min_frame_ms = 0.0;
    double max_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    std::vector<ProfileFrameSummary> frames;
    std::vector<ProfileZoneSummary> cpu_zones;
    std::vector<ProfileGpuPassSummary> gpu_passes;
    std::vector<ProfileCounterRecord> latest_counters;
};

struct ProfilerRawFrame {
    uint64_t frame_index = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    std::vector<ProfileEventRecord> cpu_events;
    std::vector<ProfileGpuSpanRecord> gpu_spans;
    std::vector<ProfileCounterRecord> counters;
    std::unordered_map<uint32_t, std::string> thread_names;
};

// Lock-free per-thread ring-buffered hierarchical CPU & GPU profiler (0 SDL3/Vulkan deps).
// Hot-path push uses zero mutexes and zero heap allocations; when disabled, checking
// is_enabled() is a single relaxed atomic load.
class Profiler {
public:
    static constexpr uint32_t kMaxHistoryFrames = 120u;
    static constexpr uint32_t kThreadRingCapacity = 4096u; // Power of 2
    static constexpr uint32_t kMaxScopeDepth = 64u;
    static constexpr uint32_t kGpuTrackTid = 1000000u;

    static void set_enabled(bool enabled) noexcept;
    [[nodiscard]] static bool is_enabled() noexcept;

    static void set_thread_name(std::string_view name);
    [[nodiscard]] static uint32_t current_thread_id() noexcept;

    static void begin_frame();
    static void end_frame();

    static void record_counter(std::string_view name, double value);
    static void record_gpu_span(std::string_view name,
                                uint64_t start_ns,
                                uint64_t end_ns,
                                uint64_t frame_index = 0);

    // Resets history and releases all tracked per-thread rings & frame buffers (0 live bytes).
    static void clear() noexcept;

    // Disables profiling and frees all tracked allocations cleanly.
    static void shutdown() noexcept;

    [[nodiscard]] static uint64_t frame_count() noexcept;
    [[nodiscard]] static uint64_t dropped_event_count() noexcept;
    [[nodiscard]] static uint64_t now_ns() noexcept;

    [[nodiscard]] static ProfilerSnapshot snapshot(uint32_t max_frames = kMaxHistoryFrames);
    // Returns raw per-frame CPU events, GPU spans, counters, and thread names for flame-graph construction.
    // Pass frame_index == 0 to retrieve the most recent completed frame.
    [[nodiscard]] static ProfilerRawFrame snapshot_raw_frame(uint64_t frame_index = 0);
    [[nodiscard]] static std::string to_chrome_trace_json(uint32_t max_frames = kMaxHistoryFrames);
    [[nodiscard]] static Status export_chrome_trace_json(const std::filesystem::path& path,
                                                         uint32_t max_frames = kMaxHistoryFrames);

private:
    friend class ProfileScope;
    static uint32_t enter_scope(uint64_t& out_start_ns) noexcept;
    static void exit_scope(std::string_view name,
                           std::string_view category,
                           uint32_t depth,
                           uint64_t start_ns) noexcept;
};

class ProfileScope {
public:
    explicit ProfileScope(std::string_view name, std::string_view category = "cpu") noexcept
        : active_(Profiler::is_enabled()) {
        if (active_) {
            const size_t n = (name.size() < sizeof(name_) - 1u) ? name.size() : (sizeof(name_) - 1u);
            if (n > 0u) {
                std::memcpy(name_, name.data(), n);
            }
            name_[n] = '\0';
            const std::string_view cat = category.empty() ? std::string_view("cpu") : category;
            const size_t c = (cat.size() < sizeof(category_) - 1u) ? cat.size() : (sizeof(category_) - 1u);
            if (c > 0u) {
                std::memcpy(category_, cat.data(), c);
            }
            category_[c] = '\0';
            depth_ = Profiler::enter_scope(start_ns_);
        }
    }

    ~ProfileScope() noexcept {
        if (active_) {
            Profiler::exit_scope(name_, category_, depth_, start_ns_);
        }
    }

    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;
    ProfileScope(ProfileScope&&) = delete;
    ProfileScope& operator=(ProfileScope&&) = delete;

private:
    uint64_t start_ns_ = 0;
    uint32_t depth_ = 0;
    bool active_ = false;
    char name_[64];
    char category_[24];
};

} // namespace stratum::core

namespace stratum {
using core::ProfileCounterRecord;
using core::ProfileEventRecord;
using core::ProfileFrameSummary;
using core::ProfileGpuPassSummary;
using core::ProfileGpuSpanRecord;
using core::ProfileScope;
using core::Profiler;
using core::ProfilerRawFrame;
using core::ProfilerSnapshot;
using core::ProfileZoneSummary;
} // namespace stratum

#define STRATUM_PROFILE_JOIN_IMPL(a, b) a##b
#define STRATUM_PROFILE_JOIN(a, b) STRATUM_PROFILE_JOIN_IMPL(a, b)
#define STRATUM_PROFILE_CAT(name, cat) \
    const ::stratum::core::ProfileScope STRATUM_PROFILE_JOIN(_stratum_prof_scope_, __LINE__)(name, cat)
#define STRATUM_PROFILE_SCOPE(name) STRATUM_PROFILE_CAT(name, "cpu")
