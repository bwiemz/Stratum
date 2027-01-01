#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace stratum::runtime {

// Frame durations in a fixed amount of memory, for runs of any length. Steps are 0.01 ms up to 10 ms, 0.1 ms up to
// 100 ms and 1 ms up to 1 s; longer frames count as 1 s.
class FrameTimeHistogram {
public:
    void add(double ms) noexcept;
    void clear() noexcept;
    [[nodiscard]] uint64_t count() const noexcept { return count_; }
    // Upper edge of the step that holds the given share of all frames, 0 without frames
    [[nodiscard]] double percentile(double share) const noexcept;

private:
    std::array<uint64_t, 2801> bins_{};
    uint64_t count_ = 0ULL;
};

struct RealTimePacerConfig {
    double period_ms = 1000.0 / 60.0;
    double late_tolerance_ms = 0.5;  // A frame is late when it ends this long after its deadline
    double max_catch_up_ms = 250.0;  // Further behind than this, the schedule restarts instead of catching up
};

struct RealTimeStats {
    uint64_t frames = 0ULL;
    uint64_t late_frames = 0ULL;
    uint64_t schedule_restarts = 0ULL;
    double lost_ms = 0.0;      // Time given up by schedule restarts
    double longest_frame_ms = 0.0; // Or the longest oversleep: a freeze can also hit while waiting for the deadline
    double p50_frame_ms = 0.0; // Time spent working, without the sleep until the deadline
    double p95_frame_ms = 0.0;
    double p99_frame_ms = 0.0;
    double elapsed_sec = 0.0;  // Wall time without excluded time
    double excluded_ms = 0.0;

    // The GPU works in parallel, so a single slow picture makes no frame above late; it still reaches the screen late
    uint64_t gpu_frames = 0ULL;
    uint64_t slow_gpu_frames = 0ULL; // Took the GPU longer than one period
    double longest_gpu_frame_ms = 0.0;

    bool operator==(const RealTimeStats&) const = default;
};

struct RealTimeWindow {
    uint64_t frames = 0ULL;
    uint64_t late_frames = 0ULL;
    double longest_frame_ms = 0.0;
    double avg_gpu_ms = 0.0;
    double max_gpu_ms = 0.0;
};

// Runs a loop at a fixed rate in wall-clock time and records what a player would notice: frames that miss their
// deadline, freezes, and time the game falls behind. Deadlines are absolute, so rounding and late wake-ups do not add up.
class RealTimePacer {
public:
    using TimePoint = std::chrono::steady_clock::time_point;
    struct TimeSource {
        std::function<TimePoint()> now;
        std::function<void(TimePoint)> sleep_until;
    };

    // Without a time source the pacer uses the system's steady clock
    explicit RealTimePacer(const RealTimePacerConfig& config = {}, TimeSource source = {});

    // Starts the schedule: the first frame begins now
    void begin();

    // Ends the current frame, then sleeps until its deadline
    void end_frame();

    // Records the GPU time of one picture; 0 or less means that it is not known
    void add_gpu_frame(double gpu_ms) noexcept;

    // Time spent between these calls belongs to the measurement, not to the game: it delays the schedule and is
    // not part of any frame.
    void begin_excluded();
    void end_excluded();

    // Forgets what was counted so far, such as a warm-up, and keeps the schedule
    void reset_stats();

    [[nodiscard]] RealTimeStats stats() const;

    // Counts since the previous call, for periodic samples
    [[nodiscard]] RealTimeWindow take_window() noexcept;

private:
    [[nodiscard]] static double to_ms(std::chrono::steady_clock::duration d) noexcept;
    [[nodiscard]] static std::chrono::steady_clock::duration from_ms(double ms) noexcept;

    RealTimePacerConfig config_{};
    TimeSource source_{};
    TimePoint stats_start_{};
    TimePoint frame_start_{};
    TimePoint deadline_{};
    TimePoint excluded_start_{};
    std::chrono::steady_clock::duration frame_excluded_{};
    std::chrono::steady_clock::duration total_excluded_{};
    FrameTimeHistogram histogram_{};
    RealTimeStats counters_{};
    RealTimeWindow window_{};
    double window_gpu_sum_ms_ = 0.0;
    uint64_t window_gpu_frames_ = 0ULL;
};

} // namespace stratum::runtime
