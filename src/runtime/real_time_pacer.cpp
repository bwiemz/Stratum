#include "stratum/runtime/real_time_pacer.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <ratio>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

namespace stratum::runtime {

namespace {

constexpr size_t kFineBins = 1000u;   // 0.01 ms each, up to 10 ms
constexpr size_t kMediumBins = 900u;  // 0.1 ms each, up to 100 ms
constexpr size_t kCoarseBins = 900u;  // 1 ms each, up to 1000 ms

std::function<void(RealTimePacer::TimePoint)> make_system_sleep() {
#ifdef _WIN32
    // An ordinary sleep wakes up to 15.6 ms late on Windows, which is most of a frame
    const std::shared_ptr<void> timer(
        ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS),
        [](HANDLE h) { if (h != nullptr) (void)::CloseHandle(h); });
    if (timer) {
        return [timer](RealTimePacer::TimePoint until) {
            using Ticks = std::chrono::duration<LONGLONG, std::ratio<1, 10'000'000>>;
            const LONGLONG left = std::chrono::duration_cast<Ticks>(until - std::chrono::steady_clock::now()).count();
            if (left <= 0) return;
            LARGE_INTEGER due{};
            due.QuadPart = -left; // Negative means from now on
            if (::SetWaitableTimer(timer.get(), &due, 0, nullptr, nullptr, FALSE) == FALSE ||
                ::WaitForSingleObject(timer.get(), INFINITE) != WAIT_OBJECT_0) {
                std::this_thread::sleep_until(until);
            }
        };
    }
#endif
    return [](RealTimePacer::TimePoint until) { std::this_thread::sleep_until(until); };
}

} // namespace

void FrameTimeHistogram::add(double ms) noexcept {
    const double v = std::isfinite(ms) ? std::max(0.0, ms) : 1e9;
    size_t bin = kFineBins + kMediumBins + kCoarseBins;
    if (v < 10.0) {
        bin = static_cast<size_t>(v * 100.0);
    } else if (v < 100.0) {
        bin = kFineBins + static_cast<size_t>((v - 10.0) * 10.0);
    } else if (v < 1000.0) {
        bin = kFineBins + kMediumBins + static_cast<size_t>(v - 100.0);
    }
    ++bins_[std::min(bin, bins_.size() - 1u)];
    ++count_;
}

void FrameTimeHistogram::clear() noexcept {
    bins_.fill(0ULL);
    count_ = 0ULL;
}

double FrameTimeHistogram::percentile(double share) const noexcept {
    if (count_ == 0ULL) {
        return 0.0;
    }
    const double wanted = std::ceil(std::clamp(share, 0.0, 1.0) * static_cast<double>(count_));
    const uint64_t rank = std::max<uint64_t>(1ULL, static_cast<uint64_t>(wanted));
    uint64_t seen = 0ULL;
    for (size_t i = 0u; i < bins_.size(); ++i) {
        seen += bins_[i];
        if (seen < rank) {
            continue;
        }
        if (i < kFineBins) {
            return static_cast<double>(i + 1u) * 0.01;
        }
        if (i < kFineBins + kMediumBins) {
            return 10.0 + static_cast<double>(i - kFineBins + 1u) * 0.1;
        }
        return std::min(1000.0, 100.0 + static_cast<double>(i - kFineBins - kMediumBins + 1u));
    }
    return 1000.0;
}

RealTimePacer::RealTimePacer(const RealTimePacerConfig& config, TimeSource source)
    : config_(config), source_(std::move(source)) {
    if (!std::isfinite(config_.period_ms) || config_.period_ms <= 0.0) {
        config_.period_ms = RealTimePacerConfig{}.period_ms;
    }
    if (!source_.now) {
        source_.now = [] { return std::chrono::steady_clock::now(); };
    }
    if (!source_.sleep_until) {
        source_.sleep_until = make_system_sleep();
    }
}

double RealTimePacer::to_ms(std::chrono::steady_clock::duration d) noexcept {
    return std::chrono::duration<double, std::milli>(d).count();
}

std::chrono::steady_clock::duration RealTimePacer::from_ms(double ms) noexcept {
    return std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(ms));
}

void RealTimePacer::begin() {
    frame_start_ = source_.now();
    deadline_ = frame_start_ + from_ms(config_.period_ms);
    frame_excluded_ = {};
    reset_stats();
    stats_start_ = frame_start_;
}

void RealTimePacer::reset_stats() {
    stats_start_ = source_.now();
    total_excluded_ = {};
    counters_ = {};
    window_ = {};
    window_gpu_sum_ms_ = 0.0;
    window_gpu_frames_ = 0ULL;
    histogram_.clear();
}

void RealTimePacer::add_gpu_frame(double gpu_ms) noexcept {
    if (!std::isfinite(gpu_ms) || gpu_ms <= 0.0) {
        return;
    }
    ++counters_.gpu_frames;
    if (gpu_ms > config_.period_ms) {
        ++counters_.slow_gpu_frames;
    }
    counters_.longest_gpu_frame_ms = std::max(counters_.longest_gpu_frame_ms, gpu_ms);
    window_.max_gpu_ms = std::max(window_.max_gpu_ms, gpu_ms);
    window_gpu_sum_ms_ += gpu_ms;
    ++window_gpu_frames_;
}

void RealTimePacer::begin_excluded() {
    excluded_start_ = source_.now();
}

void RealTimePacer::end_excluded() {
    const auto spent = source_.now() - excluded_start_;
    deadline_ += spent;
    frame_excluded_ += spent;
    total_excluded_ += spent;
}

void RealTimePacer::end_frame() {
    const TimePoint now = source_.now();
    const double work_ms = to_ms(now - frame_start_ - frame_excluded_);
    const double behind_ms = to_ms(now - deadline_);

    histogram_.add(work_ms);
    ++counters_.frames;
    ++window_.frames;
    counters_.longest_frame_ms = std::max(counters_.longest_frame_ms, work_ms);
    window_.longest_frame_ms = std::max(window_.longest_frame_ms, work_ms);
    if (behind_ms > config_.late_tolerance_ms) {
        ++counters_.late_frames;
        ++window_.late_frames;
    }

    if (behind_ms > config_.max_catch_up_ms) {
        ++counters_.schedule_restarts;
        counters_.lost_ms += behind_ms;
        deadline_ = now;
    } else if (behind_ms < 0.0) {
        source_.sleep_until(deadline_);
        const double overslept_ms = to_ms(source_.now() - deadline_);
        counters_.longest_frame_ms = std::max(counters_.longest_frame_ms, overslept_ms);
        window_.longest_frame_ms = std::max(window_.longest_frame_ms, overslept_ms);
    }
    deadline_ += from_ms(config_.period_ms);
    frame_excluded_ = {};
    frame_start_ = source_.now();
}

RealTimeStats RealTimePacer::stats() const {
    RealTimeStats s = counters_;
    s.p50_frame_ms = histogram_.percentile(0.50);
    s.p95_frame_ms = histogram_.percentile(0.95);
    s.p99_frame_ms = histogram_.percentile(0.99);
    s.excluded_ms = to_ms(total_excluded_);
    s.elapsed_sec = (to_ms(source_.now() - stats_start_) - s.excluded_ms) / 1000.0;
    return s;
}

RealTimeWindow RealTimePacer::take_window() noexcept {
    if (window_gpu_frames_ > 0ULL) {
        window_.avg_gpu_ms = window_gpu_sum_ms_ / static_cast<double>(window_gpu_frames_);
    }
    window_gpu_sum_ms_ = 0.0;
    window_gpu_frames_ = 0ULL;
    return std::exchange(window_, RealTimeWindow{});
}

} // namespace stratum::runtime
