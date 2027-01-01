#include "stratum/core/cpp_heap.hpp"
#include "stratum/runtime/real_time_pacer.hpp"
#include "stratum/test/test_harness.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {

using stratum::runtime::FrameTimeHistogram;
using stratum::runtime::RealTimePacer;
using stratum::runtime::RealTimePacerConfig;
using stratum::runtime::RealTimeStats;
using stratum::runtime::RealTimeWindow;

// Linux only, and sanitizers bring their own operator new
#if !defined(__linux__) || defined(__ANDROID__) || defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool kCppHeapCounted = false;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
constexpr bool kCppHeapCounted = false;
#else
constexpr bool kCppHeapCounted = true;
#endif
#else
constexpr bool kCppHeapCounted = true;
#endif

// A clock that only moves when the test or the pacer's sleep moves it
struct FakeClock {
    RealTimePacer::TimePoint t{std::chrono::seconds(1000)};
    uint64_t sleeps = 0ULL;

    void advance_ms(double ms) {
        t += std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(ms));
    }
    [[nodiscard]] RealTimePacer::TimeSource source() {
        return {.now = [this] { return t; },
                .sleep_until = [this](RealTimePacer::TimePoint until) {
                    ++sleeps;
                    if (until > t) t = until;
                }};
    }
};

constexpr RealTimePacerConfig k100Hz{.period_ms = 10.0, .late_tolerance_ms = 0.5, .max_catch_up_ms = 250.0};

} // namespace

STRATUM_TEST(pacer_holds_the_rate_and_counts_no_late_frames) {
    FakeClock clock;
    RealTimePacer pacer(k100Hz, clock.source());
    const auto start = clock.t;
    pacer.begin();
    for (int i = 0; i < 500; ++i) {
        clock.advance_ms(3.0);
        pacer.end_frame();
    }
    const RealTimeStats s = pacer.stats();
    STRATUM_EXPECT_EQ(s.frames, 500ULL);
    STRATUM_EXPECT_EQ(s.late_frames, 0ULL);
    STRATUM_EXPECT_EQ(s.schedule_restarts, 0ULL);
    STRATUM_EXPECT_EQ(clock.sleeps, 500ULL);
    STRATUM_EXPECT_NEAR(s.elapsed_sec, 5.0, 1e-6);
    STRATUM_EXPECT_NEAR(std::chrono::duration<double>(clock.t - start).count(), 5.0, 1e-6);
    STRATUM_EXPECT_NEAR(s.longest_frame_ms, 3.0, 1e-6);
    STRATUM_EXPECT_NEAR(s.p50_frame_ms, 3.0, 0.011);
    STRATUM_EXPECT_NEAR(s.p99_frame_ms, 3.0, 0.011);
}

STRATUM_TEST(pacer_counts_every_missed_deadline_and_catches_up) {
    FakeClock clock;
    RealTimePacer pacer(k100Hz, clock.source());
    const auto start = clock.t;
    pacer.begin();
    for (int i = 0; i < 100; ++i) {
        clock.advance_ms(i == 20 ? 35.0 : 2.0); // One freeze of 35 ms: 25 ms behind, then 17, 9 and 1 ms
        pacer.end_frame();
    }
    const RealTimeStats s = pacer.stats();
    STRATUM_EXPECT_EQ(s.late_frames, 4ULL);
    STRATUM_EXPECT_EQ(s.schedule_restarts, 0ULL);
    STRATUM_EXPECT_NEAR(s.longest_frame_ms, 35.0, 1e-6);
    // The schedule is absolute, so the run still ends on time
    STRATUM_EXPECT_NEAR(std::chrono::duration<double>(clock.t - start).count(), 1.0, 1e-6);
}

STRATUM_TEST(pacer_gives_up_time_instead_of_racing_after_a_long_freeze) {
    FakeClock clock;
    RealTimePacer pacer(k100Hz, clock.source());
    pacer.begin();
    for (int i = 0; i < 50; ++i) {
        clock.advance_ms(i == 10 ? 2000.0 : 1.0);
        pacer.end_frame();
    }
    const RealTimeStats s = pacer.stats();
    STRATUM_EXPECT_EQ(s.schedule_restarts, 1ULL);
    STRATUM_EXPECT_EQ(s.late_frames, 1ULL);
    STRATUM_EXPECT_NEAR(s.lost_ms, 1990.0, 1e-6);
    STRATUM_EXPECT_NEAR(s.longest_frame_ms, 2000.0, 1e-6);
}

STRATUM_TEST(pacer_sees_a_freeze_that_hits_while_it_waits) {
    FakeClock clock;
    auto source = clock.source();
    source.sleep_until = [&clock](RealTimePacer::TimePoint until) {
        ++clock.sleeps;
        clock.t = until + std::chrono::milliseconds(clock.sleeps == 50ULL ? 2000 : 0);
    };
    RealTimePacer pacer(k100Hz, std::move(source));
    pacer.begin();
    for (int i = 0; i < 100; ++i) {
        clock.advance_ms(3.0);
        pacer.end_frame();
    }
    const RealTimeStats s = pacer.stats();
    STRATUM_EXPECT_NEAR(s.longest_frame_ms, 2000.0, 1e-6);
    STRATUM_EXPECT_NEAR(pacer.take_window().longest_frame_ms, 2000.0, 1e-6);
    STRATUM_EXPECT_EQ(s.late_frames, 1ULL);
    STRATUM_EXPECT_EQ(s.schedule_restarts, 1ULL);
}

STRATUM_TEST(pacer_leaves_excluded_time_out_of_frames_and_schedule) {
    FakeClock clock;
    RealTimePacer pacer(k100Hz, clock.source());
    pacer.begin();
    for (int i = 0; i < 100; ++i) {
        clock.advance_ms(4.0);
        if (i % 25 == 24) {
            pacer.begin_excluded();
            clock.advance_ms(60.0);
            pacer.end_excluded();
        }
        pacer.end_frame();
    }
    const RealTimeStats s = pacer.stats();
    STRATUM_EXPECT_EQ(s.late_frames, 0ULL);
    STRATUM_EXPECT_NEAR(s.longest_frame_ms, 4.0, 1e-6);
    STRATUM_EXPECT_NEAR(s.excluded_ms, 240.0, 1e-6);
    STRATUM_EXPECT_NEAR(s.elapsed_sec, 1.0, 1e-6);
}

STRATUM_TEST(pacer_reset_forgets_the_warm_up_and_windows_add_up) {
    FakeClock clock;
    RealTimePacer pacer(k100Hz, clock.source());
    pacer.begin();
    for (int i = 0; i < 10; ++i) {
        clock.advance_ms(80.0);
        pacer.end_frame();
    }
    STRATUM_EXPECT_TRUE(pacer.stats().late_frames > 0ULL);
    clock.advance_ms(400.0); // Forces a fresh schedule
    pacer.end_frame();
    pacer.reset_stats();
    STRATUM_EXPECT_EQ(pacer.stats().frames, 0ULL);

    uint64_t late = 0ULL;
    uint64_t frames = 0ULL;
    for (int i = 1; i <= 60; ++i) {
        clock.advance_ms(i == 30 ? 11.0 : 5.0); // 1 ms too long
        pacer.end_frame();
        if (i % 20 == 0) {
            const RealTimeWindow w = pacer.take_window();
            frames += w.frames;
            late += w.late_frames;
            STRATUM_EXPECT_NEAR(w.longest_frame_ms, i == 40 ? 11.0 : 5.0, 1e-6);
        }
    }
    STRATUM_EXPECT_EQ(frames, 60ULL);
    STRATUM_EXPECT_EQ(late, 1ULL);
    STRATUM_EXPECT_EQ(pacer.stats().late_frames, 1ULL);
}

STRATUM_TEST(pacer_counts_pictures_that_take_the_gpu_too_long) {
    FakeClock clock;
    RealTimePacer pacer(k100Hz, clock.source());
    pacer.begin();
    const double gpu_ms[] = {4.0, 6.0, 0.0, 25.0, 10.0}; // 0 is a picture without a measurement
    for (const double ms : gpu_ms) {
        clock.advance_ms(1.0);
        pacer.add_gpu_frame(ms);
        pacer.end_frame();
    }
    const RealTimeStats s = pacer.stats();
    STRATUM_EXPECT_EQ(s.late_frames, 0ULL);
    STRATUM_EXPECT_EQ(s.gpu_frames, 4ULL);
    STRATUM_EXPECT_EQ(s.slow_gpu_frames, 1ULL);
    STRATUM_EXPECT_NEAR(s.longest_gpu_frame_ms, 25.0, 1e-9);
    RealTimeWindow w = pacer.take_window();
    STRATUM_EXPECT_NEAR(w.avg_gpu_ms, 11.25, 1e-9);
    STRATUM_EXPECT_NEAR(w.max_gpu_ms, 25.0, 1e-9);
    pacer.add_gpu_frame(2.0);
    w = pacer.take_window();
    STRATUM_EXPECT_NEAR(w.avg_gpu_ms, 2.0, 1e-9);
    STRATUM_EXPECT_NEAR(w.max_gpu_ms, 2.0, 1e-9);
    pacer.reset_stats();
    STRATUM_EXPECT_EQ(pacer.stats().gpu_frames, 0ULL);
}

STRATUM_TEST(frame_time_histogram_percentiles_cover_all_ranges) {
    FrameTimeHistogram h;
    STRATUM_EXPECT_NEAR(h.percentile(0.99), 0.0, 1e-12);
    for (int i = 0; i < 90; ++i) h.add(2.004);
    for (int i = 0; i < 8; ++i) h.add(33.33);
    h.add(250.5);
    h.add(5000.0);
    STRATUM_EXPECT_EQ(h.count(), 100ULL);
    STRATUM_EXPECT_NEAR(h.percentile(0.50), 2.01, 1e-9);
    STRATUM_EXPECT_NEAR(h.percentile(0.95), 33.4, 1e-9);
    STRATUM_EXPECT_NEAR(h.percentile(0.99), 251.0, 1e-9);
    STRATUM_EXPECT_NEAR(h.percentile(1.0), 1000.0, 1e-9);
    h.clear();
    STRATUM_EXPECT_EQ(h.count(), 0ULL);
}

STRATUM_TEST(pacer_keeps_wall_clock_time_on_the_real_clock) {
    // A busy machine can wake the thread late, so only the total is checked: the run must not finish early, and the
    // absolute schedule must not let small delays add up.
    RealTimePacer pacer(RealTimePacerConfig{.period_ms = 5.0, .late_tolerance_ms = 0.5, .max_catch_up_ms = 250.0});
    const auto t0 = std::chrono::steady_clock::now();
    pacer.begin();
    for (int i = 0; i < 100; ++i) pacer.end_frame();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    STRATUM_EXPECT_TRUE(sec >= 0.499);
    STRATUM_EXPECT_TRUE(sec < 5.0);
    STRATUM_EXPECT_EQ(pacer.stats().frames, 100ULL);
}

STRATUM_TEST(cpp_heap_counter_follows_allocations_from_every_thread) {
    const auto before = stratum::core::query_cpp_heap_bytes();
    // Without the count a stability run quietly goes back to judging the whole process, so it must not get lost
    STRATUM_EXPECT_EQ(before.has_value(), kCppHeapCounted);
    if (!before) {
        return;
    }
    constexpr size_t kBlock = 1024u * 1024u;
    std::vector<std::unique_ptr<std::byte[]>> blocks(8u);
    {
        std::vector<std::thread> threads;
        for (size_t i = 0u; i < blocks.size(); ++i) {
            threads.emplace_back([&blocks, i] { blocks[i] = std::make_unique<std::byte[]>(kBlock); });
        }
        for (std::thread& t : threads) t.join();
    }
    const auto held = stratum::core::query_cpp_heap_bytes();
    STRATUM_EXPECT_TRUE(held.has_value() && *held >= *before + 8u * kBlock);
    STRATUM_EXPECT_TRUE(held.has_value() && *held < *before + 9u * kBlock);

    struct alignas(64) Wide { std::byte data[kBlock]; };
    auto wide = std::make_unique<Wide>();
    // A compiler may leave out an allocation that nobody can see, and Clang does
    std::byte* volatile seen = wide->data;
    STRATUM_EXPECT_TRUE(seen != nullptr);
    const auto with_wide = stratum::core::query_cpp_heap_bytes();
    STRATUM_EXPECT_TRUE(with_wide.has_value() && held.has_value() && *with_wide >= *held + kBlock);
    wide.reset();

    // Freed on another thread than the one that allocated
    for (auto& b : blocks) b.reset();
    const auto after = stratum::core::query_cpp_heap_bytes();
    STRATUM_EXPECT_TRUE(after.has_value() && *after < *before + kBlock / 4u);
}

int main() {
    return stratum::run_all_tests();
}
