#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace stratum;

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
        path = core::os_temp_dir() /
               ("stratum_profiler_test_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void busy_wait_us(uint64_t microseconds) {
    const auto target = std::chrono::steady_clock::now() + std::chrono::microseconds(microseconds);
    while (std::chrono::steady_clock::now() < target) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
}

// Strict self-contained JSON syntax validator (so test_profiler stays 100% pure stratum_core,
// zero SDL3/Vulkan/scene dependencies!).
class StrictJsonValidator {
public:
    explicit StrictJsonValidator(std::string_view s) : src_(s) {}

    bool validate() {
        skip_ws();
        if (!parse_value()) return false;
        skip_ws();
        return pos_ == src_.size();
    }

private:
    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) return false;
        const char c = src_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == 't') return consume_lit("true");
        if (c == 'f') return consume_lit("false");
        if (c == 'n') return consume_lit("null");
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return false;
    }

    bool consume_lit(std::string_view lit) {
        if (src_.substr(pos_, lit.size()) != lit) return false;
        pos_ += lit.size();
        return true;
    }

    bool parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) return false; // unescaped control char
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                const char esc = src_[pos_++];
                if (esc == 'u') {
                    if (pos_ + 4u > src_.size()) return false;
                    for (int k = 0; k < 4; ++k) {
                        const char h = src_[pos_++];
                        const bool hex = (h >= '0' && h <= '9') ||
                                         (h >= 'a' && h <= 'f') ||
                                         (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                } else if (esc != '"' && esc != '\\' && esc != '/' && esc != 'b' &&
                           esc != 'f' && esc != 'n' && esc != 'r' && esc != 't') {
                    return false;
                }
            }
        }
        return false;
    }

    bool parse_number() {
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        return true;
    }

    bool parse_array() {
        ++pos_; // '['
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            if (!parse_value()) return false;
            skip_ws();
            if (pos_ >= src_.size()) return false;
            if (src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool parse_object() {
        ++pos_; // '{'
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            if (!parse_string()) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') return false;
            ++pos_;
            if (!parse_value()) return false;
            skip_ws();
            if (pos_ >= src_.size()) return false;
            if (src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    std::string_view src_;
    size_t pos_ = 0;
};

} // namespace

STRATUM_TEST(disabled_fast_path_and_zero_leak_clear) {
    core::Profiler::shutdown();
    STRATUM_EXPECT_FALSE(core::Profiler::is_enabled());
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);

    // Scopes, frames & counters while disabled must allocate zero bytes and record zero events
    for (int i = 0; i < 100; ++i) {
        core::Profiler::begin_frame();
        {
            STRATUM_PROFILE_SCOPE("DisabledWork");
            core::Profiler::record_counter("disabled_counter", static_cast<double>(i));
            core::Profiler::record_gpu_span("DisabledGpu", 100ULL, 200ULL, 1ULL);
        }
        core::Profiler::end_frame();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    STRATUM_EXPECT_EQ(core::Profiler::frame_count(), 0ULL);
    STRATUM_EXPECT_EQ(core::Profiler::snapshot().total_cpu_events, 0ULL);
    STRATUM_EXPECT_EQ(core::Profiler::snapshot(0u).frames.size(), 0ULL);

    // Enable, record, then clear -> MemoryTracker::total_live_bytes() MUST drop to 0
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("MainTestThread");
    core::Profiler::begin_frame();
    {
        STRATUM_PROFILE_CAT("ActiveWork", "core");
        core::Profiler::record_counter("items", 42.0);
        core::Profiler::record_gpu_span("PBR", 1000ULL, 2500ULL, 1ULL);
    }
    core::Profiler::end_frame();
    STRATUM_EXPECT_TRUE(MemoryTracker::total_live_bytes() > 0ULL);
    STRATUM_EXPECT_EQ(core::Profiler::snapshot().total_cpu_events, 1ULL);
    STRATUM_EXPECT_EQ(core::Profiler::snapshot().total_gpu_spans, 1ULL);

    core::Profiler::clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    STRATUM_EXPECT_EQ(core::Profiler::frame_count(), 0ULL);

    core::Profiler::shutdown();
    STRATUM_EXPECT_FALSE(core::Profiler::is_enabled());
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(nested_scopes_inclusive_vs_exclusive_timing_math) {
    core::Profiler::shutdown();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("NestThread");

    for (int f = 0; f < 3; ++f) {
        core::Profiler::begin_frame();
        {
            STRATUM_PROFILE_CAT("Outer", "game");
            busy_wait_us(200);
            {
                STRATUM_PROFILE_CAT("InnerA", "physics");
                busy_wait_us(400);
            }
            {
                STRATUM_PROFILE_CAT("InnerB", "render");
                busy_wait_us(150);
                {
                    STRATUM_PROFILE_CAT("Leaf", "render");
                    busy_wait_us(350);
                }
            }
        }
        core::Profiler::end_frame();
    }

    const auto snap = core::Profiler::snapshot();
    STRATUM_EXPECT_EQ(snap.total_frames_recorded, 3ULL);
    STRATUM_EXPECT_EQ(snap.total_cpu_events, 12ULL);

    auto find_zone = [&](std::string_view name) -> const core::ProfileZoneSummary* {
        for (const auto& z : snap.cpu_zones) {
            if (z.name == name) return &z;
        }
        return nullptr;
    };

    const auto* z_outer = find_zone("Outer");
    const auto* z_inner_a = find_zone("InnerA");
    const auto* z_inner_b = find_zone("InnerB");
    const auto* z_leaf = find_zone("Leaf");

    STRATUM_EXPECT_TRUE(z_outer != nullptr);
    STRATUM_EXPECT_TRUE(z_inner_a != nullptr);
    STRATUM_EXPECT_TRUE(z_inner_b != nullptr);
    STRATUM_EXPECT_TRUE(z_leaf != nullptr);

    if (z_outer && z_inner_a && z_inner_b && z_leaf) {
        STRATUM_EXPECT_EQ(z_outer->call_count, 3ULL);
        STRATUM_EXPECT_EQ(z_inner_a->call_count, 3ULL);
        STRATUM_EXPECT_EQ(z_inner_b->call_count, 3ULL);
        STRATUM_EXPECT_EQ(z_leaf->call_count, 3ULL);

        // Exact hierarchical inclusive/exclusive mathematical invariants (OS-preemption-proof):
        // 1. Parent inclusive >= sum of direct child inclusives
        STRATUM_EXPECT_TRUE(z_outer->total_inclusive_ms >= z_inner_a->total_inclusive_ms + z_inner_b->total_inclusive_ms);
        STRATUM_EXPECT_TRUE(z_inner_b->total_inclusive_ms >= z_leaf->total_inclusive_ms);
        // 2. Non-leaf exclusive time is strictly less than inclusive when children executed
        STRATUM_EXPECT_TRUE(z_leaf->total_inclusive_ms > 0.0);
        STRATUM_EXPECT_TRUE(z_inner_a->total_inclusive_ms > 0.0);
        STRATUM_EXPECT_TRUE(z_outer->total_exclusive_ms < z_outer->total_inclusive_ms);
        STRATUM_EXPECT_TRUE(z_inner_b->total_exclusive_ms < z_inner_b->total_inclusive_ms);
        // 3. Exact per-node conservation: exclusive + sum(direct child inclusives) == inclusive
        STRATUM_EXPECT_NEAR(z_outer->total_exclusive_ms + z_inner_a->total_inclusive_ms + z_inner_b->total_inclusive_ms,
                            z_outer->total_inclusive_ms, 1e-3);
        STRATUM_EXPECT_NEAR(z_inner_b->total_exclusive_ms + z_leaf->total_inclusive_ms,
                            z_inner_b->total_inclusive_ms, 1e-3);
        // 4. Leaf nodes have exclusive == inclusive
        STRATUM_EXPECT_NEAR(z_inner_a->total_exclusive_ms, z_inner_a->total_inclusive_ms, 1e-6);
        STRATUM_EXPECT_NEAR(z_leaf->total_exclusive_ms, z_leaf->total_inclusive_ms, 1e-6);
        // 5. Tree-wide conservation of exclusive time: sum(self) == root inclusive
        const double sum_self = z_outer->total_exclusive_ms + z_inner_a->total_exclusive_ms +
                                z_inner_b->total_exclusive_ms + z_leaf->total_exclusive_ms;
        STRATUM_EXPECT_NEAR(sum_self, z_outer->total_inclusive_ms, 1e-3);

        // min <= avg <= max and p95 in [min, max]
        STRATUM_EXPECT_TRUE(z_outer->min_ms <= z_outer->avg_inclusive_ms + 1e-9);
        STRATUM_EXPECT_TRUE(z_outer->avg_inclusive_ms <= z_outer->max_ms + 1e-9);
        STRATUM_EXPECT_TRUE(z_outer->p95_ms >= z_outer->min_ms - 1e-9 && z_outer->p95_ms <= z_outer->max_ms + 1e-9);
    }

    core::Profiler::shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(multithreaded_job_system_tsan_stress_and_worker_exit_drain) {
    core::Profiler::shutdown();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("StressMain");

    // 1. Short-lived threads that exit BEFORE end_frame() MUST safely drain events & free slots!
    {
        std::vector<std::thread> ephemeral;
        for (int t = 0; t < 4; ++t) {
            ephemeral.emplace_back([t]() {
                core::Profiler::set_thread_name("Ephemeral-" + std::to_string(t));
                for (int i = 0; i < 10; ++i) {
                    STRATUM_PROFILE_CAT("EphemeralWork", "ephemeral");
                    busy_wait_us(5);
                }
            });
        }
        for (auto& th : ephemeral) {
            th.join();
        }
        core::Profiler::end_frame();

        const auto snap = core::Profiler::snapshot();
        uint64_t eph_calls = 0;
        for (const auto& z : snap.cpu_zones) {
            if (z.name == "EphemeralWork") {
                eph_calls = z.call_count;
            }
        }
        STRATUM_EXPECT_EQ(eph_calls, 40ULL);
    }

    // 2. Concurrent JobSystem parallel_for stress across 20 frames (0 TSan races!)
    {
        core::JobSystem jobs(4u);
        for (int frame = 0; frame < 20; ++frame) {
            core::Profiler::begin_frame();
            {
                STRATUM_PROFILE_CAT("MainDispatch", "runtime");
                const auto h = jobs.parallel_for(32u, 2u, [](uint32_t begin, uint32_t end) {
                    STRATUM_PROFILE_CAT("ParallelBatch", "jobs");
                    for (uint32_t i = begin; i < end; ++i) {
                        STRATUM_PROFILE_CAT("InnerLeaf", "jobs");
                        busy_wait_us(2);
                    }
                });
                jobs.wait(h);
                core::Profiler::record_counter("frame_num", static_cast<double>(frame));
            }
            core::Profiler::end_frame();
            if ((frame % 5) == 0) {
                const auto mid = core::Profiler::snapshot(10u);
                STRATUM_EXPECT_TRUE(mid.total_cpu_events > 0ULL);
            }
        }

        // 3. Concurrent Profiler::clear() + set_enabled() toggle while workers actively push!
        std::atomic<bool> stop_stress{false};
        std::thread churn([&]() {
            core::Profiler::set_thread_name("ChurnWorker");
            while (!stop_stress.load(std::memory_order_relaxed)) {
                STRATUM_PROFILE_CAT("ChurnScope", "stress");
                core::Profiler::record_counter("churn", 1.0);
            }
        });
        std::thread toggler([&]() {
            bool on = true;
            while (!stop_stress.load(std::memory_order_relaxed)) {
                on = !on;
                core::Profiler::set_enabled(on);
                busy_wait_us(50);
            }
        });
        for (int c = 0; c < 10; ++c) {
            busy_wait_us(200);
            core::Profiler::clear();
        }
        stop_stress.store(true, std::memory_order_relaxed);
        toggler.join();
        churn.join();
    }

    core::Profiler::shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ring_buffer_wraparound_and_frame_history_bound) {
    core::Profiler::shutdown();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("WrapThread");

    // 1. Frame history circular ring wraparound (> kMaxHistoryFrames)
    const uint32_t total_frames = core::Profiler::kMaxHistoryFrames + 35u;
    for (uint32_t f = 0u; f < total_frames; ++f) {
        core::Profiler::begin_frame();
        {
            STRATUM_PROFILE_SCOPE("FrameTick");
        }
        core::Profiler::end_frame();
    }
    {
        const auto snap = core::Profiler::snapshot();
        STRATUM_EXPECT_EQ(snap.total_frames_recorded, static_cast<uint64_t>(total_frames));
        STRATUM_EXPECT_EQ(snap.frames.size(), static_cast<size_t>(core::Profiler::kMaxHistoryFrames));
        STRATUM_EXPECT_EQ(snap.frames.front().frame_index, 36ULL);
        STRATUM_EXPECT_EQ(snap.frames.back().frame_index, static_cast<uint64_t>(total_frames));
    }

    // 2. Per-thread ring overflow saturation + subsequent clean wraparound across frames
    core::Profiler::clear();
    const uint32_t overflow_count = 500u;
    core::Profiler::begin_frame();
    for (uint32_t i = 0u; i < core::Profiler::kThreadRingCapacity + overflow_count; ++i) {
        STRATUM_PROFILE_SCOPE("FloodScope");
    }
    core::Profiler::end_frame();
    {
        const auto snap = core::Profiler::snapshot();
        STRATUM_EXPECT_EQ(snap.total_cpu_events, static_cast<uint64_t>(core::Profiler::kThreadRingCapacity));
        STRATUM_EXPECT_EQ(snap.dropped_events, static_cast<uint64_t>(overflow_count));
    }

    // Subsequent frame wraps write_idx past kThreadRingCapacity cleanly with 0 new drops!
    core::Profiler::begin_frame();
    for (uint32_t i = 0u; i < 64u; ++i) {
        STRATUM_PROFILE_SCOPE("PostWrapScope");
    }
    core::Profiler::end_frame();
    {
        const auto snap = core::Profiler::snapshot(1u);
        STRATUM_EXPECT_EQ(snap.total_cpu_events, 64ULL);
        STRATUM_EXPECT_EQ(snap.dropped_events, static_cast<uint64_t>(overflow_count));
    }

    core::Profiler::shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(counters_gpu_spans_and_chrome_trace_json_schema_export) {
    TempDirGuard tmp("chrome_trace");
    const std::filesystem::path trace_path = tmp.path / "nested" / "stratum_trace.json";

    core::Profiler::shutdown();
    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("Main\"Quoted\\Thread");

    const uint64_t base_t = core::Profiler::now_ns();
    core::Profiler::begin_frame();
    {
        STRATUM_PROFILE_CAT("Frame\"Root\\Esc", "runtime");
        busy_wait_us(100);
        core::Profiler::record_counter("particles_alive", 128.0);
        core::Profiler::record_counter("nonfinite_guarded", std::numeric_limits<double>::quiet_NaN());
    }
    core::Profiler::record_gpu_span("PBR", base_t + 10000ULL, base_t + 260000ULL, 1ULL);
    core::Profiler::record_gpu_span("Particles", base_t + 260000ULL, base_t + 340000ULL, 1ULL);
    core::Profiler::record_gpu_span("Tonemap", base_t + 340000ULL, base_t + 390000ULL, 1ULL);
    core::Profiler::end_frame();

    const std::string json_mem = core::Profiler::to_chrome_trace_json();
    StrictJsonValidator validator_mem(json_mem);
    STRATUM_EXPECT_TRUE(validator_mem.validate());

    // Atomic file export
    STRATUM_EXPECT_TRUE(core::Profiler::export_chrome_trace_json(trace_path).has_value());
    STRATUM_EXPECT_TRUE(std::filesystem::exists(trace_path));

    std::ifstream ifs(trace_path, std::ios::binary);
    STRATUM_EXPECT_TRUE(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json_disk = oss.str();

    StrictJsonValidator validator_disk(json_disk);
    STRATUM_EXPECT_TRUE(validator_disk.validate());
    STRATUM_EXPECT_TRUE(json_disk.find("\"displayTimeUnit\":\"ms\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("\"traceEvents\":[") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("\"ph\":\"M\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("\"ph\":\"X\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("\"ph\":\"C\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("GPU (Vulkan)") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("Main\\\"Quoted\\\\Thread") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("Frame\\\"Root\\\\Esc") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("\"particles_alive\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("nan") == std::string::npos);
    STRATUM_EXPECT_TRUE(json_disk.find("inf") == std::string::npos);

    core::Profiler::shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(adversarial_dynamic_strings_zero_frames_disabled_thread_names_and_large_counters) {
    core::Profiler::shutdown();

    // 1. Disabled set_thread_name() on ephemeral threads must NOT leak ghost thread names into traces
    {
        std::thread ghost([]() {
            core::Profiler::set_thread_name("GhostWorker_Disabled");
        });
        ghost.join();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);

    // A thread named while disabled that later records while enabled MUST carry its pending_name
    std::atomic<bool> live_named{false};
    std::atomic<bool> start_recording{false};
    std::thread early_live([&]() {
        core::Profiler::set_thread_name("EarlyNamedLive");
        live_named.store(true, std::memory_order_release);
        while (!start_recording.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        STRATUM_PROFILE_CAT(std::string("DynWorker_") + std::to_string(7), std::string("dyn_cat"));
    });
    while (!live_named.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    core::Profiler::set_enabled(true);
    core::Profiler::set_thread_name("AdversarialMain");

    // 2. Dynamic temporary std::string scope/category names (ASan UAF regression test!)
    core::Profiler::begin_frame();
    for (int i = 0; i < 8; ++i) {
        STRATUM_PROFILE_CAT(std::string("DynamicPass_") + std::to_string(i),
                            std::string("dyn_cat_") + std::to_string(i));
        busy_wait_us(5);
    }
    start_recording.store(true, std::memory_order_release);
    early_live.join();

    // 3. Large finite doubles must serialize losslessly in scientific notation (not truncated!)
    core::Profiler::record_counter("huge_pos", 1.0e300);
    core::Profiler::record_counter("huge_neg", -2.5e250);
    core::Profiler::end_frame();

    // 4. Pending (un-ended) GPU spans MUST NOT leak into snapshot(0u) or to_chrome_trace_json(0u)
    const uint64_t t0 = core::Profiler::now_ns();
    core::Profiler::record_gpu_span("PendingPass", t0, t0 + 50000ULL, 1ULL);
    {
        const auto zero_snap = core::Profiler::snapshot(0u);
        STRATUM_EXPECT_EQ(zero_snap.frames.size(), 0ULL);
        STRATUM_EXPECT_EQ(zero_snap.total_cpu_events, 0ULL);
        STRATUM_EXPECT_EQ(zero_snap.total_gpu_spans, 0ULL);
        STRATUM_EXPECT_TRUE(zero_snap.gpu_passes.empty());

        const std::string zero_json = core::Profiler::to_chrome_trace_json(0u);
        StrictJsonValidator zero_val(zero_json);
        STRATUM_EXPECT_TRUE(zero_val.validate());
        STRATUM_EXPECT_TRUE(zero_json.find("\"ph\":\"X\"") == std::string::npos);
        STRATUM_EXPECT_TRUE(zero_json.find("GPU (Vulkan)") == std::string::npos);
        STRATUM_EXPECT_TRUE(zero_json.find("PendingPass") == std::string::npos);
    }

    // With max_frames > 0, pending GPU spans, dynamic scopes, large counters, and live names ARE present
    const auto full_snap = core::Profiler::snapshot();
    STRATUM_EXPECT_EQ(full_snap.total_frames_recorded, 1ULL);
    STRATUM_EXPECT_EQ(full_snap.total_gpu_spans, 1ULL);
    bool saw_dyn_pass = false;
    bool saw_dyn_worker = false;
    for (const auto& z : full_snap.cpu_zones) {
        if (z.name == "DynamicPass_3" && z.category == "dyn_cat_3") saw_dyn_pass = true;
        if (z.name == "DynWorker_7" && z.category == "dyn_cat") saw_dyn_worker = true;
    }
    STRATUM_EXPECT_TRUE(saw_dyn_pass);
    STRATUM_EXPECT_TRUE(saw_dyn_worker);

    const std::string json = core::Profiler::to_chrome_trace_json();
    StrictJsonValidator full_val(json);
    STRATUM_EXPECT_TRUE(full_val.validate());
    STRATUM_EXPECT_TRUE(json.find("GhostWorker_Disabled") == std::string::npos);
    STRATUM_EXPECT_TRUE(json.find("EarlyNamedLive") != std::string::npos);
    STRATUM_EXPECT_TRUE(json.find("PendingPass") != std::string::npos);
    STRATUM_EXPECT_TRUE(json.find("e+300") != std::string::npos);
    STRATUM_EXPECT_TRUE(json.find("e+250") != std::string::npos);

    core::Profiler::shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
