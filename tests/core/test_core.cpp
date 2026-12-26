#include "stratum/core/error.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace stratum;

namespace {

struct NonTrivialObj {
    int id = 0;
    std::string label;
    static inline std::atomic<int> live_objects{0};

    NonTrivialObj(int i, std::string lbl) : id(i), label(std::move(lbl)) {
        live_objects.fetch_add(1, std::memory_order_relaxed);
    }
    ~NonTrivialObj() {
        live_objects.fetch_sub(1, std::memory_order_relaxed);
    }
};

} // namespace

STRATUM_TEST(error_and_result) {
    auto ok_fn = []() -> Result<int> { return 42; };
    auto err_fn = []() -> Status {
        return std::unexpected(make_error(ErrorCode::ValidationError, "bad value"));
    };

    auto r1 = ok_fn();
    STRATUM_EXPECT_TRUE(r1.has_value());
    STRATUM_EXPECT_EQ(r1.value(), 42);

    auto r2 = err_fn();
    STRATUM_EXPECT_FALSE(r2.has_value());
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(r2.error().code),
                      static_cast<uint32_t>(ErrorCode::ValidationError));
    STRATUM_EXPECT_EQ(r2.error().message, std::string("bad value"));
    STRATUM_EXPECT_EQ(to_string(ErrorCode::VulkanError), std::string_view("VulkanError"));
}

STRATUM_TEST(memory_tracker_and_allocators) {
    const uint64_t baseline_live = MemoryTracker::total_live_bytes();
    STRATUM_EXPECT_EQ(baseline_live, 0ULL);

    MemoryTracker::reset_peaks();

    // Test tracked_alloc / tracked_free and alignments
    {
        void* p16 = tracked_alloc(128, 16, MemoryTag::Render);
        void* p256 = tracked_alloc(1024, 256, MemoryTag::Render);
        void* p4k = tracked_alloc(4096, 4096, MemoryTag::Physics);

        STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(p16) % 16, 0ULL);
        STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(p256) % 256, 0ULL);
        STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(p4k) % 4096, 0ULL);

        STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Render).current_bytes, 1152ULL);
        STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 4096ULL);
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 5248ULL);
        STRATUM_EXPECT_TRUE(MemoryTracker::total_peak_bytes() >= 5248ULL);

        tracked_free(p16, 128, MemoryTag::Render);
        tracked_free(p256, 1024, MemoryTag::Render);
        tracked_free(p4k, 4096, MemoryTag::Physics);

        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // Test ArenaAllocator multi-block, alignment, mark/rewind, and reset
    {
        ArenaAllocator arena(4096, MemoryTag::Scene);
        void* a = arena.alloc(100, 64);
        STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(a) % 64, 0ULL);
        const size_t m = arena.mark();

        void* b = arena.alloc(8192, 32); // forces new block
        STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(b) % 32, 0ULL);
        const size_t allocated_after_grow = arena.total_allocated();
        STRATUM_EXPECT_TRUE(allocated_after_grow >= 12288ULL);

        arena.rewind(m);
        void* c = arena.alloc(8000, 32);
        STRATUM_EXPECT_TRUE(c != nullptr);
        STRATUM_EXPECT_EQ(arena.total_allocated(), allocated_after_grow); // reused block!

        auto* v = arena.emplace<Vec3>(1.0f, 2.0f, 3.0f);
        STRATUM_EXPECT_NEAR(v->y, 2.0f, 1e-6f);

        arena.reset();
        STRATUM_EXPECT_EQ(arena.total_used(), 0ULL);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);

    // Test LinearFrameAllocator ring buffering
    {
        LinearFrameAllocator frame_alloc(1024, 3, MemoryTag::Temp);
        STRATUM_EXPECT_EQ(frame_alloc.buffer_count(), 3U);
        STRATUM_EXPECT_EQ(frame_alloc.current_buffer_index(), 0U);

        void* f0 = frame_alloc.alloc(512, 64);
        STRATUM_EXPECT_TRUE(f0 != nullptr);
        STRATUM_EXPECT_EQ(reinterpret_cast<uintptr_t>(f0) % 64, 0ULL);
        STRATUM_EXPECT_TRUE(frame_alloc.alloc(600, 16) == nullptr); // exceeds 1024

        frame_alloc.reset();
        STRATUM_EXPECT_EQ(frame_alloc.current_buffer_index(), 1U);
        STRATUM_EXPECT_EQ(frame_alloc.used(), 0ULL);
        void* f1 = frame_alloc.alloc(256, 16);
        STRATUM_EXPECT_TRUE(f1 != nullptr);
        STRATUM_EXPECT_NE(f0, f1);

        frame_alloc.reset();
        STRATUM_EXPECT_EQ(frame_alloc.current_buffer_index(), 2U);
        frame_alloc.reset();
        STRATUM_EXPECT_EQ(frame_alloc.current_buffer_index(), 0U);
        STRATUM_EXPECT_EQ(frame_alloc.used(), 0ULL);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);

    // Test FixedPoolAllocator
    {
        FixedPoolAllocator pool(sizeof(NonTrivialObj), alignof(NonTrivialObj), 4, MemoryTag::ECS);
        std::vector<NonTrivialObj*> ptrs;
        for (int i = 0; i < 10; ++i) {
            ptrs.push_back(pool.create<NonTrivialObj>(i, "item_" + std::to_string(i)));
        }
        STRATUM_EXPECT_EQ(pool.live_count(), 10ULL);
        STRATUM_EXPECT_EQ(pool.capacity(), 12ULL); // 3 slabs of 4
        STRATUM_EXPECT_EQ(NonTrivialObj::live_objects.load(), 10);

        for (int i = 0; i < 5; ++i) {
            pool.destroy(ptrs[static_cast<size_t>(i)]);
        }
        STRATUM_EXPECT_EQ(pool.live_count(), 5ULL);
        STRATUM_EXPECT_EQ(NonTrivialObj::live_objects.load(), 5);

        for (int i = 0; i < 5; ++i) {
            ptrs[static_cast<size_t>(i)] = pool.create<NonTrivialObj>(100 + i, "reused");
        }
        STRATUM_EXPECT_EQ(pool.live_count(), 10ULL);
        STRATUM_EXPECT_EQ(pool.capacity(), 12ULL); // no new slab needed

        for (NonTrivialObj* p : ptrs) {
            pool.destroy(p);
        }
        STRATUM_EXPECT_EQ(pool.live_count(), 0ULL);
        STRATUM_EXPECT_EQ(NonTrivialObj::live_objects.load(), 0);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(math_simd_and_transforms) {
    // Constexpr check
    constexpr Vec3 ca(1.0f, 2.0f, 3.0f);
    constexpr Vec3 cb(4.0f, 5.0f, 6.0f);
    constexpr Vec3 csum = ca + cb;
    static_assert(csum.x == 5.0f && csum.y == 7.0f && csum.z == 9.0f);

    Vec3 a(1.0f, 2.0f, 3.0f);
    Vec3 b(4.0f, -5.0f, 6.0f);
    STRATUM_EXPECT_NEAR(dot(a, b), 12.0f, 1e-5f);

    Vec3 cx = cross(Vec3::unit_x(), Vec3::unit_y());
    STRATUM_EXPECT_NEAR(cx.x, 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(cx.y, 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(cx.z, 1.0f, 1e-5f);

    Vec3 fma_v = fma(Vec3(2.0f, 3.0f, 4.0f), Vec3(5.0f, 6.0f, 7.0f), Vec3(1.0f, 2.0f, 3.0f));
    STRATUM_EXPECT_NEAR(fma_v.x, 11.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(fma_v.y, 20.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(fma_v.z, 31.0f, 1e-5f);

    // Quaternion rotation & slerp
    Quat q90y = Quat::from_axis_angle(Vec3::unit_y(), kHalfPi);
    Vec3 rotated_x = q90y.rotate(Vec3::unit_x());
    STRATUM_EXPECT_NEAR(rotated_x.x, 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(rotated_x.y, 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(rotated_x.z, -1.0f, 1e-5f);

    Quat half_q = Quat::slerp(Quat::identity(), q90y, 0.5f);
    Vec3 rotated_45 = half_q.rotate(Vec3::unit_x());
    STRATUM_EXPECT_NEAR(rotated_45.x, std::sqrt(0.5f), 1e-5f);
    STRATUM_EXPECT_NEAR(rotated_45.z, -std::sqrt(0.5f), 1e-5f);

    // Matrix TRS & inverse
    Mat4 m = Mat4::trs(Vec3(3.0f, -4.0f, 5.0f),
                       Quat::from_euler_xyz(0.3f, -0.7f, 0.2f),
                       Vec3(2.0f, 1.5f, 0.5f));
    Mat4 minv = m.inverse();
    Mat4 prod = m * minv;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const float expected = (r == c) ? 1.0f : 0.0f;
            STRATUM_EXPECT_NEAR(prod(r, c), expected, 1e-4f);
        }
    }

    // Vulkan perspective_vk [0, 1] Z and Y-down NDC
    Mat4 proj = Mat4::perspective_vk(radians(90.0f), 1.0f, 1.0f, 100.0f);
    Mat4 view = Mat4::look_at(Vec3(0.0f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, -1.0f), Vec3::unit_y());
    Mat4 vp = proj * view;

    auto project_point = [&](Vec3 p) -> Vec3 {
        Vec4 clip = vp * Vec4(p, 1.0f);
        return Vec3(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w);
    };

    Vec3 ndc_near = project_point(Vec3(0.0f, 0.0f, -1.0f));
    Vec3 ndc_far = project_point(Vec3(0.0f, 0.0f, -100.0f));
    Vec3 ndc_up = project_point(Vec3(0.0f, 1.0f, -10.0f));
    STRATUM_EXPECT_NEAR(ndc_near.z, 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(ndc_far.z, 1.0f, 1e-5f);
    STRATUM_EXPECT_TRUE(ndc_up.y < 0.0f); // Y-down NDC: world +Y maps to negative NDC Y

    // Frustum culling with Vulkan [0,1] Z
    Frustum fr = Frustum::from_view_proj(vp);
    STRATUM_EXPECT_TRUE(fr.intersects_sphere(Vec3(0.0f, 0.0f, -10.0f), 0.5f));
    STRATUM_EXPECT_TRUE(fr.intersects_aabb(AABB{Vec3(-1.0f, -1.0f, -20.0f), Vec3(1.0f, 1.0f, -18.0f)}));
    STRATUM_EXPECT_FALSE(fr.intersects_sphere(Vec3(0.0f, 0.0f, -0.2f), 0.1f));   // closer than near=1
    STRATUM_EXPECT_FALSE(fr.intersects_sphere(Vec3(0.0f, 0.0f, -120.0f), 5.0f));  // beyond far=100
    STRATUM_EXPECT_FALSE(fr.intersects_sphere(Vec3(0.0f, 0.0f, 10.0f), 1.0f));    // behind camera
    STRATUM_EXPECT_FALSE(fr.intersects_aabb(AABB{Vec3(50.0f, -1.0f, -10.0f), Vec3(52.0f, 1.0f, -8.0f)}));
}

STRATUM_TEST(job_system_parallel_and_nested) {
    {
        JobSystem jobs(4);
        STRATUM_EXPECT_EQ(jobs.worker_count(), 4U);

        // parallel_for correctness
        constexpr uint32_t kCount = 100000;
        std::vector<uint32_t> data(kCount, 0);
        JobHandle h = jobs.parallel_for(kCount, 256, [&](uint32_t begin, uint32_t end) {
            for (uint32_t i = begin; i < end; ++i) {
                data[i] = i + 1u;
            }
        });
        jobs.wait(h);
        STRATUM_EXPECT_TRUE(h.is_complete());

        uint64_t sum = 0;
        for (uint32_t v : data) {
            sum += v;
        }
        const uint64_t expected_sum = static_cast<uint64_t>(kCount) * (kCount + 1ULL) / 2ULL;
        STRATUM_EXPECT_EQ(sum, expected_sum);

        // Nested wait inside worker jobs (must not deadlock)
        std::atomic<uint32_t> nested_total{0};
        std::vector<JobHandle> parents;
        for (int p = 0; p < 16; ++p) {
            parents.push_back(jobs.dispatch([&jobs, &nested_total]() {
                JobHandle inner = jobs.parallel_for(64, 8, [&nested_total](uint32_t b, uint32_t e) {
                    nested_total.fetch_add(e - b, std::memory_order_relaxed);
                });
                jobs.wait(inner);
            }));
        }
        for (const auto& ph : parents) {
            jobs.wait(ph);
        }
        STRATUM_EXPECT_EQ(nested_total.load(), 16U * 64U);
    }

    // Single-worker nested stress
    {
        JobSystem single_worker(1);
        std::atomic<int> counter{0};
        JobHandle outer = single_worker.dispatch([&]() {
            JobHandle inner = single_worker.dispatch([&]() {
                counter.fetch_add(1, std::memory_order_relaxed);
            });
            single_worker.wait(inner);
            counter.fetch_add(10, std::memory_order_relaxed);
        });
        single_worker.wait(outer);
        STRATUM_EXPECT_EQ(counter.load(), 11);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rng_hash_and_logging) {
    Xoroshiro128Plus rng_a(12345ULL);
    Xoroshiro128Plus rng_b(12345ULL);
    Xoroshiro128Plus rng_c(0ULL);

    for (int i = 0; i < 64; ++i) {
        STRATUM_EXPECT_EQ(rng_a.next_u64(), rng_b.next_u64());
        const float f = rng_c.next_f32();
        STRATUM_EXPECT_TRUE(f >= 0.0f && f < 1.0f);
        const float r = rng_c.range_f32(-5.0f, 5.0f);
        STRATUM_EXPECT_TRUE(r >= -5.0f && r <= 5.0f);
    }

    constexpr uint64_t h1 = fnv1a_64("StratumEngine");
    constexpr uint64_t h2 = fnv1a_64("StratumEngine");
    constexpr uint64_t h3 = fnv1a_64("StratumOther");
    static_assert(h1 == h2);
    static_assert(h1 != h3);

    const char raw[] = "StratumEngine";
    STRATUM_EXPECT_EQ(hash_bytes(raw, sizeof(raw) - 1), h1);

    set_log_level(LogLevel::Warn);
    STRATUM_EXPECT_EQ(static_cast<uint8_t>(get_log_level()), static_cast<uint8_t>(LogLevel::Warn));
    set_log_level(LogLevel::Info);

    // Concurrent logging smoke test
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([t]() {
            log_trace("Test", "suppressed trace {}", t);
            log_info("Test", "concurrent info from thread {}", t);
        });
    }
    for (auto& th : threads) {
        th.join();
    }
}

int main() {
    return stratum::test::run_all_tests();
}
