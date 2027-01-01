#include "stratum/core/charconv.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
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

    // Regression (#129.1): Verify STRATUM_HAS_FMA and true hardware single-rounding _mm_fmadd_ps
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
    static_assert(STRATUM_HAS_FMA == 1, "STRATUM_HAS_FMA must be 1 when FMA is enabled");
    {
        const float fma_a = 1.0f + std::ldexp(1.0f, -23); // 1 + 2^-23
        const float fma_c = -(1.0f + std::ldexp(1.0f, -22));
        const float expected = std::ldexp(1.0f, -46); // unfused rounds to 0.0f; fused FMA yields exact 2^-46
        const Vec3 fma3 = fma(Vec3(fma_a, fma_a, fma_a), Vec3(fma_a, fma_a, fma_a), Vec3(fma_c, fma_c, fma_c));
        const Vec4 fma4 = fma(Vec4(fma_a, fma_a, fma_a, fma_a), Vec4(fma_a, fma_a, fma_a, fma_a), Vec4(fma_c, fma_c, fma_c, fma_c));
        STRATUM_EXPECT_EQ(fma3.x, expected);
        STRATUM_EXPECT_EQ(fma3.y, expected);
        STRATUM_EXPECT_EQ(fma3.z, expected);
        STRATUM_EXPECT_EQ(fma4.x, expected);
        STRATUM_EXPECT_EQ(fma4.w, expected);
    }
#endif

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

    // Repeated rapid lifecycle create/dispatch/destroy cycles (explicit std::thread join)
    for (int iter = 0; iter < 16; ++iter) {
        JobSystem ephemeral(2);
        std::atomic<uint32_t> done{0u};
        JobHandle h = ephemeral.parallel_for(64u, 8u, [&](uint32_t b, uint32_t e) {
            done.fetch_add(e - b, std::memory_order_relaxed);
        });
        ephemeral.wait(h);
        STRATUM_EXPECT_EQ(done.load(std::memory_order_acquire), 64u);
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

STRATUM_TEST(job_system_runs_urgent_work_without_waiting_for_other_jobs) {
    for (const uint32_t workers : {1u, 4u}) {
        JobSystem jobs(workers);
        std::vector<std::atomic<uint32_t>> calls(1000u);
        jobs.run_with_free_workers(1000u, [&](uint32_t i) { calls[i].fetch_add(1u); });
        for (const auto& c : calls) STRATUM_EXPECT_EQ(c.load(), 1u);
        jobs.run_with_free_workers(0u, [&](uint32_t) { calls[0].fetch_add(1u); });
        STRATUM_EXPECT_EQ(calls[0].load(), 1u);

        // Every worker is stuck in a long job and another one is queued: the caller does the work alone, and leaves the
        // queued job alone
        std::atomic<uint32_t> stuck{0u};
        std::atomic<bool> let_go{false};
        std::atomic<uint32_t> queued_ran{0u};
        std::vector<stratum::JobHandle> handles;
        for (uint32_t w = 0u; w < workers; ++w) {
            handles.push_back(jobs.dispatch([&] {
                stuck.fetch_add(1u);
                while (!let_go.load()) std::this_thread::yield();
            }));
        }
        while (stuck.load() < workers) std::this_thread::yield();
        handles.push_back(jobs.dispatch([&] { queued_ran.fetch_add(1u); }));
        {
            std::vector<uint32_t> squares(64u, 0u);
            jobs.run_with_free_workers(64u, [&](uint32_t i) { squares[i] = i * i; });
            for (uint32_t i = 0u; i < 64u; ++i) STRATUM_EXPECT_EQ(squares[i], i * i);
        }
        STRATUM_EXPECT_EQ(queued_ran.load(), 0u);
        let_go.store(true);
        // The helpers that could not start in time run now, when what they would have worked on is gone
        for (const auto& h : handles) jobs.wait(h);
        STRATUM_EXPECT_EQ(queued_ran.load(), 1u);
    }
}

STRATUM_TEST(os_abstraction_and_checked_math) {
    namespace fs = std::filesystem;

    // 1. Platform metadata, PID, temp dir, executable path
    STRATUM_EXPECT_TRUE(core::os_pid() > 0ULL);

    const std::string_view plat = core::os_platform_name();
    STRATUM_EXPECT_TRUE(plat == "linux" || plat == "windows" || plat == "macos");

    const std::string_view sh_ext = core::os_shared_library_extension();
    STRATUM_EXPECT_TRUE(sh_ext == ".so" || sh_ext == ".dll" || sh_ext == ".dylib");

#ifdef _WIN32
    STRATUM_EXPECT_EQ(core::os_executable_extension(), std::string_view(".exe"));
#else
    STRATUM_EXPECT_EQ(core::os_executable_extension(), std::string_view(""));
#endif

    const fs::path tmp_root = core::os_temp_dir();
    std::error_code ec;
    STRATUM_EXPECT_TRUE(!tmp_root.empty() && fs::exists(tmp_root, ec) && fs::is_directory(tmp_root, ec));

    const fs::path exe_path = core::os_executable_path();
    STRATUM_EXPECT_FALSE(exe_path.empty());
    if (!exe_path.empty()) {
        STRATUM_EXPECT_TRUE(fs::exists(exe_path, ec));
        STRATUM_EXPECT_TRUE(exe_path.filename().string().find("test_core") != std::string::npos);
    }

    // 2. Dynamic shared library loading & symbol lookup
    {
        auto missing = core::os_load_library("stratum_nonexistent_library_9f8e7d6c.invalid");
        STRATUM_EXPECT_FALSE(missing.has_value());

#ifdef _WIN32
        constexpr const char* kSysLib = "kernel32.dll";
        constexpr const char* kSysSym = "GetCurrentProcessId";
#elif defined(__APPLE__)
        constexpr const char* kSysLib = "/usr/lib/libSystem.B.dylib";
        constexpr const char* kSysSym = "strlen";
#else
        constexpr const char* kSysLib = "libm.so.6";
        constexpr const char* kSysSym = "cos";
#endif
        auto lib_res = core::os_load_library(kSysLib);
        STRATUM_EXPECT_TRUE(lib_res.has_value());
        if (lib_res) {
            auto sym_res = core::os_get_symbol(*lib_res, kSysSym);
            STRATUM_EXPECT_TRUE(sym_res.has_value());
            if (sym_res) {
                STRATUM_EXPECT_TRUE(*sym_res != nullptr);
#if !defined(_WIN32) && !defined(__APPLE__)
                using CosFn = double (*)(double);
                const auto cos_fn = reinterpret_cast<CosFn>(*sym_res);
                STRATUM_EXPECT_NEAR(cos_fn(0.0), 1.0, 1e-9);
#endif
            }
            auto bad_sym = core::os_get_symbol(*lib_res, "stratum_definitely_missing_symbol_xyz");
            STRATUM_EXPECT_FALSE(bad_sym.has_value());

            core::os_unload_library(*lib_res);
        }
    }

    // 3. Atomic file replacement (new + overwrite existing) & executable permissions
    {
        const fs::path work = tmp_root /
            ("stratum_core_os_test_" + std::to_string(core::os_pid()));
        fs::remove_all(work, ec);
        fs::create_directories(work, ec);

        auto write_str = [](const fs::path& p, std::string_view s) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        auto read_str = [](const fs::path& p) {
            std::ifstream ifs(p, std::ios::binary);
            return std::string((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
        };

        const fs::path tmp1 = work / "payload.tmp1";
        const fs::path tmp2 = work / "payload.tmp2";
        const fs::path dst = work / "payload.txt";

        write_str(tmp1, "version-1");
        STRATUM_EXPECT_TRUE(core::os_atomic_replace_file(tmp1, dst).has_value());
        STRATUM_EXPECT_FALSE(fs::exists(tmp1, ec));
        STRATUM_EXPECT_EQ(read_str(dst), std::string("version-1"));

        write_str(tmp2, "version-2-overwritten");
        STRATUM_EXPECT_TRUE(core::os_atomic_replace_file(tmp2, dst).has_value());
        STRATUM_EXPECT_FALSE(fs::exists(tmp2, ec));
        STRATUM_EXPECT_EQ(read_str(dst), std::string("version-2-overwritten"));

        const fs::path script = work / "launch.sh";
        write_str(script, "#!/usr/bin/env sh\nexit 0\n");
        STRATUM_EXPECT_TRUE(core::os_set_executable_permission(script).has_value());
#ifndef _WIN32
        const fs::perms p = fs::status(script, ec).permissions();
        STRATUM_EXPECT_TRUE((p & fs::perms::owner_exec) != fs::perms::none);
#endif
        fs::remove_all(work, ec);
    }

    // 4. Portable checked unsigned arithmetic (normal, boundary, and overflow)
    {
        uint32_t u32 = 0;
        STRATUM_EXPECT_TRUE(core::checked_add<uint32_t>(100u, 250u, u32));
        STRATUM_EXPECT_EQ(u32, 350u);
        STRATUM_EXPECT_TRUE(core::checked_add<uint32_t>(std::numeric_limits<uint32_t>::max() - 1u, 1u, u32));
        STRATUM_EXPECT_EQ(u32, std::numeric_limits<uint32_t>::max());
        STRATUM_EXPECT_FALSE(core::checked_add<uint32_t>(std::numeric_limits<uint32_t>::max(), 1u, u32));

        STRATUM_EXPECT_TRUE(core::checked_mul<uint32_t>(0u, std::numeric_limits<uint32_t>::max(), u32));
        STRATUM_EXPECT_EQ(u32, 0u);
        STRATUM_EXPECT_TRUE(core::checked_mul<uint32_t>(65535u, 65535u, u32));
        STRATUM_EXPECT_EQ(u32, 4294836225u);
        STRATUM_EXPECT_FALSE(core::checked_mul<uint32_t>(65536u, 65536u, u32));

        uint64_t u64 = 0;
        STRATUM_EXPECT_TRUE(core::checked_add<uint64_t>(std::numeric_limits<uint64_t>::max() - 5ULL, 5ULL, u64));
        STRATUM_EXPECT_EQ(u64, std::numeric_limits<uint64_t>::max());
        STRATUM_EXPECT_FALSE(core::checked_add<uint64_t>(std::numeric_limits<uint64_t>::max() - 5ULL, 6ULL, u64));
        STRATUM_EXPECT_TRUE(core::checked_mul<uint64_t>(std::numeric_limits<uint64_t>::max(), 1ULL, u64));
        STRATUM_EXPECT_EQ(u64, std::numeric_limits<uint64_t>::max());
        STRATUM_EXPECT_FALSE(core::checked_mul<uint64_t>((std::numeric_limits<uint64_t>::max() / 2ULL) + 1ULL, 2ULL, u64));

        size_t sz = 0;
        STRATUM_EXPECT_FALSE(core::checked_add<size_t>(std::numeric_limits<size_t>::max(), 1u, sz));
        STRATUM_EXPECT_FALSE(core::checked_mul<size_t>(std::numeric_limits<size_t>::max(), 2u, sz));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(portable_from_chars_fp_and_fallback_parity) {
    // Valid numbers and partial-prefix tokens
    struct Case {
        const char* input;
        double expected;
        size_t expected_consumed;
    };
    const Case valid_cases[] = {
        {"0", 0.0, 1u},
        {"-0.0", -0.0, 4u},
        {"42", 42.0, 2u},
        {"-3.141592653589793", -3.141592653589793, 18u},
        {".5", 0.5, 2u},
        {"-.25", -0.25, 4u},
        {"7.", 7.0, 2u},
        {"1.5e-4", 1.5e-4, 6u},
        {"2.25E+12", 2.25e12, 8u},
        {"123.5abc", 123.5, 5u},
        {"0x1p2", 0.0, 1u},
        {"12e", 12.0, 2u},
        {"12e+", 12.0, 2u},
        {"12e-x", 12.0, 2u},
        {"1e-310", 1e-310, 6u},
    };

    for (const Case& tc : valid_cases) {
        const std::string_view sv(tc.input);
        double v_api = -999.0;
        const auto r_api = core::from_chars_fp(sv.data(), sv.data() + sv.size(), v_api);
        STRATUM_EXPECT_EQ(r_api.ec, std::errc{});
        STRATUM_EXPECT_EQ(static_cast<size_t>(r_api.ptr - sv.data()), tc.expected_consumed);
        STRATUM_EXPECT_NEAR(v_api, tc.expected, std::abs(tc.expected) * 1e-12 + 1e-320);

        double v_fb = -999.0;
        const auto r_fb = core::detail::from_chars_fp_fallback(sv.data(), sv.data() + sv.size(), v_fb);
        STRATUM_EXPECT_EQ(r_fb.ec, std::errc{});
        STRATUM_EXPECT_EQ(static_cast<size_t>(r_fb.ptr - sv.data()), tc.expected_consumed);
        STRATUM_EXPECT_EQ(v_fb, v_api);
        if (tc.expected == 0.0) {
            STRATUM_EXPECT_EQ(std::signbit(v_fb), std::signbit(tc.expected));
        }
    }

    // Float overload (normal + subnormal + >128-char long literal)
    {
        const std::string_view fsv("0.125f");
        float f_api = 0.0f;
        float f_fb = 0.0f;
        const auto ra = core::from_chars_fp(fsv.data(), fsv.data() + fsv.size(), f_api);
        const auto rf = core::detail::from_chars_fp_fallback(fsv.data(), fsv.data() + fsv.size(), f_fb);
        STRATUM_EXPECT_EQ(ra.ec, std::errc{});
        STRATUM_EXPECT_EQ(rf.ec, std::errc{});
        STRATUM_EXPECT_EQ(static_cast<size_t>(ra.ptr - fsv.data()), 5u);
        STRATUM_EXPECT_EQ(static_cast<size_t>(rf.ptr - fsv.data()), 5u);
        STRATUM_EXPECT_EQ(f_api, 0.125f);
        STRATUM_EXPECT_EQ(f_fb, 0.125f);

        const std::string long_num = "1." + std::string(150u, '0') + "5";
        double l_api = 0.0;
        double l_fb = 0.0;
        const auto lra = core::from_chars_fp(long_num.data(), long_num.data() + long_num.size(), l_api);
        const auto lrf = core::detail::from_chars_fp_fallback(long_num.data(), long_num.data() + long_num.size(), l_fb);
        STRATUM_EXPECT_EQ(lra.ec, std::errc{});
        STRATUM_EXPECT_EQ(lrf.ec, std::errc{});
        STRATUM_EXPECT_EQ(l_api, 1.0);
        STRATUM_EXPECT_EQ(l_fb, 1.0);
    }

    // Invalid inputs (must fail with invalid_argument and leave output untouched)
    const char* invalid_cases[] = {"", " 1.0", "+1.0", "-", ".", "-.", "abc", "nan", "inf"};
    for (const char* raw : invalid_cases) {
        const std::string_view sv(raw);
        double sentinel = 777.25;
        const auto r_fb = core::detail::from_chars_fp_fallback(sv.data(), sv.data() + sv.size(), sentinel);
        STRATUM_EXPECT_EQ(r_fb.ec, std::errc::invalid_argument);
        STRATUM_EXPECT_EQ(r_fb.ptr, sv.data());
        STRATUM_EXPECT_EQ(sentinel, 777.25);
    }

    // Overflow & complete underflow (must return result_out_of_range and leave output untouched)
    {
        const std::string_view ov("1e500");
        double v = 33.5;
        const auto r1 = core::detail::from_chars_fp_fallback(ov.data(), ov.data() + ov.size(), v);
        STRATUM_EXPECT_EQ(r1.ec, std::errc::result_out_of_range);
        STRATUM_EXPECT_EQ(v, 33.5);

        const std::string_view uf("1e-500");
        const auto r2 = core::detail::from_chars_fp_fallback(uf.data(), uf.data() + uf.size(), v);
        STRATUM_EXPECT_EQ(r2.ec, std::errc::result_out_of_range);
        STRATUM_EXPECT_EQ(v, 33.5);

        const std::string_view fov("1e50");
        float fv = 12.5f;
        const auto r3 = core::detail::from_chars_fp_fallback(fov.data(), fov.data() + fov.size(), fv);
        STRATUM_EXPECT_EQ(r3.ec, std::errc::result_out_of_range);
        STRATUM_EXPECT_EQ(fv, 12.5f);
    }

    // long double overload (normal + extended-range on 80/128-bit long double + overflow)
    {
        const std::string_view lsv("-123.75e2");
        long double ld_api = 0.0L;
        long double ld_fb = 0.0L;
        const auto ra = core::from_chars_fp(lsv.data(), lsv.data() + lsv.size(), ld_api);
        const auto rf = core::detail::from_chars_fp_fallback(lsv.data(), lsv.data() + lsv.size(), ld_fb);
        STRATUM_EXPECT_EQ(ra.ec, std::errc{});
        STRATUM_EXPECT_EQ(rf.ec, std::errc{});
        STRATUM_EXPECT_EQ(ld_api, -12375.0L);
        STRATUM_EXPECT_EQ(ld_fb, -12375.0L);

        if constexpr (std::numeric_limits<long double>::max_exponent10 >= 400) {
            const std::string_view big("1e400");
            long double big_api = 0.0L;
            long double big_fb = 0.0L;
            const auto bra = core::from_chars_fp(big.data(), big.data() + big.size(), big_api);
            const auto brf = core::detail::from_chars_fp_fallback(big.data(), big.data() + big.size(), big_fb);
            STRATUM_EXPECT_EQ(bra.ec, std::errc{});
            STRATUM_EXPECT_EQ(brf.ec, std::errc{});
            const long double dbl_max_ld = static_cast<long double>(std::numeric_limits<double>::max());
            STRATUM_EXPECT_TRUE(std::isfinite(big_api) && big_api > dbl_max_ld);
            STRATUM_EXPECT_TRUE(std::isfinite(big_fb) && big_fb > dbl_max_ld);
            STRATUM_EXPECT_EQ(big_fb, big_api);
        }

        const std::string_view lov("1e50000");
        long double lv = 9.5L;
        const auto r4 = core::detail::from_chars_fp_fallback(lov.data(), lov.data() + lov.size(), lv);
        STRATUM_EXPECT_EQ(r4.ec, std::errc::result_out_of_range);
        STRATUM_EXPECT_EQ(lv, 9.5L);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(os_weakly_canonical_survives_a_file_that_comes_and_goes) {
    namespace fs = std::filesystem;
    const fs::path dir = core::os_temp_dir() / ("stratum_canon_" + std::to_string(core::os_pid()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path expected = fs::canonical(dir, ec) / "cell.lock";
    const fs::path file = dir / "cell.lock";

    std::atomic<bool> stop{false};
    std::thread other([&] { // stands in for another process that takes and releases a lock file
        while (!stop.load(std::memory_order_relaxed)) {
            std::ofstream(file).put('x');
            std::error_code rec;
            fs::remove(file, rec);
        }
    });
    uint32_t failed = 0u;
    uint32_t wrong = 0u;
    for (uint32_t i = 0u; i < 5'000u; ++i) {
        std::error_code cec;
        const fs::path p = core::os_weakly_canonical(file, cec);
        if (cec) ++failed;
        else if (p != expected) ++wrong;
    }
    stop.store(true, std::memory_order_relaxed);
    other.join();
    fs::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(failed, 0u);
    STRATUM_EXPECT_EQ(wrong, 0u);
}

STRATUM_TEST(atomic_write_works_next_to_the_windows_path_limit) {
    namespace fs = std::filesystem;
    const fs::path root = core::os_temp_dir() / ("stratum_long_path_" + std::to_string(core::os_pid()));
    std::error_code ec;
    const fs::path dir = root / std::string(90u, 'd');
    fs::create_directories(dir, ec);
    STRATUM_EXPECT_TRUE(!ec);
    // Windows limits ordinary paths to 259 characters. The temporary name, about 40 characters longer, is over that.
    constexpr size_t kTargetLength = 250u;
    const size_t dir_length = dir.native().size() + 1u;
    STRATUM_EXPECT_TRUE(dir_length + 8u < kTargetLength);
    if (dir_length + 8u < kTargetLength) {
        const fs::path target = dir / std::string(kTargetLength - dir_length, 'f');
        for (const std::string_view text : {std::string_view("first"), std::string_view("second")}) {
            const Status st = core::os_write_file_atomic_durable(target, text, "long_path");
            STRATUM_EXPECT_TRUE(st.has_value());
            std::ifstream in(target, std::ios::binary);
            const std::string read((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            STRATUM_EXPECT_EQ(read, std::string(text));
        }
        STRATUM_EXPECT_EQ(std::distance(fs::directory_iterator(dir, ec), fs::directory_iterator{}), 1);
    }
    fs::remove_all(root, ec);
}

int main() {
    return stratum::test::run_all_tests();
}
