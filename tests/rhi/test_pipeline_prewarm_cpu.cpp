#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::rhi;

namespace {

std::atomic<uint64_t> g_tmp_seq{0ULL};

// NVMe-staged work directory inside build tree (NEVER /tmp tmpfs!).
struct NvmeTempDir {
    fs::path path;

    explicit NvmeTempDir(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        const uint64_t seq = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = base / std::format("_tmp_prewarm_cpu_{}_{}_{}", tag, core::os_pid(), seq);
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~NvmeTempDir() noexcept {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

PipelineCacheDeviceKey make_test_device_key(uint32_t driver_ver = 0x11223344u,
                                            uint8_t uuid_seed = 0x30u) noexcept {
    PipelineCacheDeviceKey dk{};
    dk.vendor_id = 0x10DEu;
    dk.device_id = 0x2684u;
    dk.driver_version = driver_ver;
    dk.engine_abi_version = kPipelineCacheEngineAbiVersion;
    for (size_t i = 0u; i < kPipelineCacheUuidSize; ++i) {
        dk.pipeline_cache_uuid[i] = static_cast<uint8_t>(uuid_seed + static_cast<uint8_t>(i));
    }
    return dk;
}

std::vector<uint32_t> make_synthetic_spv(uint32_t tag) {
    return {
        kPrewarmSpirvMagic,
        0x00010300u,
        0x000D000Bu,
        32u,
        0u,
        0x00020011u,
        1u,
        tag
    };
}

size_t count_files_in_dir(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) {
        return 0u;
    }
    size_t count = 0u;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && !ec) {
            ++count;
        }
    }
    return count;
}

} // namespace

STRATUM_TEST(prewarm_cache_roundtrip_invalidation_and_corrupt_quarantine) {
    NvmeTempDir tmp("cache");
    const fs::path cache_dir = tmp.path / "prewarm";
    const PipelineCacheDeviceKey dev0 = make_test_device_key(0x10000001u, 0x10u);
    const uint64_t pstate = compute_pipeline_state_hash(false, true, true, 4u);
    const PrewarmCacheKey key0 = make_prewarm_cache_key(0xAAAABBBBCCCCDDDDULL, 0x1111222233334444ULL, pstate, dev0);

    PrewarmCacheEntry entry0{};
    entry0.spv_words = make_synthetic_spv(0x12345678u);
    entry0.pso_blob = {0xDEu, 0xADu, 0xBEu, 0xEFu, 0x01u, 0x02u, 0x03u, 0x04u};
    entry0.flags = 0u;

    // 1. Cold miss -> store -> warm disk load on fresh instance
    {
        PersistentPrewarmCache cache(PersistentPrewarmCacheConfig{cache_dir, 64u, 16ULL * 1024ULL * 1024ULL, true, true});
        auto miss = cache.lookup(key0);
        STRATUM_EXPECT_EQ(miss.status, PrewarmCacheStatus::Missing);
        STRATUM_EXPECT_FALSE(miss.ok());

        STRATUM_EXPECT_TRUE(cache.store(key0, entry0).has_value());
        STRATUM_EXPECT_TRUE(fs::is_regular_file(cache.entry_file_path(key0)));

        // Negative store checks
        PrewarmCacheEntry empty_e{};
        STRATUM_EXPECT_FALSE(cache.store(key0, empty_e).has_value());
        PrewarmCacheEntry bad_spv{};
        bad_spv.spv_words = {0xBAD00000u, 1u, 2u, 3u, 4u};
        STRATUM_EXPECT_FALSE(cache.store(key0, bad_spv).has_value());
    }

    {
        PersistentPrewarmCache warm_cache(PersistentPrewarmCacheConfig{cache_dir, 64u, 16ULL * 1024ULL * 1024ULL, true, true});
        auto hit = warm_cache.lookup(key0);
        STRATUM_EXPECT_TRUE(hit.ok());
        STRATUM_EXPECT_EQ(hit.status, PrewarmCacheStatus::Valid);
        STRATUM_EXPECT_TRUE(hit.entry == entry0);
        const PrewarmCacheStats st = warm_cache.stats();
        STRATUM_EXPECT_EQ(st.hits, 1ULL);
        STRATUM_EXPECT_EQ(st.misses, 0ULL);
        STRATUM_EXPECT_EQ(st.disk_loads, 1ULL);
        STRATUM_EXPECT_EQ(st.invalidations, 0ULL);
    }

    // 2. Driver version mismatch -> automatic invalidation + quarantine + clean rebuild
    {
        const PipelineCacheDeviceKey dev_drv_new = make_test_device_key(0x20000002u, 0x10u);
        const PrewarmCacheKey key_drv = make_prewarm_cache_key(
            key0.content_hash, key0.material_graph_hash, key0.pipeline_state_hash, dev_drv_new);
        PersistentPrewarmCache cache(PersistentPrewarmCacheConfig{cache_dir, 64u, 16ULL * 1024ULL * 1024ULL, true, true});
        auto res = cache.lookup(key_drv);
        STRATUM_EXPECT_EQ(res.status, PrewarmCacheStatus::DriverMismatch);
        STRATUM_EXPECT_TRUE(res.quarantined);
        STRATUM_EXPECT_TRUE(fs::is_regular_file(res.quarantined_path));
        STRATUM_EXPECT_FALSE(fs::exists(cache.entry_file_path(key_drv)));
        STRATUM_EXPECT_EQ(cache.stats().invalidations, 1ULL);
        STRATUM_EXPECT_EQ(cache.stats().quarantined, 1ULL);

        // Clean rebuild into the same slot
        STRATUM_EXPECT_TRUE(cache.store(key_drv, entry0).has_value());
        auto hit2 = cache.lookup(key_drv);
        STRATUM_EXPECT_TRUE(hit2.ok());
    }

    // 3. pipelineCacheUUID mismatch -> UuidMismatch + quarantine
    {
        const PipelineCacheDeviceKey dev_uuid_new = make_test_device_key(0x20000002u, 0x99u);
        const PrewarmCacheKey key_uuid = make_prewarm_cache_key(
            key0.content_hash, key0.material_graph_hash, key0.pipeline_state_hash, dev_uuid_new);
        PersistentPrewarmCache cache(PersistentPrewarmCacheConfig{cache_dir, 64u, 16ULL * 1024ULL * 1024ULL, true, true});
        auto res = cache.lookup(key_uuid);
        STRATUM_EXPECT_EQ(res.status, PrewarmCacheStatus::UuidMismatch);
        STRATUM_EXPECT_TRUE(res.quarantined);
        STRATUM_EXPECT_TRUE(cache.store(key_uuid, entry0).has_value());
    }

    // 4. ABI version mismatch -> AbiMismatch + quarantine
    {
        const PipelineCacheDeviceKey dev_uuid_new = make_test_device_key(0x20000002u, 0x99u);
        const PrewarmCacheKey key_abi = make_prewarm_cache_key(
            key0.content_hash, key0.material_graph_hash, key0.pipeline_state_hash,
            dev_uuid_new, kPrewarmCacheAbiVersion + 1u);
        PersistentPrewarmCache cache(PersistentPrewarmCacheConfig{cache_dir, 64u, 16ULL * 1024ULL * 1024ULL, true, true});
        auto res = cache.lookup(key_abi);
        STRATUM_EXPECT_EQ(res.status, PrewarmCacheStatus::AbiMismatch);
        STRATUM_EXPECT_TRUE(res.quarantined);
        STRATUM_EXPECT_TRUE(cache.store(key_abi, entry0).has_value());
    }

    // 5. Corrupt & truncated on-disk cache files -> CorruptOrTruncated + quarantine + clean rebuild
    {
        const PipelineCacheDeviceKey dev_uuid_new = make_test_device_key(0x20000002u, 0x99u);
        const PrewarmCacheKey key_abi = make_prewarm_cache_key(
            key0.content_hash, key0.material_graph_hash, key0.pipeline_state_hash,
            dev_uuid_new, kPrewarmCacheAbiVersion + 1u);
        PersistentPrewarmCache cache(PersistentPrewarmCacheConfig{cache_dir, 64u, 16ULL * 1024ULL * 1024ULL, true, true});
        const fs::path slot_path = cache.entry_file_path(key_abi);

        // Truncate file to 19 bytes
        {
            std::ofstream ofs(slot_path, std::ios::binary | std::ios::trunc);
            const char junk[19] = "STPW_TRUNCATED_BAD";
            ofs.write(junk, sizeof(junk));
        }
        auto trunc_res = cache.lookup(key_abi);
        STRATUM_EXPECT_EQ(trunc_res.status, PrewarmCacheStatus::CorruptOrTruncated);
        STRATUM_EXPECT_TRUE(trunc_res.quarantined);
        STRATUM_EXPECT_TRUE(count_files_in_dir(cache.quarantine_dir()) >= 4u);

        // Rebuild cleanly, then flip a payload byte to verify payload checksum rejection
        STRATUM_EXPECT_TRUE(cache.store(key_abi, entry0).has_value());
        auto blob = PersistentPrewarmCache::serialize_blob(key_abi, entry0);
        STRATUM_EXPECT_TRUE(blob.has_value());
        if (blob && blob->size() > kPrewarmCacheHeaderSize) {
            std::vector<uint8_t> tampered = *blob;
            tampered[tampered.size() - 1u] ^= 0x55u;
            auto bad_payload = PersistentPrewarmCache::deserialize_blob(tampered, key_abi);
            STRATUM_EXPECT_EQ(bad_payload.status, PrewarmCacheStatus::CorruptOrTruncated);

            std::vector<uint8_t> bad_hdr = *blob;
            bad_hdr[10u] ^= 0x01u;
            auto bad_hdr_res = PersistentPrewarmCache::deserialize_blob(bad_hdr, key_abi);
            STRATUM_EXPECT_EQ(bad_hdr_res.status, PrewarmCacheStatus::CorruptOrTruncated);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(prewarm_queue_priority_dedup_cancellation_and_superseding) {
    PipelinePrewarmQueue queue;
    queue.start(PipelinePrewarmQueueConfig{1u, 64u});

    std::atomic<bool> gate_open{false};
    std::atomic<bool> blocker_started{false};
    std::mutex order_mtx;
    std::vector<std::string> exec_order;

    // 1. Submit a blocking gate job so we can deterministically queue High/Normal/Low + dedup + cancel
    PrewarmJobRequest gate_req{};
    gate_req.material_id = 1ULL;
    gate_req.dedup_hash = 1001ULL;
    gate_req.priority = PrewarmPriority::High;
    gate_req.debug_name = "gate";
    gate_req.compile_fn = [&](const std::atomic<bool>& cancelled) -> Result<PrewarmJobArtifact> {
        blocker_started.store(true, std::memory_order_release);
        for (int i = 0; i < 500 && !gate_open.load(std::memory_order_acquire) &&
                        !cancelled.load(std::memory_order_acquire);
             ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        PrewarmJobArtifact a{};
        a.spv_words = make_synthetic_spv(1u);
        return a;
    };
    STRATUM_EXPECT_TRUE(queue.submit(std::move(gate_req)).accepted);

    for (int i = 0; i < 500 && !blocker_started.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    STRATUM_EXPECT_TRUE(blocker_started.load(std::memory_order_acquire));

    auto make_ordered_req = [&](uint64_t mid, uint64_t dhash, PrewarmPriority prio, std::string name) {
        PrewarmJobRequest r{};
        r.material_id = mid;
        r.dedup_hash = dhash;
        r.priority = prio;
        r.debug_name = name;
        r.compile_fn = [&order_mtx, &exec_order, name](const std::atomic<bool>& cancelled) -> Result<PrewarmJobArtifact> {
            if (cancelled.load(std::memory_order_acquire)) {
                return std::unexpected(make_error(ErrorCode::Internal, "cancelled"));
            }
            {
                std::lock_guard<std::mutex> lk(order_mtx);
                exec_order.push_back(name);
            }
            PrewarmJobArtifact a{};
            a.spv_words = make_synthetic_spv(2u);
            return a;
        };
        return r;
    };

    // Enqueue Low, Normal, High (plus duplicate of High and a cancelled job)
    const auto low_sub = queue.submit(make_ordered_req(10ULL, 100ULL, PrewarmPriority::Low, "low"));
    const auto norm_sub = queue.submit(make_ordered_req(11ULL, 110ULL, PrewarmPriority::Normal, "normal"));
    const auto high_sub = queue.submit(make_ordered_req(12ULL, 120ULL, PrewarmPriority::High, "high"));
    const auto high_dup = queue.submit(make_ordered_req(12ULL, 120ULL, PrewarmPriority::High, "high_dup"));
    const auto cancel_sub = queue.submit(make_ordered_req(13ULL, 130ULL, PrewarmPriority::High, "to_cancel"));

    STRATUM_EXPECT_TRUE(low_sub.accepted && !low_sub.deduplicated);
    STRATUM_EXPECT_TRUE(norm_sub.accepted && !norm_sub.deduplicated);
    STRATUM_EXPECT_TRUE(high_sub.accepted && !high_sub.deduplicated);
    STRATUM_EXPECT_TRUE(high_dup.accepted && high_dup.deduplicated);
    STRATUM_EXPECT_EQ(high_dup.job_id, high_sub.job_id);
    STRATUM_EXPECT_TRUE(queue.cancel_job(cancel_sub.job_id));

    // Hot-reload superseding: material 20 v1 superseded by v2 before starting!
    const auto sup_v1 = queue.submit(make_ordered_req(20ULL, 2001ULL, PrewarmPriority::Normal, "mat20_v1"));
    const auto sup_v2 = queue.submit(make_ordered_req(20ULL, 2002ULL, PrewarmPriority::Normal, "mat20_v2"));
    STRATUM_EXPECT_TRUE(sup_v2.material_generation > sup_v1.material_generation);

    // Negative failing job: must not break worker or subsequent jobs
    {
        PrewarmJobRequest fail_req{};
        fail_req.material_id = 30ULL;
        fail_req.dedup_hash = 3001ULL;
        fail_req.priority = PrewarmPriority::Low;
        fail_req.debug_name = "compile_error";
        fail_req.compile_fn = [](const std::atomic<bool>&) -> Result<PrewarmJobArtifact> {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Simulated glslc syntax error"));
        };
        STRATUM_EXPECT_TRUE(queue.submit(std::move(fail_req)).accepted);
    }

    gate_open.store(true, std::memory_order_release);
    STRATUM_EXPECT_TRUE(queue.wait_idle(5000u));

    std::vector<PrewarmCompletedJob> completed;
    (void)queue.poll_completed(completed);

    // Verify strict priority ordering: high -> normal -> mat20_v2 -> low (and NO to_cancel or mat20_v1!)
    STRATUM_EXPECT_EQ(exec_order.size(), 4u);
    if (exec_order.size() == 4u) {
        STRATUM_EXPECT_EQ(exec_order[0], std::string("high"));
        STRATUM_EXPECT_EQ(exec_order[1], std::string("normal"));
        STRATUM_EXPECT_EQ(exec_order[2], std::string("mat20_v2"));
        STRATUM_EXPECT_EQ(exec_order[3], std::string("low"));
    }

    const PrewarmQueueStats qs = queue.stats();
    STRATUM_EXPECT_EQ(qs.deduped, 1ULL);
    STRATUM_EXPECT_TRUE(qs.cancelled >= 2ULL);
    STRATUM_EXPECT_EQ(qs.failed, 1ULL);
    STRATUM_EXPECT_EQ(qs.completed, 5ULL); // gate + high + normal + mat20_v2 + low

    // Verify cancel_all() prevents post-completion resurrection AND cleans unpolled payloads!
    {
        std::atomic<uint64_t> cancel_payload_destroyed{0ULL};
        struct CancelPayload {
            std::atomic<uint64_t>* counter = nullptr;
            ~CancelPayload() noexcept {
                // Slow, like destroying a pipeline can be: the queue must not count as idle before this is done.
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                if (counter) counter->fetch_add(1ULL, std::memory_order_acq_rel);
            }
        };

        // Case A: Job finishes and sits in completed_ BEFORE cancel_all() is called.
        PrewarmJobRequest post_req{};
        post_req.material_id = 777ULL;
        post_req.dedup_hash = 7771ULL;
        post_req.priority = PrewarmPriority::High;
        post_req.debug_name = "mat777_pre_clear";
        post_req.compile_fn = [&cancel_payload_destroyed](const std::atomic<bool>&) -> Result<PrewarmJobArtifact> {
            PrewarmJobArtifact art{};
            art.spv_words = make_synthetic_spv(777u);
            auto pl = std::make_shared<CancelPayload>();
            pl->counter = &cancel_payload_destroyed;
            art.backend_object = std::move(pl);
            return art;
        };
        const auto post_sub = queue.submit(std::move(post_req));
        STRATUM_EXPECT_TRUE(post_sub.accepted);
        STRATUM_EXPECT_TRUE(queue.wait_idle(5000u));
        STRATUM_EXPECT_EQ(queue.completed_count(), 1u);

        // Case B: In-flight job racing with cancel_all() must NEVER resurrect & must destroy its payload.
        std::atomic<bool> inflight_entered{false};
        std::atomic<bool> inflight_release{false};
        PrewarmJobRequest race_req{};
        race_req.material_id = 778ULL;
        race_req.dedup_hash = 7781ULL;
        race_req.priority = PrewarmPriority::High;
        race_req.debug_name = "mat778_inflight";
        race_req.compile_fn = [&inflight_entered, &inflight_release, &cancel_payload_destroyed](
                                  const std::atomic<bool>&) -> Result<PrewarmJobArtifact> {
            inflight_entered.store(true, std::memory_order_release);
            for (int iter = 0; iter < 500 && !inflight_release.load(std::memory_order_acquire); ++iter) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            // Deliberately return a valid artifact even after cancel_all() to prove queue discards it!
            PrewarmJobArtifact art{};
            art.spv_words = make_synthetic_spv(778u);
            auto pl = std::make_shared<CancelPayload>();
            pl->counter = &cancel_payload_destroyed;
            art.backend_object = std::move(pl);
            return art;
        };
        const auto race_sub = queue.submit(std::move(race_req));
        STRATUM_EXPECT_TRUE(race_sub.accepted);
        for (int iter = 0; iter < 500 && !inflight_entered.load(std::memory_order_acquire); ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(inflight_entered.load(std::memory_order_acquire));

        queue.cancel_all();
        // Both generations bumped strictly past submitted generations, and completed_ flushed!
        STRATUM_EXPECT_TRUE(queue.latest_material_generation(777ULL) > post_sub.material_generation);
        STRATUM_EXPECT_TRUE(queue.latest_material_generation(778ULL) > race_sub.material_generation);
        STRATUM_EXPECT_EQ(queue.completed_count(), 0u);
        STRATUM_EXPECT_EQ(cancel_payload_destroyed.load(std::memory_order_acquire), 1ULL);

        inflight_release.store(true, std::memory_order_release);
        STRATUM_EXPECT_TRUE(queue.wait_idle(5000u));

        std::vector<PrewarmCompletedJob> after_cancel;
        (void)queue.poll_completed(after_cancel);
        for (const PrewarmCompletedJob& cj : after_cancel) {
            STRATUM_EXPECT_TRUE(cj.cancelled || cj.superseded);
            STRATUM_EXPECT_FALSE(cj.result.has_value());
        }
        STRATUM_EXPECT_EQ(cancel_payload_destroyed.load(std::memory_order_acquire), 2ULL);
    }

    // What a compile function holds on to is released before the queue counts as idle, too, whether it ran or not.
    {
        std::atomic<uint64_t> released{0ULL};
        struct Held {
            std::atomic<uint64_t>* counter = nullptr;
            explicit Held(std::atomic<uint64_t>* c) : counter(c) {}
            Held(const Held&) = delete;
            Held& operator=(const Held&) = delete;
            ~Held() {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                counter->fetch_add(1ULL, std::memory_order_acq_rel);
            }
        };
        std::atomic<bool> entered{false};
        std::atomic<bool> release{false};
        const auto submit_holder = [&](uint64_t material) {
            PrewarmJobRequest r{};
            r.material_id = material;
            r.dedup_hash = material * 10ULL;
            r.debug_name = "holder";
            r.compile_fn = [held = std::make_shared<Held>(&released), &entered, &release](
                               const std::atomic<bool>&) -> Result<PrewarmJobArtifact> {
                entered.store(true, std::memory_order_release);
                for (int i = 0; i < 500 && !release.load(std::memory_order_acquire); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                PrewarmJobArtifact a{};
                a.spv_words = make_synthetic_spv(3u);
                return a;
            };
            return queue.submit(std::move(r));
        };
        STRATUM_EXPECT_TRUE(submit_holder(900ULL).accepted);
        for (int i = 0; i < 500 && !entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto waiting = submit_holder(901ULL); // stays in the queue, because there is one worker
        STRATUM_EXPECT_TRUE(queue.cancel_job(waiting.job_id));
        release.store(true, std::memory_order_release);
        STRATUM_EXPECT_TRUE(queue.wait_idle(5000u));
        STRATUM_EXPECT_EQ(released.load(std::memory_order_acquire), 2ULL);
        // Alone in the queue: taking the next job from it cannot be what releases this one.
        STRATUM_EXPECT_TRUE(submit_holder(902ULL).accepted);
        STRATUM_EXPECT_TRUE(queue.wait_idle(5000u));
        STRATUM_EXPECT_EQ(released.load(std::memory_order_acquire), 3ULL);
    }

    queue.shutdown();
    STRATUM_EXPECT_FALSE(queue.is_running());
    // Shutdown must clear generation tracking cleanly for subsequent re-init.
    STRATUM_EXPECT_EQ(queue.latest_material_generation(777ULL), 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(prewarm_queue_mt_tsan_stress_and_raii_shutdown_safety) {
    NvmeTempDir tmp("tsan");
    PersistentPrewarmCache cache(PersistentPrewarmCacheConfig{
        tmp.path / "prewarm", 128u, 16ULL * 1024ULL * 1024ULL, true, true});
    const PipelineCacheDeviceKey dev = make_test_device_key(0x55667788u, 0x42u);

    std::atomic<uint64_t> payloads_created{0ULL};
    std::atomic<uint64_t> payloads_destroyed{0ULL};
    struct TrackedPayload {
        std::atomic<uint64_t>* counter = nullptr;
        uint32_t tag = 0u;
        ~TrackedPayload() noexcept {
            if (counter) {
                counter->fetch_add(1ULL, std::memory_order_acq_rel);
            }
        }
    };

    PipelinePrewarmQueue queue;
    queue.start(PipelinePrewarmQueueConfig{2u, 512u});

    constexpr uint32_t kProducers = 4u;
    constexpr uint32_t kJobsPerProducer = 40u;
    std::vector<std::thread> producers;
    producers.reserve(kProducers);

    for (uint32_t p = 0u; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            for (uint32_t j = 0u; j < kJobsPerProducer; ++j) {
                const uint64_t mat_id = static_cast<uint64_t>((j % 8u) + 1u);
                const uint64_t content_h = hash_combine(0x9E3779B97F4A7C15ULL, j % 4u);
                const uint64_t pstate_h = compute_pipeline_state_hash(false, true, true, 4u);
                const PrewarmCacheKey ck = make_prewarm_cache_key(content_h, mat_id, pstate_h, dev);

                PrewarmJobRequest req{};
                req.material_id = mat_id;
                req.dedup_hash = hash_combine(content_h, pstate_h);
                req.priority = static_cast<PrewarmPriority>(j % 3u);
                req.debug_name = std::format("mt_{}_{}", p, j);
                req.compile_fn = [&cache, ck, &payloads_created, &payloads_destroyed, tag = p * 1000u + j](
                                     const std::atomic<bool>& cancelled) -> Result<PrewarmJobArtifact> {
                    if (cancelled.load(std::memory_order_acquire)) {
                        return std::unexpected(make_error(ErrorCode::Internal, "cancelled"));
                    }
                    PrewarmCacheLoadResult lres = cache.lookup(ck);
                    std::vector<uint32_t> spv;
                    bool hit = false;
                    if (lres.ok()) {
                        spv = std::move(lres.entry.spv_words);
                        hit = true;
                    } else {
                        spv = make_synthetic_spv(tag + 100u);
                        PrewarmCacheEntry e{};
                        e.spv_words = spv;
                        e.pso_blob = {1u, 2u, 3u, 4u};
                        (void)cache.store(ck, e);
                    }
                    auto pl = std::make_shared<TrackedPayload>();
                    pl->counter = &payloads_destroyed;
                    pl->tag = tag;
                    payloads_created.fetch_add(1ULL, std::memory_order_acq_rel);

                    PrewarmJobArtifact art{};
                    art.spv_words = std::move(spv);
                    art.cache_hit = hit;
                    art.backend_object = std::move(pl);
                    return art;
                };
                const auto sub = queue.submit(std::move(req));
                if (sub.accepted && (j % 11u == 0u)) {
                    (void)queue.cancel_job(sub.job_id);
                }
            }
        });
    }

    // Concurrent consumer polling while producers are active
    std::atomic<bool> producers_done{false};
    std::atomic<uint64_t> polled_total{0ULL};
    std::thread consumer([&]() {
        for (int iter = 0; iter < 2000; ++iter) {
            std::vector<PrewarmCompletedJob> batch;
            const size_t n = queue.poll_completed(batch, 16u);
            polled_total.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
            (void)queue.stats();
            if (producers_done.load(std::memory_order_acquire) && queue.pending_count() == 0u && n == 0u) {
                break;
            }
            if (n == 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    });

    for (std::thread& t : producers) {
        t.join();
    }
    producers_done.store(true, std::memory_order_release);
    STRATUM_EXPECT_TRUE(queue.wait_idle(10000u));
    consumer.join();

    // Deterministic warm-cache pass across all 8 keys after MT stress wave completes
    // (guarantees warm cache hits regardless of TSan/CI thread scheduling speed).
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint64_t mat_id = static_cast<uint64_t>(j + 1u);
        const uint64_t content_h = hash_combine(0x9E3779B97F4A7C15ULL, j % 4u);
        const uint64_t pstate_h = compute_pipeline_state_hash(false, true, true, 4u);
        const PrewarmCacheKey ck = make_prewarm_cache_key(content_h, mat_id, pstate_h, dev);

        PrewarmJobRequest req{};
        req.material_id = mat_id;
        req.dedup_hash = hash_combine(content_h, pstate_h);
        req.priority = PrewarmPriority::High;
        req.debug_name = std::format("mt_warm_{}", j);
        req.compile_fn = [&cache, ck, &payloads_created, &payloads_destroyed, j](
                             const std::atomic<bool>& cancelled) -> Result<PrewarmJobArtifact> {
            if (cancelled.load(std::memory_order_acquire)) {
                return std::unexpected(make_error(ErrorCode::Internal, "cancelled"));
            }
            PrewarmCacheLoadResult lres = cache.lookup(ck);
            std::vector<uint32_t> spv;
            bool hit = false;
            if (lres.ok()) {
                spv = std::move(lres.entry.spv_words);
                hit = true;
            } else {
                spv = make_synthetic_spv(9000u + j);
                PrewarmCacheEntry e{};
                e.spv_words = spv;
                e.pso_blob = {1u, 2u, 3u, 4u};
                (void)cache.store(ck, e);
            }
            auto pl = std::make_shared<TrackedPayload>();
            pl->counter = &payloads_destroyed;
            pl->tag = 9000u + j;
            payloads_created.fetch_add(1ULL, std::memory_order_acq_rel);

            PrewarmJobArtifact art{};
            art.spv_words = std::move(spv);
            art.cache_hit = hit;
            art.backend_object = std::move(pl);
            return art;
        };
        (void)queue.submit(std::move(req));
    }
    STRATUM_EXPECT_TRUE(queue.wait_idle(10000u));

    // Intentionally leave some completed items unpolled and verify shutdown() cleanly destroys ALL payloads!
    queue.shutdown();
    STRATUM_EXPECT_EQ(payloads_created.load(std::memory_order_acquire),
                      payloads_destroyed.load(std::memory_order_acquire));
    STRATUM_EXPECT_TRUE(payloads_created.load(std::memory_order_acquire) > 0ULL);
    STRATUM_EXPECT_TRUE(cache.stats().hits > 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(hitch_telemetry_frame_capture_and_mcp_json_exposure) {
    FrameHitchTracker tracker(33.33);
    for (int i = 0; i < 988; ++i) {
        tracker.record_frame_ms(8.0);
    }
    for (int i = 0; i < 10; ++i) {
        tracker.record_frame_ms(20.0);
    }
    tracker.record_frame_ms(50.0);
    tracker.record_frame_ms(85.0);
    tracker.record_main_thread_compile(1.25, false);
    tracker.record_main_thread_compile(14.5, true);

    PipelineHitchStats st{};
    tracker.populate_stats(st);
    st.cache_hits = 12ULL;
    st.cache_misses = 3ULL;
    st.cache_invalidations = 1ULL;
    st.async_jobs_submitted = 4ULL;
    st.async_jobs_completed = 3ULL;
    st.async_jobs_failed = 1ULL;
    st.fallback_draws_while_compiling = 5ULL;
    st.total_bg_compile_ms = 27.5;

    STRATUM_EXPECT_EQ(st.total_frames_recorded, 1000ULL);
    STRATUM_EXPECT_EQ(st.hitch_count, 2ULL);
    STRATUM_EXPECT_EQ(st.sync_compile_stalls, 1ULL);
    STRATUM_EXPECT_NEAR(st.max_main_thread_compile_ms, 14.5, 1e-6);
    STRATUM_EXPECT_TRUE(st.p99_frame_ms >= 19.9);
    STRATUM_EXPECT_TRUE(st.p999_frame_ms >= 49.0);
    STRATUM_EXPECT_NEAR(st.cache_hit_rate(), 0.8, 1e-6);

    // Verify FrameDebugCapture JSON serialization exposes every required PipelineHitchStats field
    core::FrameDebugCapture cap{};
    cap.frame_index = 42ULL;
    cap.backend = "software";
    cap.gpu_name = "CPU";
    cap.width = 320u;
    cap.height = 180u;
    cap.pipeline_hitch = st;
    const std::string cap_json = core::frame_debug_capture_to_json(cap);
    auto parsed_cap = scene::parse_json(cap_json);
    STRATUM_EXPECT_TRUE(parsed_cap.has_value());
    if (parsed_cap) {
        const auto* ph = parsed_cap->find("pipeline_hitch");
        STRATUM_EXPECT_TRUE(ph && ph->is_object());
        if (ph && ph->is_object()) {
            for (const char* field : {
                     "cache_hits", "cache_misses", "cache_invalidations",
                     "async_jobs_submitted", "async_jobs_completed", "async_jobs_failed",
                     "fallback_draws_while_compiling", "sync_compile_stalls",
                     "max_main_thread_compile_ms", "total_bg_compile_ms",
                     "p99_frame_ms", "p999_frame_ms", "hitch_count"
                 }) {
                STRATUM_EXPECT_TRUE(ph->find(field) != nullptr);
            }
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("cache_hits")->number_val), 12ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("hitch_count")->number_val), 2ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("sync_compile_stalls")->number_val), 1ULL);
        }
    }

    // Verify MCP profiler.capture exposes pipeline_hitch cleanly in pure-CPU mode
    {
        mcp::AuthoringSession session;
        STRATUM_EXPECT_TRUE(session.init().has_value());
        scene::SceneDocument doc{};
        doc.name = "PrewarmTelemetryScene";
        STRATUM_EXPECT_TRUE(session.load_scene_document(doc).has_value());

        scene::JsonValue args = scene::JsonValue::make_object();
        args.set("frames", uint64_t{5u});
        args.set("include_gpu", false);
        auto prof_res = session.call_tool("profiler.capture", args);
        STRATUM_EXPECT_TRUE(prof_res.has_value());
        if (prof_res) {
            const auto* ph = prof_res->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            if (ph && ph->is_object()) {
                STRATUM_EXPECT_TRUE(ph->find("p99_frame_ms") != nullptr);
                STRATUM_EXPECT_TRUE(ph->find("p999_frame_ms") != nullptr);
                STRATUM_EXPECT_TRUE(ph->find("hitch_count") != nullptr);
                STRATUM_EXPECT_TRUE(ph->find("sync_compile_stalls") != nullptr);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("total_frames_recorded")->number_val), 5ULL);
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

#if defined(STRATUM_CLI_PATH)
#if !defined(STRATUM_NO_VULKAN)
// Asks the CLI itself whether this machine has a usable Vulkan driver.
bool cli_reports_vulkan_driver(const fs::path& cli_exe) {
    std::string out;
    const auto rc = core::os_run_process(cli_exe, {"info", "--backends", "--json"}, &out);
    STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
    const size_t pos = out.find('{');
    const auto info = scene::parse_json(pos != std::string::npos ? std::string_view(out).substr(pos) : std::string_view(out));
    const auto* backends = (info && info->is_object()) ? info->find("backends") : nullptr;
    STRATUM_EXPECT_TRUE(backends && backends->is_array());
    if (!backends || !backends->is_array()) return false;
    for (const scene::JsonValue& b : backends->array_val) {
        const auto* name = b.find("name");
        const auto* available = b.find("runtime_available");
        if (name && name->string_val == "vulkan") return available && available->bool_val;
    }
    return false;
}
#endif

STRATUM_TEST(cli_prewarm_cache_cpu_and_structured_json_errors) {
    NvmeTempDir tmp("cli");
    const fs::path cli_exe(STRATUM_CLI_PATH);
    if (!fs::is_regular_file(cli_exe)) {
        return;
    }

    // 1. Negative: missing --scene/--dir with --json MUST emit clean structured JSON error!
    {
        std::string out;
        auto rc = core::os_run_process(cli_exe, {"prewarm-cache", "--json"}, &out);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
        auto pj = scene::parse_json(out);
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj && pj->is_object()) {
            STRATUM_EXPECT_TRUE(pj->find("passed") && !pj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(pj->find("error_code") && pj->find("error_code")->is_string());
            STRATUM_EXPECT_TRUE(pj->find("error") && pj->find("error")->is_string());
        }
    }

    // 2. Negative: nonexistent --scene with --json MUST fail with NotFound JSON error
    {
        std::string out;
        auto rc = core::os_run_process(
            cli_exe, {"prewarm-cache", "--scene", (tmp.path / "missing.stscene").string(), "--json"}, &out);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
        auto pj = scene::parse_json(out);
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj && pj->is_object()) {
            STRATUM_EXPECT_TRUE(pj->find("passed") && !pj->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(pj->find("error_code")->string_val, std::string("NotFound"));
        }
    }

#if defined(STRATUM_NO_VULKAN)
    // 2b. CPU-only negative: --gpu and --sync-validation MUST fail cleanly with Unsupported JSON error (exit 2)
    {
        const fs::path dummy_dir = tmp.path / "cpu_gpu_neg";
        std::error_code ec;
        fs::create_directories(dummy_dir, ec);
        for (const auto& flag_pair : std::vector<std::vector<std::string>>{
                 {"prewarm-cache", "--dir", dummy_dir.string(), "--gpu", "0", "--json"},
                 {"prewarm-cache", "--dir", dummy_dir.string(), "--sync-validation", "--json"}}) {
            std::string out;
            auto rc = core::os_run_process(cli_exe, flag_pair, &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 2);
            auto pj = scene::parse_json(out);
            STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
            if (pj && pj->is_object()) {
                STRATUM_EXPECT_TRUE(pj->find("passed") && !pj->find("passed")->bool_val);
                STRATUM_EXPECT_EQ(pj->find("error_code")->string_val, std::string("Unsupported"));
            }
        }
    }
#endif

    // 3. Positive: create a valid .stmat inside a temp dir, run prewarm-cache --verify-warm --strict --json
    const fs::path mat_dir = tmp.path / "materials";
    const fs::path cache_dir = tmp.path / "cache";
    const fs::path mat_path = mat_dir / "test_prewarm.stmat";
    {
        scene::MaterialGraph g = scene::make_default_material_graph("PrewarmCliMat");
        STRATUM_EXPECT_TRUE(scene::save_stmat(mat_path, g).has_value());
    }

    {
        std::string out;
        auto rc = core::os_run_process(
            cli_exe,
            {
                "prewarm-cache",
                "--dir", mat_dir.string(),
                "--cache-dir", cache_dir.string(),
                "--verify-warm",
                "--strict",
                "--json"
            },
            &out);
#if defined(STRATUM_NO_VULKAN)
        bool can_prewarm = true; // not const, because MSVC warns about conditions that are constant
#else
        // A full build prewarms on a Vulkan device. Without a driver the command has to fail and say why.
        const bool can_prewarm = cli_reports_vulkan_driver(cli_exe);
#endif
        if (can_prewarm && (!rc.has_value() || *rc != 0)) {
            std::fprintf(stderr, "stratum prewarm-cache failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && (*rc == 0) == can_prewarm);
        // core::os_run_process merges stderr logs ahead of stdout JSON; slice from first '{'.
        std::string_view jsv(out);
        if (const size_t pos = jsv.find('{'); pos != std::string_view::npos) {
            jsv = jsv.substr(pos);
        }
        auto pj = scene::parse_json(jsv);
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj && pj->is_object() && !can_prewarm) {
            STRATUM_EXPECT_TRUE(pj->find("passed") && !pj->find("passed")->bool_val);
            const auto* errs = pj->find("errors");
            STRATUM_EXPECT_TRUE(errs && errs->is_array() && !errs->array_val.empty() &&
                                errs->array_val[0].string_val.starts_with("Renderer init failed: "));
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(pj->find("live_bytes")->number_val), 0ULL);
        } else if (pj && pj->is_object()) {
            STRATUM_EXPECT_TRUE(pj->find("passed") && pj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(pj->find("warm_verified") && pj->find("warm_verified")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(pj->find("materials_discovered")->number_val), 1ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(pj->find("live_bytes")->number_val), 0ULL);
            const auto* p2 = pj->find("pass2");
            STRATUM_EXPECT_TRUE(p2 && p2->is_object());
            if (p2 && p2->is_object()) {
                const auto* p2h = p2->find("pipeline_hitch");
                STRATUM_EXPECT_TRUE(p2h && p2h->is_object());
                if (p2h && p2h->is_object()) {
                    STRATUM_EXPECT_TRUE(static_cast<uint64_t>(p2h->find("cache_hits")->number_val) >= 1ULL);
                    STRATUM_EXPECT_EQ(static_cast<uint64_t>(p2h->find("cache_misses")->number_val), 0ULL);
                }
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}
#endif

int main() {
    return stratum::test::run_all_tests();
}
