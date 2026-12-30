#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/rhi/pipeline_cache.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace stratum::rhi {

// Re-export pure-CPU hitch telemetry struct into stratum::rhi.
using PipelineHitchStats = core::PipelineHitchStats;

// Little-endian magic bytes 'S','T','P','W' (Stratum Prewarm Pipeline Cache)
inline constexpr uint32_t kPrewarmCacheMagic = 0x57505453u;
inline constexpr uint32_t kPrewarmCacheFormatVersion = 1u;
inline constexpr uint32_t kPrewarmCacheAbiVersion = 1u;
inline constexpr size_t kPrewarmCacheHeaderSize = 128u;
inline constexpr uint64_t kMaxPrewarmCachePayloadBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kPrewarmSpirvMagic = 0x07230203u;

// Complete versioned cache key: invalidates cleanly on ANY content, material graph,
// pipeline state, GPU vendor/device/driver, pipelineCacheUUID, or ABI change.
struct PrewarmCacheKey {
    uint64_t content_hash = 0ULL;
    uint64_t material_graph_hash = 0ULL;
    uint64_t pipeline_state_hash = 0ULL;
    uint32_t vk_vendor_id = 0u;
    uint32_t vk_device_id = 0u;
    uint32_t vk_driver_version = 0u;
    std::array<uint8_t, kPipelineCacheUuidSize> pipeline_cache_uuid{};
    uint32_t abi_version = kPrewarmCacheAbiVersion;

    [[nodiscard]] bool operator==(const PrewarmCacheKey&) const noexcept = default;
};

struct PrewarmCacheKeyHash {
    [[nodiscard]] size_t operator()(const PrewarmCacheKey& key) const noexcept;
};

[[nodiscard]] uint64_t compute_pipeline_state_hash(
    bool alpha_blend,
    bool bindless_textures,
    bool nextgen_outputs,
    uint32_t attachment_layout_tag = 0u) noexcept;

[[nodiscard]] PrewarmCacheKey make_prewarm_cache_key(
    uint64_t content_hash,
    uint64_t material_graph_hash,
    uint64_t pipeline_state_hash,
    const PipelineCacheDeviceKey& device_key,
    uint32_t abi_version = kPrewarmCacheAbiVersion) noexcept;

enum class PrewarmCacheStatus : uint8_t {
    Valid = 0,
    Missing,
    CorruptOrTruncated,
    DriverMismatch,
    UuidMismatch,
    AbiMismatch,
    KeyMismatch,
    IoError
};

[[nodiscard]] constexpr std::string_view to_string(PrewarmCacheStatus status) noexcept {
    switch (status) {
        case PrewarmCacheStatus::Valid: return "valid";
        case PrewarmCacheStatus::Missing: return "missing";
        case PrewarmCacheStatus::CorruptOrTruncated: return "corrupt_or_truncated";
        case PrewarmCacheStatus::DriverMismatch: return "driver_mismatch";
        case PrewarmCacheStatus::UuidMismatch: return "uuid_mismatch";
        case PrewarmCacheStatus::AbiMismatch: return "abi_mismatch";
        case PrewarmCacheStatus::KeyMismatch: return "key_mismatch";
        case PrewarmCacheStatus::IoError: return "io_error";
    }
    return "unknown";
}

struct PrewarmCacheEntry {
    std::vector<uint32_t> spv_words;
    std::vector<uint8_t> pso_blob;
    uint32_t flags = 0u; // bit 0: alpha_blend

    [[nodiscard]] bool operator==(const PrewarmCacheEntry&) const noexcept = default;
};

struct PrewarmCacheLoadResult {
    PrewarmCacheStatus status = PrewarmCacheStatus::Missing;
    PrewarmCacheKey disk_key{};
    PrewarmCacheEntry entry{};
    bool quarantined = false;
    std::filesystem::path quarantined_path;
    std::string diagnostic;

    [[nodiscard]] bool ok() const noexcept {
        return status == PrewarmCacheStatus::Valid;
    }
};

struct PersistentPrewarmCacheConfig {
    std::filesystem::path cache_dir;
    size_t max_memory_entries = 256u;
    uint64_t max_memory_bytes = 64ULL * 1024ULL * 1024ULL;
    bool enable_disk_persistence = true;
    bool quarantine_corrupt_entries = true;
};

struct PrewarmCacheStats {
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t invalidations = 0ULL;
    uint64_t quarantined = 0ULL;
    uint64_t disk_loads = 0ULL;
    uint64_t disk_writes = 0ULL;
    uint64_t memory_entries = 0ULL;
    uint64_t memory_bytes = 0ULL;
};

// Thread-safe versioned persistent disk + LRU memory cache for compiled SPIR-V & PSO blobs
// (STPW binary format, atomic durable writes, strict driver/UUID/ABI invalidation, quarantine).
// Pure CPU: zero Vulkan/GL/SDL3 link dependencies, 100% TSan-clean.
class PersistentPrewarmCache {
public:
    PersistentPrewarmCache() = default;
    explicit PersistentPrewarmCache(PersistentPrewarmCacheConfig cfg);
    ~PersistentPrewarmCache() = default;

    PersistentPrewarmCache(const PersistentPrewarmCache&) = delete;
    PersistentPrewarmCache& operator=(const PersistentPrewarmCache&) = delete;

    void configure(PersistentPrewarmCacheConfig cfg);
    [[nodiscard]] PersistentPrewarmCacheConfig config() const;
    [[nodiscard]] std::filesystem::path quarantine_dir() const;
    [[nodiscard]] std::filesystem::path entry_file_path(const PrewarmCacheKey& key) const;

    [[nodiscard]] PrewarmCacheLoadResult lookup(const PrewarmCacheKey& key);
    [[nodiscard]] Status store(const PrewarmCacheKey& key, const PrewarmCacheEntry& entry);
    void invalidate(const PrewarmCacheKey& key, bool remove_from_disk = true);
    void clear(bool clear_disk = false);
    void reset_stats();
    [[nodiscard]] PrewarmCacheStats stats() const;

    // Low-level STPW binary codec (public for direct unit/corruption/fuzz tests).
    [[nodiscard]] static Result<std::vector<uint8_t>> serialize_blob(
        const PrewarmCacheKey& key,
        const PrewarmCacheEntry& entry);
    [[nodiscard]] static PrewarmCacheLoadResult deserialize_blob(
        std::span<const uint8_t> blob,
        const PrewarmCacheKey& expected_key);

private:
    struct MemorySlot {
        PrewarmCacheEntry entry{};
        uint64_t approx_bytes = 0ULL;
        std::list<PrewarmCacheKey>::iterator lru_it{};
    };

    void evict_memory_locked() noexcept;
    void insert_memory_locked(const PrewarmCacheKey& key, MemorySlot&& slot);
    [[nodiscard]] static std::filesystem::path compute_entry_path(
        const std::filesystem::path& cache_dir,
        const PrewarmCacheKey& key);

    mutable std::mutex mutex_;
    PersistentPrewarmCacheConfig config_{};
    std::list<PrewarmCacheKey> lru_order_;
    std::unordered_map<PrewarmCacheKey, MemorySlot, PrewarmCacheKeyHash> entries_;
    PrewarmCacheStats stats_{};
};

// Bounded O(1)-memory frame-time & hitch tracker (P99, P99.9, hitch_count, sync stalls).
class FrameHitchTracker {
public:
    static constexpr size_t kMaxWindowSamples = 4096u;

    explicit FrameHitchTracker(double hitch_threshold_ms = 33.33) noexcept;

    void set_hitch_threshold_ms(double threshold_ms) noexcept;
    [[nodiscard]] double hitch_threshold_ms() const noexcept;

    void record_frame_ms(double frame_ms) noexcept;
    void record_main_thread_compile(double compile_ms, bool is_sync_stall) noexcept;
    void reset() noexcept;

    void populate_stats(PipelineHitchStats& out) const noexcept;

private:
    mutable std::mutex mutex_;
    std::array<double, kMaxWindowSamples> ring_{};
    size_t write_cursor_ = 0u;
    size_t sample_count_ = 0u;
    uint64_t total_frames_ = 0ULL;
    uint64_t hitch_count_ = 0ULL;
    uint64_t sync_compile_stalls_ = 0ULL;
    double max_main_thread_compile_ms_ = 0.0;
    double hitch_threshold_ms_ = 33.33;
};

enum class PrewarmPriority : uint8_t {
    High = 0,
    Normal = 1,
    Low = 2
};

struct PrewarmJobArtifact {
    std::vector<uint32_t> spv_words;
    std::vector<uint8_t> pso_blob;
    bool cache_hit = false;
    bool cache_invalidated = false;
    bool cache_quarantined = false;
    // Optional opaque backend payload (e.g. Vulkan VkPipeline + local VkPipelineCache)
    // with RAII custom deleter so unconsumed/cancelled jobs leak zero GPU handles.
    std::shared_ptr<void> backend_object;
};

struct PrewarmJobRequest {
    uint64_t material_id = 0ULL;
    uint64_t dedup_hash = 0ULL;
    PrewarmPriority priority = PrewarmPriority::Normal;
    bool alpha_blend = false;
    std::string debug_name;
    // Executed on background worker thread. Must respect `cancelled.load(memory_order_acquire)`.
    std::function<Result<PrewarmJobArtifact>(const std::atomic<bool>& cancelled)> compile_fn;
};

struct PrewarmSubmitResult {
    uint64_t job_id = 0ULL;
    uint64_t material_generation = 0ULL;
    bool accepted = false;
    bool deduplicated = false;
};

struct PrewarmCompletedJob {
    uint64_t job_id = 0ULL;
    uint64_t material_id = 0ULL;
    uint64_t dedup_hash = 0ULL;
    uint64_t material_generation = 0ULL;
    bool alpha_blend = false;
    bool cancelled = false;
    bool superseded = false;
    double bg_compile_ms = 0.0;
    std::string debug_name;
    Result<PrewarmJobArtifact> result = std::unexpected(make_error(ErrorCode::Internal, "uninitialized"));
};

struct PipelinePrewarmQueueConfig {
    uint32_t worker_threads = 1u;
    size_t max_queued_jobs = 512u;
};

struct PrewarmQueueStats {
    uint64_t submitted = 0ULL;
    uint64_t completed = 0ULL;
    uint64_t failed = 0ULL;
    uint64_t deduped = 0ULL;
    uint64_t cancelled = 0ULL;
    uint64_t pending = 0ULL;
    uint64_t in_flight = 0ULL;
    double total_bg_compile_ms = 0.0;
};

// Portable C++23 async background compilation queue using ONLY std::thread + std::mutex +
// std::condition_variable (NO std::jthread, NO std::timed_mutex — 100% TSan-clean and
// Linux/macOS/Windows portable).
class PipelinePrewarmQueue {
public:
    PipelinePrewarmQueue() = default;
    ~PipelinePrewarmQueue() noexcept;

    PipelinePrewarmQueue(const PipelinePrewarmQueue&) = delete;
    PipelinePrewarmQueue& operator=(const PipelinePrewarmQueue&) = delete;

    void start(PipelinePrewarmQueueConfig cfg = {});
    void shutdown() noexcept;
    [[nodiscard]] bool is_running() const noexcept;

    [[nodiscard]] PrewarmSubmitResult submit(PrewarmJobRequest req);
    bool cancel_job(uint64_t job_id);
    uint32_t cancel_material(uint64_t material_id);
    void cancel_all();

    // Non-blocking drain of completed jobs onto caller's vector.
    size_t poll_completed(std::vector<PrewarmCompletedJob>& out, size_t max_count = 0u);

    // Explicit synchronous drain (timeout_ms == 0 waits until all queued & in-flight jobs finish).
    // Returns true if queue became idle, false if timed out.
    bool wait_idle(uint32_t timeout_ms = 0u);

    [[nodiscard]] size_t pending_count() const;
    [[nodiscard]] size_t completed_count() const;
    [[nodiscard]] uint64_t latest_material_generation(uint64_t material_id) const;
    [[nodiscard]] PrewarmQueueStats stats() const;
    void reset_stats();

private:
    struct DedupKey {
        uint64_t material_id = 0ULL;
        uint64_t dedup_hash = 0ULL;
        bool operator==(const DedupKey&) const noexcept = default;
    };

    struct DedupKeyHash {
        size_t operator()(const DedupKey& k) const noexcept;
    };

    struct QueuedJob {
        uint64_t job_id = 0ULL;
        uint64_t submit_seq = 0ULL;
        uint64_t material_id = 0ULL;
        uint64_t dedup_hash = 0ULL;
        uint64_t material_generation = 0ULL;
        PrewarmPriority priority = PrewarmPriority::Normal;
        bool alpha_blend = false;
        std::string debug_name;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        std::function<Result<PrewarmJobArtifact>(const std::atomic<bool>&)> compile_fn;
    };

    struct JobHigherPriority {
        bool operator()(const std::shared_ptr<QueuedJob>& a,
                        const std::shared_ptr<QueuedJob>& b) const noexcept {
            const uint8_t pa = static_cast<uint8_t>(a->priority);
            const uint8_t pb = static_cast<uint8_t>(b->priority);
            if (pa != pb) {
                return pa > pb; // lower numeric value == higher priority
            }
            return a->submit_seq > b->submit_seq; // FIFO tie-break
        }
    };

    struct ActiveJobRecord {
        uint64_t job_id = 0ULL;
        uint64_t material_id = 0ULL;
        uint64_t dedup_hash = 0ULL;
        uint64_t material_generation = 0ULL;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        bool counted_cancelled = false;
    };

    void worker_loop();

    mutable std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_idle_;
    std::vector<std::thread> workers_;
    PipelinePrewarmQueueConfig config_{};
    bool running_ = false;
    bool stopping_ = false;

    uint64_t next_job_id_ = 1ULL;
    uint64_t next_submit_seq_ = 1ULL;

    std::priority_queue<std::shared_ptr<QueuedJob>,
                        std::vector<std::shared_ptr<QueuedJob>>,
                        JobHigherPriority> queue_;
    std::deque<PrewarmCompletedJob> completed_;
    std::unordered_map<uint64_t, ActiveJobRecord> active_by_id_;
    std::unordered_map<DedupKey, uint64_t, DedupKeyHash> active_by_dedup_;
    std::unordered_map<uint64_t, uint64_t> material_latest_gen_;

    uint64_t pending_live_jobs_ = 0ULL;
    uint64_t in_flight_jobs_ = 0ULL;
    PrewarmQueueStats stats_{};
};

} // namespace stratum::rhi
