#pragma once

#include "stratum/core/frame_debugger.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::assets {

enum class AssetKind : uint8_t {
    Mesh = 0,
    Texture = 1,
};

[[nodiscard]] constexpr std::string_view to_string(AssetKind kind) noexcept {
    switch (kind) {
        case AssetKind::Mesh:    return "mesh";
        case AssetKind::Texture: return "texture";
    }
    return "mesh";
}

enum class ResidencyState : uint8_t {
    Unloaded = 0,
    Queued = 1,
    Streaming = 2,
    Resident = 3,
    Pinned = 4,
    Evicting = 5,
};

[[nodiscard]] constexpr std::string_view to_string(ResidencyState state) noexcept {
    switch (state) {
        case ResidencyState::Unloaded:  return "Unloaded";
        case ResidencyState::Queued:    return "Queued";
        case ResidencyState::Streaming: return "Streaming";
        case ResidencyState::Resident:  return "Resident";
        case ResidencyState::Pinned:    return "Pinned";
        case ResidencyState::Evicting:  return "Evicting";
    }
    return "Unloaded";
}

struct AssetKey {
    uint64_t id = 0ULL;
    AssetKind kind = AssetKind::Mesh;

    constexpr bool operator==(const AssetKey&) const noexcept = default;
};

struct AssetKeyHash {
    [[nodiscard]] size_t operator()(const AssetKey& key) const noexcept {
        const uint64_t mixed = key.id ^ (static_cast<uint64_t>(key.kind) * 0x9E3779B97F4A7C15ULL);
        return static_cast<size_t>(mixed ^ (mixed >> 33u));
    }
};

// Default config is unlimited (0 budgets) so existing tests and benchmarks never regress.
struct ResidencyBudgetConfig {
    uint64_t cpu_soft_budget_bytes = 0ULL;
    uint64_t cpu_hard_budget_bytes = 0ULL;
    uint64_t gpu_soft_budget_bytes = 0ULL;
    uint64_t gpu_hard_budget_bytes = 0ULL;
    uint32_t max_async_loads_in_flight = 0u; // 0 = unlimited
    uint32_t max_evictions_per_frame = 16u;  // soft-budget cap per frame (0 = unlimited); hard budget evicts aggressively
    uint32_t min_frames_before_evict = 2u;   // grace frames under soft budget (bypassed above hard budget)
    uint32_t thrash_window_frames = 30u;     // evict -> reload within this window increments thrash_warnings

    [[nodiscard]] constexpr bool has_cpu_budget() const noexcept {
        return cpu_soft_budget_bytes > 0ULL || cpu_hard_budget_bytes > 0ULL;
    }

    [[nodiscard]] constexpr bool has_gpu_budget() const noexcept {
        return gpu_soft_budget_bytes > 0ULL || gpu_hard_budget_bytes > 0ULL;
    }

    [[nodiscard]] constexpr bool has_any_budget() const noexcept {
        return has_cpu_budget() || has_gpu_budget();
    }

    [[nodiscard]] constexpr uint64_t effective_cpu_soft() const noexcept {
        if (cpu_soft_budget_bytes > 0ULL && cpu_hard_budget_bytes > 0ULL) {
            return cpu_soft_budget_bytes < cpu_hard_budget_bytes
                ? cpu_soft_budget_bytes
                : cpu_hard_budget_bytes;
        }
        return cpu_soft_budget_bytes > 0ULL ? cpu_soft_budget_bytes : cpu_hard_budget_bytes;
    }

    [[nodiscard]] constexpr uint64_t effective_cpu_hard() const noexcept {
        return cpu_hard_budget_bytes;
    }

    [[nodiscard]] constexpr uint64_t effective_gpu_soft() const noexcept {
        if (gpu_soft_budget_bytes > 0ULL && gpu_hard_budget_bytes > 0ULL) {
            return gpu_soft_budget_bytes < gpu_hard_budget_bytes
                ? gpu_soft_budget_bytes
                : gpu_hard_budget_bytes;
        }
        return gpu_soft_budget_bytes > 0ULL ? gpu_soft_budget_bytes : gpu_hard_budget_bytes;
    }

    [[nodiscard]] constexpr uint64_t effective_gpu_hard() const noexcept {
        return gpu_hard_budget_bytes;
    }
};

struct AssetSourceDesc {
    AssetKind kind = AssetKind::Mesh;
    std::string uri;
    std::filesystem::path base_dir;
    bool srgb = true;
    bool restreamable = false;
};

struct ResidencyRecord {
    uint64_t asset_id = 0ULL;
    AssetKind kind = AssetKind::Mesh;
    ResidencyState state = ResidencyState::Unloaded;
    uint64_t cpu_bytes = 0ULL;
    uint64_t gpu_bytes = 0ULL;
    uint64_t last_used_frame = 0ULL;
    uint64_t last_touched_frame = UINT64_MAX;
    uint64_t loaded_frame = 0ULL;
    uint64_t last_evicted_frame = 0ULL;
    float priority = 1.0f;
    float distance = 0.0f;
    bool visible = true;
    uint32_t pin_count = 0u;
    uint32_t evict_count = 0u;
    uint32_t reload_count = 0u;
    bool ever_evicted = false;
    AssetSourceDesc source{};
};

struct ResidencyStats {
    uint32_t tracked_count = 0u;
    uint32_t resident_count = 0u;
    uint32_t pinned_count = 0u;
    uint32_t queued_count = 0u;
    uint32_t streaming_count = 0u;
    uint32_t unloaded_count = 0u;
    uint32_t evicting_count = 0u;

    uint64_t cpu_used_bytes = 0ULL;
    uint64_t cpu_peak_bytes = 0ULL;
    uint64_t cpu_soft_budget_bytes = 0ULL;
    uint64_t cpu_hard_budget_bytes = 0ULL;

    uint64_t gpu_used_bytes = 0ULL;
    uint64_t gpu_peak_bytes = 0ULL;
    uint64_t gpu_soft_budget_bytes = 0ULL;
    uint64_t gpu_hard_budget_bytes = 0ULL;

    uint64_t evictions_total = 0ULL;
    uint64_t reloads_total = 0ULL;
    uint64_t budget_overrun_frames = 0ULL;
    uint64_t thrash_warnings = 0ULL;
    uint64_t current_frame = 0ULL;
};

struct ResidencyActiveRefs {
    const std::unordered_set<uint64_t>* mesh_ids = nullptr;
    const std::unordered_set<uint64_t>* texture_ids = nullptr;
    const std::unordered_set<uint64_t>* any_ids = nullptr;
};

struct ResidencyEvictionCandidate {
    uint64_t asset_id = 0ULL;
    AssetKind kind = AssetKind::Mesh;
    uint64_t cpu_bytes = 0ULL;
    uint64_t gpu_bytes = 0ULL;
    double score = 0.0;
};

struct ResidencyEnforceResult {
    uint32_t evicted_meshes = 0u;
    uint32_t evicted_textures = 0u;
    uint64_t freed_cpu_bytes = 0ULL;
    uint64_t freed_gpu_bytes = 0ULL;
    bool over_soft_budget_after = false;
    bool over_hard_budget_after = false;
};

using ResidencyEvictCallback = std::function<void(uint64_t asset_id, AssetKind kind)>;

// Pure-CPU, thread-safe Asset Residency & Streaming Budget Manager (0 Vulkan/SDL3 deps).
// Tracks asset residency states, CPU/GPU byte budgets, spatial/visibility/recency priority
// scoring, pin protection, eviction planning, re-stream descriptors, and thrash detection.
class AssetResidencyManager {
public:
    AssetResidencyManager() = default;
    ~AssetResidencyManager() = default;

    AssetResidencyManager(const AssetResidencyManager&) = delete;
    AssetResidencyManager& operator=(const AssetResidencyManager&) = delete;
    AssetResidencyManager(AssetResidencyManager&& other) noexcept;
    AssetResidencyManager& operator=(AssetResidencyManager&& other) noexcept;

    void set_budget(const ResidencyBudgetConfig& config) noexcept;
    [[nodiscard]] ResidencyBudgetConfig budget() const noexcept;

    void set_current_frame(uint64_t frame) noexcept;
    [[nodiscard]] uint64_t current_frame() const noexcept;

    // Lifecycle transitions
    void on_queued(uint64_t id, AssetKind kind, const AssetSourceDesc* source = nullptr);
    void on_streaming(uint64_t id, AssetKind kind, const AssetSourceDesc* source = nullptr);
    void on_load_failed(uint64_t id, AssetKind kind);
    void on_cancelled(uint64_t id, AssetKind kind);
    void on_resident(uint64_t id,
                     AssetKind kind,
                     uint64_t cpu_bytes,
                     uint64_t gpu_bytes,
                     const AssetSourceDesc* source = nullptr);
    void on_evicting(uint64_t id, AssetKind kind);
    void on_evict_aborted(uint64_t id, AssetKind kind, bool still_resident);
    void on_evicted(uint64_t id, AssetKind kind, uint64_t frame);
    void on_unloaded(uint64_t id, AssetKind kind);

    // Actual GPU memory synchronization (called by Renderer after upload / eviction)
    void set_gpu_bytes(uint64_t id, AssetKind kind, uint64_t gpu_bytes);

    // Pinning (nested ref-counted; pinned assets are NEVER evicted)
    void pin(uint64_t id, std::optional<AssetKind> kind = std::nullopt);
    void unpin(uint64_t id, std::optional<AssetKind> kind = std::nullopt);
    [[nodiscard]] bool is_pinned(uint64_t id, std::optional<AssetKind> kind = std::nullopt) const noexcept;

    // Spatial distance / visibility / recency priority touch
    void touch(uint64_t id,
               uint64_t frame,
               float priority = 1.0f,
               float distance = 0.0f,
               bool visible = true,
               std::optional<AssetKind> kind = std::nullopt);

    // Demotes an asset belonging to an unloading streaming cell WITHOUT advancing its
    // last_used_frame grace window so soft-budget eviction can immediately reclaim it
    // unless another live cell touches it on the same frame.
    void demote_on_unload(uint64_t id,
                          uint64_t frame,
                          float priority = 0.1f,
                          float distance = 1e4f,
                          std::optional<AssetKind> kind = std::nullopt);

    // Deterministic priority score: HIGHER = KEEP, LOWER = EVICT FIRST.
    [[nodiscard]] static double compute_eviction_score(const ResidencyRecord& rec,
                                                       uint64_t current_frame) noexcept;

    // Plans lowest-priority unpinned unreferenced candidates to evict for soft/hard budgets.
    [[nodiscard]] std::vector<ResidencyEvictionCandidate> plan_evictions(
        uint64_t frame,
        const ResidencyActiveRefs& active_refs,
        const std::function<uint32_t(uint64_t, AssetKind)>& ref_count_fn) const;

    // Records post-enforcement overrun telemetry (at most once per frame).
    void finalize_enforce(uint64_t frame,
                          bool* out_over_soft = nullptr,
                          bool* out_over_hard = nullptr);

    // Queries & telemetry
    [[nodiscard]] bool can_dispatch_async_load() const noexcept;
    [[nodiscard]] std::optional<ResidencyRecord> record(uint64_t id, AssetKind kind) const;
    [[nodiscard]] std::optional<AssetSourceDesc> source_desc(uint64_t id, AssetKind kind) const;
    [[nodiscard]] std::vector<ResidencyRecord> all_records() const;
    [[nodiscard]] ResidencyStats stats() const noexcept;
    [[nodiscard]] core::ResidencyMemoryDebugInfo debug_memory_info(size_t max_top_assets = 32u) const;

    void clear() noexcept;

private:
    void apply_pending_pins_locked(ResidencyRecord& rec);
    [[nodiscard]] static bool is_active_ref(uint64_t id,
                                            AssetKind kind,
                                            const ResidencyActiveRefs& refs) noexcept;

    mutable std::mutex mutex_;
    ResidencyBudgetConfig config_{};
    std::unordered_map<AssetKey, ResidencyRecord, AssetKeyHash> records_;
    // Pending pins requested before an asset is first registered (or without AssetKind)
    std::unordered_map<uint64_t, uint32_t> pending_any_pins_;
    std::unordered_map<AssetKey, uint32_t, AssetKeyHash> pending_typed_pins_;

    uint64_t cpu_used_bytes_ = 0ULL;
    uint64_t cpu_peak_bytes_ = 0ULL;
    uint64_t gpu_used_bytes_ = 0ULL;
    uint64_t gpu_peak_bytes_ = 0ULL;
    uint64_t evictions_total_ = 0ULL;
    uint64_t reloads_total_ = 0ULL;
    uint64_t budget_overrun_frames_ = 0ULL;
    uint64_t last_overrun_frame_ = UINT64_MAX;
    uint64_t thrash_warnings_ = 0ULL;
    uint64_t current_frame_ = 0ULL;
};

} // namespace stratum::assets
