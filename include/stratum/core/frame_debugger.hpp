#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/profiler.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::core {

// Portable process memory stats (RSS, peak HWM, virtual size) usable with zero platform/GPU deps.
struct ProcessMemoryInfo {
    uint64_t rss_bytes = 0;
    uint64_t hwm_bytes = 0;
    uint64_t virtual_bytes = 0;
};

[[nodiscard]] ProcessMemoryInfo query_process_memory_info() noexcept;

// High-level GPU memory categories tracked by GpuAllocator without runtime heap overhead.
enum class GpuMemoryCategory : uint8_t {
    RenderGraph = 0,
    Meshes,
    Textures,
    VirtualGeometry,
    VirtualTexture,
    RayTracing,
    Particles,
    Terrain,
    Foliage,
    ClothHair,
    Atmosphere,
    Lighting,
    UI,
    Staging,
    Misc,
    Count
};

[[nodiscard]] constexpr const char* gpu_memory_category_name(GpuMemoryCategory cat) noexcept {
    switch (cat) {
        case GpuMemoryCategory::RenderGraph:     return "RenderGraph";
        case GpuMemoryCategory::Meshes:          return "Meshes";
        case GpuMemoryCategory::Textures:        return "Textures";
        case GpuMemoryCategory::VirtualGeometry: return "VirtualGeometry";
        case GpuMemoryCategory::VirtualTexture:  return "VirtualTexture";
        case GpuMemoryCategory::RayTracing:      return "RayTracing";
        case GpuMemoryCategory::Particles:       return "Particles";
        case GpuMemoryCategory::Terrain:         return "Terrain";
        case GpuMemoryCategory::Foliage:         return "Foliage";
        case GpuMemoryCategory::ClothHair:       return "ClothHair";
        case GpuMemoryCategory::Atmosphere:      return "Atmosphere";
        case GpuMemoryCategory::Lighting:        return "Lighting";
        case GpuMemoryCategory::UI:              return "UI";
        case GpuMemoryCategory::Staging:         return "Staging";
        case GpuMemoryCategory::Misc:            return "Misc";
        case GpuMemoryCategory::Count:           return "Unknown";
    }
    return "Unknown";
}

struct CpuMemoryTagEntry {
    MemoryTag tag = MemoryTag::Core;
    std::string name;
    uint64_t current_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t total_allocs = 0;
    uint64_t total_frees = 0;
};

struct GpuMemoryCategoryStats {
    GpuMemoryCategory category = GpuMemoryCategory::Misc;
    std::string name;
    uint64_t current_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t allocation_count = 0;
};

struct GpuSlabDebugInfo {
    uint32_t slab_index = 0;
    uint32_t memory_type_index = 0;
    uint32_t heap_index = 0;
    bool host_visible = false;
    bool optimal_image = false;
    uint64_t capacity_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t largest_free_block_bytes = 0;
    uint32_t free_range_count = 0;
    double utilization_pct = 0.0;
    double fragmentation_pct = 0.0;
};

struct ResidentAssetDebugEntry {
    uint64_t asset_id = 0;
    std::string kind;
    std::string state;
    std::string uri;
    uint64_t cpu_bytes = 0;
    uint64_t gpu_bytes = 0;
    uint32_t pin_count = 0;
    bool visible = false;
    float priority = 0.0f;
};

struct ResidencyMemoryDebugInfo {
    uint32_t tracked_count = 0;
    uint32_t resident_count = 0;
    uint32_t pinned_count = 0;
    uint32_t queued_count = 0;
    uint32_t streaming_count = 0;
    uint64_t cpu_used_bytes = 0;
    uint64_t cpu_peak_bytes = 0;
    uint64_t cpu_soft_budget_bytes = 0;
    uint64_t cpu_hard_budget_bytes = 0;
    uint64_t gpu_used_bytes = 0;
    uint64_t gpu_peak_bytes = 0;
    uint64_t gpu_soft_budget_bytes = 0;
    uint64_t gpu_hard_budget_bytes = 0;
    uint64_t evictions_total = 0;
    uint64_t reloads_total = 0;
    uint64_t thrash_warnings = 0;
    std::vector<ResidentAssetDebugEntry> top_assets;
};

struct MemoryDebugSnapshot {
    uint64_t capture_timestamp_ns = 0;
    uint64_t frame_index = 0;
    std::string label;

    uint64_t cpu_total_live_bytes = 0;
    uint64_t cpu_total_peak_bytes = 0;
    std::vector<CpuMemoryTagEntry> cpu_tags;
    ProcessMemoryInfo process{};

    bool gpu_available = false;
    std::string gpu_name;
    uint64_t gpu_tracked_used_bytes = 0;
    uint64_t gpu_tracked_peak_bytes = 0;
    uint64_t gpu_tracked_allocated_bytes = 0;
    uint64_t gpu_driver_usage_bytes = 0;
    uint64_t gpu_driver_budget_bytes = 0;
    double gpu_overall_fragmentation_pct = 0.0;
    std::vector<GpuMemoryCategoryStats> gpu_categories;
    std::vector<GpuSlabDebugInfo> gpu_slabs;

    ResidencyMemoryDebugInfo residency{};
};

struct MemoryTagDelta {
    std::string name;
    uint64_t before_bytes = 0;
    uint64_t after_bytes = 0;
    int64_t delta_bytes = 0;
    int64_t delta_allocs = 0;
    int64_t delta_frees = 0;
};

struct MemoryDiffReport {
    std::string before_label;
    std::string after_label;
    uint64_t before_frame = 0;
    uint64_t after_frame = 0;

    int64_t cpu_total_delta_bytes = 0;
    int64_t process_rss_delta_bytes = 0;
    int64_t gpu_used_delta_bytes = 0;
    int64_t gpu_allocated_delta_bytes = 0;
    int64_t residency_cpu_delta_bytes = 0;
    int64_t residency_gpu_delta_bytes = 0;

    std::vector<MemoryTagDelta> cpu_tag_deltas;
    std::vector<MemoryTagDelta> gpu_category_deltas;
    std::vector<std::string> suspected_leaks;

    [[nodiscard]] bool has_growth() const noexcept {
        return cpu_total_delta_bytes > 0 || gpu_used_delta_bytes > 0 || !suspected_leaks.empty();
    }
};

// Explicit RenderGraph barrier transition recorded during pass execution.
struct FrameDebugBarrier {
    std::string resource_name;
    bool is_image = true;
    std::string src_layout;
    std::string dst_layout;
    std::string src_stage;
    std::string dst_stage;
    std::string src_access;
    std::string dst_access;
};

// Per-pass RenderGraph inspection record.
struct FrameDebugPass {
    uint32_t pass_index = 0;
    uint32_t declaration_index = 0;
    std::string name;
    std::string stage; // "Compute" | "Graphics" | "Transfer" | "RayTracing"
    bool culled = false;

    std::vector<uint32_t> depends_on;
    std::vector<std::string> reads;
    std::vector<std::string> writes;
    std::vector<FrameDebugBarrier> barriers;

    uint32_t draw_calls = 0;
    uint32_t meshlet_dispatches = 0;
    uint32_t compute_dispatches = 0;
    uint64_t triangles = 0;
    uint32_t instances = 0;
    uint32_t pipeline_binds = 0;
    double gpu_ms = 0.0;
    double cpu_submit_ms = 0.0;

    std::string preview_png_path;
    uint32_t preview_width = 0;
    uint32_t preview_height = 0;
};

// Per-resource RenderGraph lifetime & aliasing record.
struct FrameDebugResource {
    std::string name;
    bool is_image = true;
    std::string format;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    bool transient = true;
    bool alive = false;
    bool is_output = false;
    uint32_t first_pass = 0;
    uint32_t last_pass = 0;
    uint64_t size_bytes = 0;
    uint64_t aliased_offset_bytes = 0;
};

// Hierarchical CPU flame-graph node (nested parent-child spans per thread).
struct FrameDebugCpuNode {
    std::string name;
    std::string category;
    uint32_t tid = 0;
    std::string thread_name;
    uint32_t depth = 0;
    double start_us = 0.0;
    double end_us = 0.0;
    double inclusive_ms = 0.0;
    double self_ms = 0.0;
    std::vector<FrameDebugCpuNode> children;
};

struct FrameDebugUpscalerTelemetry {
    bool enabled = false;
    bool active = false;
    std::string requested_backend = "none";
    std::string active_backend = "none";
    std::string quality = "quality";
    uint32_t render_width = 0u;
    uint32_t render_height = 0u;
    uint32_t display_width = 0u;
    uint32_t display_height = 0u;
    uint64_t dispatch_failures = 0ULL;
    uint32_t consecutive_failures = 0u;
    uint64_t recovery_fallbacks = 0ULL;
    uint64_t history_resets = 0ULL;
    uint32_t circuit_breaker_threshold = 1u;
    bool fallback_active = false;
    bool circuit_breaker_tripped = false;
    std::string last_error_code;
    std::string last_error_message;
    std::string fallback_reason;
};

// Rank 9 Shader Compilation & Pipeline Hitch Telemetry (pure-CPU struct, zero GPU deps)
struct PipelineHitchStats {
    uint64_t cache_hits = 0ULL;
    uint64_t cache_misses = 0ULL;
    uint64_t cache_invalidations = 0ULL;
    uint64_t cache_quarantined = 0ULL;
    uint64_t async_jobs_submitted = 0ULL;
    uint64_t async_jobs_completed = 0ULL;
    uint64_t async_jobs_failed = 0ULL;
    uint64_t async_jobs_deduped = 0ULL;
    uint64_t async_jobs_cancelled = 0ULL;
    uint64_t async_jobs_pending = 0ULL;
    uint64_t fallback_draws_while_compiling = 0ULL;
    uint64_t sync_compile_stalls = 0ULL;
    uint64_t promoted_pipelines = 0ULL;
    uint64_t deferred_pipelines_destroyed = 0ULL;
    double max_main_thread_compile_ms = 0.0;
    double total_bg_compile_ms = 0.0;
    double p99_frame_ms = 0.0;
    double p999_frame_ms = 0.0;
    uint64_t hitch_count = 0ULL;
    double hitch_threshold_ms = 33.33;
    uint64_t total_frames_recorded = 0ULL;

    [[nodiscard]] double cache_hit_rate() const noexcept {
        const uint64_t total = cache_hits + cache_misses;
        return (total > 0ULL) ? (static_cast<double>(cache_hits) / static_cast<double>(total)) : 0.0;
    }

    [[nodiscard]] bool operator==(const PipelineHitchStats&) const noexcept = default;
};

struct FrameDebugCaptureOptions {
    bool capture_pass_previews = false;
    std::filesystem::path pass_preview_dir;
    std::vector<std::string> preview_passes; // Empty = capture default key passes (LDR/PBR/Depth/Shadow)
    uint32_t preview_max_dim = 512u;
    bool include_cpu_flame_graph = true;
    bool include_memory_snapshot = true;
    bool include_culled_passes = true;
};

struct FrameDebugCapture {
    uint64_t frame_index = 0;
    uint64_t fixed_tick = 0;
    double cpu_frame_ms = 0.0;
    double gpu_frame_ms = 0.0;
    std::string backend;
    std::string gpu_name;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t render_width = 0;
    uint32_t render_height = 0;

    uint64_t total_unaliased_bytes = 0;
    uint64_t total_aliased_bytes = 0;
    uint64_t alias_savings_bytes = 0;
    uint32_t total_barrier_batches = 0;
    uint32_t total_draw_calls = 0;
    uint32_t total_compute_dispatches = 0;
    uint32_t total_meshlet_dispatches = 0;
    uint64_t total_triangles = 0;
    uint32_t total_instances = 0;
    uint32_t total_pipeline_binds = 0;

    std::vector<FrameDebugPass> passes;
    std::vector<FrameDebugResource> resources;
    std::vector<FrameDebugCpuNode> cpu_flame_roots;
    FrameDebugUpscalerTelemetry upscaler{};
    PipelineHitchStats pipeline_hitch{};
    MemoryDebugSnapshot memory{};

    // Recomputes aggregate pass counters from `passes` (non-culled passes).
    void recompute_totals() noexcept;
};

// Pure-CPU Memory Snapshot & Diff API
[[nodiscard]] MemoryDebugSnapshot capture_cpu_memory_snapshot(std::string_view label = {},
                                                              uint64_t frame_index = 0);

[[nodiscard]] MemoryDiffReport diff_memory_snapshots(const MemoryDebugSnapshot& before,
                                                     const MemoryDebugSnapshot& after);

// Pure-CPU Flame-Graph Tree Builder from raw Profiler events
[[nodiscard]] std::vector<FrameDebugCpuNode> build_cpu_flame_graph(
    const std::vector<ProfileEventRecord>& events,
    const std::unordered_map<uint32_t, std::string>& thread_names = {},
    uint64_t origin_ns = 0);

// Deterministic JSON & Chrome Trace (chrome://tracing / Perfetto) codecs
[[nodiscard]] std::string memory_snapshot_to_json(const MemoryDebugSnapshot& snapshot);
[[nodiscard]] std::string memory_diff_to_json(const MemoryDiffReport& diff);
[[nodiscard]] std::string frame_debug_capture_to_json(const FrameDebugCapture& capture);
[[nodiscard]] std::string frame_debug_capture_to_chrome_trace_json(const FrameDebugCapture& capture);

[[nodiscard]] Status export_frame_debug_capture_json(const std::filesystem::path& path,
                                                     const FrameDebugCapture& capture);
[[nodiscard]] Status export_frame_debug_chrome_trace(const std::filesystem::path& path,
                                                     const FrameDebugCapture& capture);

} // namespace stratum::core

namespace stratum {
using core::CpuMemoryTagEntry;
using core::FrameDebugBarrier;
using core::FrameDebugCapture;
using core::FrameDebugCaptureOptions;
using core::FrameDebugCpuNode;
using core::FrameDebugPass;
using core::FrameDebugResource;
using core::FrameDebugUpscalerTelemetry;
using core::GpuMemoryCategory;
using core::GpuMemoryCategoryStats;
using core::GpuSlabDebugInfo;
using core::MemoryDebugSnapshot;
using core::MemoryDiffReport;
using core::MemoryTagDelta;
using core::PipelineHitchStats;
using core::ProcessMemoryInfo;
using core::ResidencyMemoryDebugInfo;
using core::ResidentAssetDebugEntry;
using core::build_cpu_flame_graph;
using core::capture_cpu_memory_snapshot;
using core::diff_memory_snapshots;
using core::export_frame_debug_capture_json;
using core::export_frame_debug_chrome_trace;
using core::frame_debug_capture_to_chrome_trace_json;
using core::frame_debug_capture_to_json;
using core::gpu_memory_category_name;
using core::memory_diff_to_json;
using core::memory_snapshot_to_json;
using core::query_process_memory_info;
} // namespace stratum
