#include "stratum/core/frame_debugger.hpp"

#include "stratum/core/os.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <utility>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <psapi.h>
#elif defined(__APPLE__)
    #include <mach/mach.h>
    #include <sys/resource.h>
#endif

namespace stratum::core {

namespace {

#if !defined(_WIN32) && !defined(__APPLE__)
bool parse_proc_kb_line(std::string_view line, std::string_view prefix, uint64_t& out_bytes) noexcept {
    if (!line.starts_with(prefix)) {
        return false;
    }
    size_t i = prefix.size();
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) {
        ++i;
    }
    if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i]))) {
        return false;
    }
    uint64_t kb = 0;
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
        kb = kb * 10ULL + static_cast<uint64_t>(line[i] - '0');
        ++i;
    }
    out_bytes = kb * 1024ULL;
    return true;
}
#endif

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_json_f64(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out += "0.0";
        return;
    }
    char buf[64];
    if (std::abs(v) >= 1e15) {
        std::snprintf(buf, sizeof(buf), "%.12e", v);
    } else {
        std::snprintf(buf, sizeof(buf), "%.4f", v);
    }
    out += buf;
}

void append_indent(std::string& out, int indent) {
    for (int i = 0; i < indent; ++i) {
        out.push_back(' ');
    }
}

int64_t saturating_diff_u64(uint64_t after, uint64_t before) noexcept {
    if (after >= before) {
        const uint64_t diff = after - before;
        constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        return static_cast<int64_t>(diff > kMaxI64 ? kMaxI64 : diff);
    }
    const uint64_t diff = before - after;
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return -static_cast<int64_t>(diff > kMaxI64 ? kMaxI64 : diff);
}

void append_cpu_node_json(std::string& out, const FrameDebugCpuNode& node, int indent) {
    append_indent(out, indent);
    out += "{\n";
    append_indent(out, indent + 2);
    out += "\"name\": ";
    append_json_string(out, node.name);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"category\": ";
    append_json_string(out, node.category);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"tid\": " + std::to_string(node.tid) + ",\n";
    append_indent(out, indent + 2);
    out += "\"thread_name\": ";
    append_json_string(out, node.thread_name);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"depth\": " + std::to_string(node.depth) + ",\n";
    append_indent(out, indent + 2);
    out += "\"start_us\": ";
    append_json_f64(out, node.start_us);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"end_us\": ";
    append_json_f64(out, node.end_us);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"inclusive_ms\": ";
    append_json_f64(out, node.inclusive_ms);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"self_ms\": ";
    append_json_f64(out, node.self_ms);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"children\": [";
    if (!node.children.empty()) {
        out += "\n";
        for (size_t i = 0u; i < node.children.size(); ++i) {
            append_cpu_node_json(out, node.children[i], indent + 4);
            if (i + 1u < node.children.size()) {
                out += ",";
            }
            out += "\n";
        }
        append_indent(out, indent + 2);
    }
    out += "]\n";
    append_indent(out, indent);
    out += "}";
}

void append_memory_snapshot_json_impl(std::string& out, const MemoryDebugSnapshot& snap, int indent) {
    append_indent(out, indent);
    out += "{\n";
    append_indent(out, indent + 2);
    out += "\"label\": ";
    append_json_string(out, snap.label);
    out += ",\n";
    append_indent(out, indent + 2);
    out += "\"frame_index\": " + std::to_string(snap.frame_index) + ",\n";
    append_indent(out, indent + 2);
    out += "\"capture_timestamp_ns\": " + std::to_string(snap.capture_timestamp_ns) + ",\n";
    append_indent(out, indent + 2);
    out += "\"cpu_total_live_bytes\": " + std::to_string(snap.cpu_total_live_bytes) + ",\n";
    append_indent(out, indent + 2);
    out += "\"cpu_total_peak_bytes\": " + std::to_string(snap.cpu_total_peak_bytes) + ",\n";

    append_indent(out, indent + 2);
    out += "\"process\": {\"rss_bytes\": " + std::to_string(snap.process.rss_bytes) +
           ", \"hwm_bytes\": " + std::to_string(snap.process.hwm_bytes) +
           ", \"virtual_bytes\": " + std::to_string(snap.process.virtual_bytes) + "},\n";

    append_indent(out, indent + 2);
    out += "\"cpu_tags\": [\n";
    for (size_t i = 0u; i < snap.cpu_tags.size(); ++i) {
        const auto& t = snap.cpu_tags[i];
        append_indent(out, indent + 4);
        out += "{\"name\": ";
        append_json_string(out, t.name);
        out += ", \"current_bytes\": " + std::to_string(t.current_bytes) +
               ", \"peak_bytes\": " + std::to_string(t.peak_bytes) +
               ", \"total_allocs\": " + std::to_string(t.total_allocs) +
               ", \"total_frees\": " + std::to_string(t.total_frees) + "}";
        if (i + 1u < snap.cpu_tags.size()) out += ",";
        out += "\n";
    }
    append_indent(out, indent + 2);
    out += "],\n";

    append_indent(out, indent + 2);
    out += "\"gpu\": {\n";
    append_indent(out, indent + 4);
    out += "\"available\": ";
    out += snap.gpu_available ? "true" : "false";
    out += ",\n";
    append_indent(out, indent + 4);
    out += "\"gpu_name\": ";
    append_json_string(out, snap.gpu_name);
    out += ",\n";
    append_indent(out, indent + 4);
    out += "\"tracked_used_bytes\": " + std::to_string(snap.gpu_tracked_used_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"tracked_peak_bytes\": " + std::to_string(snap.gpu_tracked_peak_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"tracked_allocated_bytes\": " + std::to_string(snap.gpu_tracked_allocated_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"driver_usage_bytes\": " + std::to_string(snap.gpu_driver_usage_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"driver_budget_bytes\": " + std::to_string(snap.gpu_driver_budget_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"overall_fragmentation_pct\": ";
    append_json_f64(out, snap.gpu_overall_fragmentation_pct);
    out += ",\n";

    append_indent(out, indent + 4);
    out += "\"categories\": [";
    if (!snap.gpu_categories.empty()) {
        out += "\n";
        for (size_t i = 0u; i < snap.gpu_categories.size(); ++i) {
            const auto& c = snap.gpu_categories[i];
            append_indent(out, indent + 6);
            out += "{\"name\": ";
            append_json_string(out, c.name);
            out += ", \"current_bytes\": " + std::to_string(c.current_bytes) +
                   ", \"peak_bytes\": " + std::to_string(c.peak_bytes) +
                   ", \"allocation_count\": " + std::to_string(c.allocation_count) + "}";
            if (i + 1u < snap.gpu_categories.size()) out += ",";
            out += "\n";
        }
        append_indent(out, indent + 4);
    }
    out += "],\n";

    append_indent(out, indent + 4);
    out += "\"slabs\": [";
    if (!snap.gpu_slabs.empty()) {
        out += "\n";
        for (size_t i = 0u; i < snap.gpu_slabs.size(); ++i) {
            const auto& s = snap.gpu_slabs[i];
            append_indent(out, indent + 6);
            out += "{\"slab_index\": " + std::to_string(s.slab_index) +
                   ", \"memory_type_index\": " + std::to_string(s.memory_type_index) +
                   ", \"heap_index\": " + std::to_string(s.heap_index) +
                   ", \"host_visible\": " + std::string(s.host_visible ? "true" : "false") +
                   ", \"optimal_image\": " + std::string(s.optimal_image ? "true" : "false") +
                   ", \"capacity_bytes\": " + std::to_string(s.capacity_bytes) +
                   ", \"used_bytes\": " + std::to_string(s.used_bytes) +
                   ", \"free_bytes\": " + std::to_string(s.free_bytes) +
                   ", \"largest_free_block_bytes\": " + std::to_string(s.largest_free_block_bytes) +
                   ", \"free_range_count\": " + std::to_string(s.free_range_count) +
                   ", \"utilization_pct\": ";
            append_json_f64(out, s.utilization_pct);
            out += ", \"fragmentation_pct\": ";
            append_json_f64(out, s.fragmentation_pct);
            out += "}";
            if (i + 1u < snap.gpu_slabs.size()) out += ",";
            out += "\n";
        }
        append_indent(out, indent + 4);
    }
    out += "]\n";
    append_indent(out, indent + 2);
    out += "},\n";

    const auto& r = snap.residency;
    append_indent(out, indent + 2);
    out += "\"residency\": {\n";
    append_indent(out, indent + 4);
    out += "\"tracked_count\": " + std::to_string(r.tracked_count) + ",\n";
    append_indent(out, indent + 4);
    out += "\"resident_count\": " + std::to_string(r.resident_count) + ",\n";
    append_indent(out, indent + 4);
    out += "\"pinned_count\": " + std::to_string(r.pinned_count) + ",\n";
    append_indent(out, indent + 4);
    out += "\"queued_count\": " + std::to_string(r.queued_count) + ",\n";
    append_indent(out, indent + 4);
    out += "\"streaming_count\": " + std::to_string(r.streaming_count) + ",\n";
    append_indent(out, indent + 4);
    out += "\"cpu_used_bytes\": " + std::to_string(r.cpu_used_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"cpu_peak_bytes\": " + std::to_string(r.cpu_peak_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"cpu_soft_budget_bytes\": " + std::to_string(r.cpu_soft_budget_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"cpu_hard_budget_bytes\": " + std::to_string(r.cpu_hard_budget_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"gpu_used_bytes\": " + std::to_string(r.gpu_used_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"gpu_peak_bytes\": " + std::to_string(r.gpu_peak_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"gpu_soft_budget_bytes\": " + std::to_string(r.gpu_soft_budget_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"gpu_hard_budget_bytes\": " + std::to_string(r.gpu_hard_budget_bytes) + ",\n";
    append_indent(out, indent + 4);
    out += "\"evictions_total\": " + std::to_string(r.evictions_total) + ",\n";
    append_indent(out, indent + 4);
    out += "\"reloads_total\": " + std::to_string(r.reloads_total) + ",\n";
    append_indent(out, indent + 4);
    out += "\"thrash_warnings\": " + std::to_string(r.thrash_warnings) + ",\n";
    append_indent(out, indent + 4);
    out += "\"top_assets\": [";
    if (!r.top_assets.empty()) {
        out += "\n";
        for (size_t i = 0u; i < r.top_assets.size(); ++i) {
            const auto& a = r.top_assets[i];
            append_indent(out, indent + 6);
            out += "{\"asset_id\": " + std::to_string(a.asset_id) +
                   ", \"kind\": ";
            append_json_string(out, a.kind);
            out += ", \"state\": ";
            append_json_string(out, a.state);
            out += ", \"uri\": ";
            append_json_string(out, a.uri);
            out += ", \"cpu_bytes\": " + std::to_string(a.cpu_bytes) +
                   ", \"gpu_bytes\": " + std::to_string(a.gpu_bytes) +
                   ", \"pin_count\": " + std::to_string(a.pin_count) +
                   ", \"visible\": " + std::string(a.visible ? "true" : "false") +
                   ", \"priority\": ";
            append_json_f64(out, static_cast<double>(a.priority));
            out += "}";
            if (i + 1u < r.top_assets.size()) out += ",";
            out += "\n";
        }
        append_indent(out, indent + 4);
    }
    out += "]\n";
    append_indent(out, indent + 2);
    out += "}\n";
    append_indent(out, indent);
    out += "}";
}

} // namespace

ProcessMemoryInfo query_process_memory_info() noexcept {
    ProcessMemoryInfo info{};
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (::GetProcessMemoryInfo(::GetCurrentProcess(),
                               reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                               static_cast<DWORD>(sizeof(pmc)))) {
        info.rss_bytes = static_cast<uint64_t>(pmc.WorkingSetSize);
        info.hwm_bytes = static_cast<uint64_t>(pmc.PeakWorkingSetSize);
        // PrivateUsage leaves out shared pages such as DLL code, so it can be smaller than the working set.
        MEMORYSTATUSEX address_space{};
        address_space.dwLength = static_cast<DWORD>(sizeof(address_space));
        if (::GlobalMemoryStatusEx(&address_space)) {
            info.virtual_bytes = address_space.ullTotalVirtual - address_space.ullAvailVirtual;
        }
    }
    return info;
#elif defined(__APPLE__)
    mach_task_basic_info m_info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    reinterpret_cast<task_info_t>(&m_info), &count) == KERN_SUCCESS) {
        info.rss_bytes = static_cast<uint64_t>(m_info.resident_size);
        info.hwm_bytes = static_cast<uint64_t>(m_info.resident_size_max);
        info.virtual_bytes = static_cast<uint64_t>(m_info.virtual_size);
    }
    if (info.rss_bytes == 0u || info.hwm_bytes == 0u) {
        struct rusage ru{};
        if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
            const uint64_t max_bytes = static_cast<uint64_t>(ru.ru_maxrss);
            if (info.hwm_bytes == 0u) info.hwm_bytes = max_bytes;
            if (info.rss_bytes == 0u) info.rss_bytes = max_bytes;
        }
    }
    return info;
#else
    try {
        std::ifstream file("/proc/self/status");
        if (!file.is_open()) {
            return info;
        }
        std::string line;
        while (std::getline(file, line)) {
            if (parse_proc_kb_line(line, "VmRSS:", info.rss_bytes)) continue;
            if (parse_proc_kb_line(line, "VmHWM:", info.hwm_bytes)) continue;
            if (parse_proc_kb_line(line, "VmSize:", info.virtual_bytes)) continue;
        }
    } catch (...) {
    }
    return info;
#endif
}

void FrameDebugCapture::recompute_totals() noexcept {
    total_draw_calls = 0u;
    total_compute_dispatches = 0u;
    total_meshlet_dispatches = 0u;
    total_triangles = 0ULL;
    total_instances = 0u;
    total_pipeline_binds = 0u;

    for (const FrameDebugPass& p : passes) {
        if (p.culled) {
            continue;
        }
        total_draw_calls += p.draw_calls;
        total_compute_dispatches += p.compute_dispatches;
        total_meshlet_dispatches += p.meshlet_dispatches;
        total_triangles += p.triangles;
        total_instances = std::max(total_instances, p.instances);
        total_pipeline_binds += p.pipeline_binds;
    }
}

MemoryDebugSnapshot capture_cpu_memory_snapshot(std::string_view label, uint64_t frame_index) {
    MemoryDebugSnapshot snap{};
    snap.capture_timestamp_ns = Profiler::now_ns();
    snap.frame_index = frame_index;
    snap.label = std::string(label);
    snap.cpu_total_live_bytes = MemoryTracker::total_live_bytes();
    snap.cpu_total_peak_bytes = MemoryTracker::total_peak_bytes();
    snap.process = query_process_memory_info();

    constexpr uint8_t kCount = static_cast<uint8_t>(MemoryTag::Count);
    snap.cpu_tags.reserve(kCount);
    for (uint8_t i = 0u; i < kCount; ++i) {
        const auto tag = static_cast<MemoryTag>(i);
        const TagStats ts = MemoryTracker::stats(tag);
        snap.cpu_tags.push_back(CpuMemoryTagEntry{
            tag,
            MemoryTracker::tag_name(tag),
            ts.current_bytes,
            ts.peak_bytes,
            ts.total_allocs,
            ts.total_frees
        });
    }
    return snap;
}

MemoryDiffReport diff_memory_snapshots(const MemoryDebugSnapshot& before,
                                       const MemoryDebugSnapshot& after) {
    MemoryDiffReport diff{};
    diff.before_label = before.label;
    diff.after_label = after.label;
    diff.before_frame = before.frame_index;
    diff.after_frame = after.frame_index;

    diff.cpu_total_delta_bytes = saturating_diff_u64(after.cpu_total_live_bytes, before.cpu_total_live_bytes);
    diff.process_rss_delta_bytes = saturating_diff_u64(after.process.rss_bytes, before.process.rss_bytes);
    diff.gpu_used_delta_bytes = saturating_diff_u64(after.gpu_tracked_used_bytes, before.gpu_tracked_used_bytes);
    diff.gpu_allocated_delta_bytes = saturating_diff_u64(after.gpu_tracked_allocated_bytes, before.gpu_tracked_allocated_bytes);
    diff.residency_cpu_delta_bytes = saturating_diff_u64(after.residency.cpu_used_bytes, before.residency.cpu_used_bytes);
    diff.residency_gpu_delta_bytes = saturating_diff_u64(after.residency.gpu_used_bytes, before.residency.gpu_used_bytes);

    // Deterministic ordered map by tag name for CPU tags
    std::map<std::string, CpuMemoryTagEntry> cpu_before;
    std::map<std::string, CpuMemoryTagEntry> cpu_after;
    for (const auto& e : before.cpu_tags) cpu_before[e.name] = e;
    for (const auto& e : after.cpu_tags) cpu_after[e.name] = e;

    std::vector<std::string> cpu_names;
    for (const auto& [k, _] : cpu_before) cpu_names.push_back(k);
    for (const auto& [k, _] : cpu_after) {
        if (!cpu_before.contains(k)) cpu_names.push_back(k);
    }
    std::sort(cpu_names.begin(), cpu_names.end());

    for (const std::string& name : cpu_names) {
        const CpuMemoryTagEntry b = cpu_before.contains(name) ? cpu_before[name] : CpuMemoryTagEntry{};
        const CpuMemoryTagEntry a = cpu_after.contains(name) ? cpu_after[name] : CpuMemoryTagEntry{};
        const int64_t delta_b = saturating_diff_u64(a.current_bytes, b.current_bytes);
        const int64_t delta_al = saturating_diff_u64(a.total_allocs, b.total_allocs);
        const int64_t delta_fr = saturating_diff_u64(a.total_frees, b.total_frees);
        if (delta_b != 0 || delta_al != 0 || delta_fr != 0 || b.current_bytes != 0 || a.current_bytes != 0) {
            diff.cpu_tag_deltas.push_back(MemoryTagDelta{
                name, b.current_bytes, a.current_bytes, delta_b, delta_al, delta_fr
            });
            if (delta_b > 0) {
                diff.suspected_leaks.push_back("CPU:" + name);
            }
        }
    }

    // Deterministic ordered map by category name for GPU categories
    std::map<std::string, GpuMemoryCategoryStats> gpu_before;
    std::map<std::string, GpuMemoryCategoryStats> gpu_after;
    for (const auto& e : before.gpu_categories) gpu_before[e.name] = e;
    for (const auto& e : after.gpu_categories) gpu_after[e.name] = e;

    std::vector<std::string> gpu_names;
    for (const auto& [k, _] : gpu_before) gpu_names.push_back(k);
    for (const auto& [k, _] : gpu_after) {
        if (!gpu_before.contains(k)) gpu_names.push_back(k);
    }
    std::sort(gpu_names.begin(), gpu_names.end());

    for (const std::string& name : gpu_names) {
        const GpuMemoryCategoryStats b = gpu_before.contains(name) ? gpu_before[name] : GpuMemoryCategoryStats{};
        const GpuMemoryCategoryStats a = gpu_after.contains(name) ? gpu_after[name] : GpuMemoryCategoryStats{};
        const int64_t delta_b = saturating_diff_u64(a.current_bytes, b.current_bytes);
        const int64_t delta_cnt = saturating_diff_u64(a.allocation_count, b.allocation_count);
        if (delta_b != 0 || delta_cnt != 0 || b.current_bytes != 0 || a.current_bytes != 0) {
            diff.gpu_category_deltas.push_back(MemoryTagDelta{
                name, b.current_bytes, a.current_bytes, delta_b, delta_cnt, 0
            });
            if (delta_b > 0) {
                diff.suspected_leaks.push_back("GPU:" + name);
            }
        }
    }

    return diff;
}

std::vector<FrameDebugCpuNode> build_cpu_flame_graph(
    const std::vector<ProfileEventRecord>& events,
    const std::unordered_map<uint32_t, std::string>& thread_names,
    uint64_t origin_ns) {
    if (events.empty()) {
        return {};
    }

    uint64_t origin = origin_ns;
    if (origin == 0ULL) {
        origin = std::numeric_limits<uint64_t>::max();
        for (const ProfileEventRecord& ev : events) {
            if (ev.start_ns < origin) {
                origin = ev.start_ns;
            }
        }
        if (origin == std::numeric_limits<uint64_t>::max()) {
            origin = 0ULL;
        }
    }

    // Group events by thread ID deterministically
    std::map<uint32_t, std::vector<const ProfileEventRecord*>> by_thread;
    for (const ProfileEventRecord& ev : events) {
        by_thread[ev.tid].push_back(&ev);
    }

    std::vector<FrameDebugCpuNode> roots;
    for (auto& [tid, list] : by_thread) {
        std::sort(list.begin(), list.end(), [](const ProfileEventRecord* a, const ProfileEventRecord* b) {
            if (a->start_ns != b->start_ns) return a->start_ns < b->start_ns;
            if (a->depth != b->depth) return a->depth < b->depth;
            if (a->end_ns != b->end_ns) return a->end_ns > b->end_ns;
            return a->name < b->name;
        });

        std::string tname;
        if (auto it = thread_names.find(tid); it != thread_names.end() && !it->second.empty()) {
            tname = it->second;
        } else {
            tname = "Thread-" + std::to_string(tid);
        }

        // Build nested tree using an explicit node pool + parent stack for safety
        struct TempNode {
            FrameDebugCpuNode data;
            uint64_t start_ns = 0;
            uint64_t end_ns = 0;
            std::vector<size_t> child_indices;
        };
        std::vector<TempNode> pool;
        pool.reserve(list.size());
        std::vector<size_t> thread_roots;
        std::vector<size_t> stack;

        for (const ProfileEventRecord* ev : list) {
            const uint64_t s_ns = ev->start_ns;
            const uint64_t e_ns = std::max(ev->start_ns, ev->end_ns);
            const uint64_t dur_ns = e_ns - s_ns;
            const uint64_t self_ns = std::min(ev->self_ns, dur_ns);

            FrameDebugCpuNode node{};
            node.name = ev->name;
            node.category = ev->category.empty() ? std::string("cpu") : ev->category;
            node.tid = tid;
            node.thread_name = tname;
            node.depth = ev->depth;
            node.start_us = (s_ns >= origin) ? static_cast<double>(s_ns - origin) * 1e-3 : 0.0;
            node.end_us = (e_ns >= origin) ? static_cast<double>(e_ns - origin) * 1e-3 : node.start_us;
            node.inclusive_ms = static_cast<double>(dur_ns) * 1e-6;
            node.self_ms = static_cast<double>(self_ns) * 1e-6;

            // Pop spans from the stack that cannot be the parent of this span
            while (!stack.empty()) {
                const TempNode& top = pool[stack.back()];
                const bool encloses = (top.data.depth < node.depth) &&
                                      (top.start_ns <= s_ns) &&
                                      (top.end_ns >= e_ns);
                if (encloses) {
                    break;
                }
                stack.pop_back();
            }

            const size_t idx = pool.size();
            pool.push_back(TempNode{std::move(node), s_ns, e_ns, {}});
            if (stack.empty()) {
                thread_roots.push_back(idx);
            } else {
                pool[stack.back()].child_indices.push_back(idx);
            }
            stack.push_back(idx);
        }

        std::function<FrameDebugCpuNode(size_t)> materialize = [&](size_t idx) -> FrameDebugCpuNode {
            FrameDebugCpuNode out = std::move(pool[idx].data);
            out.children.reserve(pool[idx].child_indices.size());
            double children_ms = 0.0;
            for (size_t cidx : pool[idx].child_indices) {
                FrameDebugCpuNode child = materialize(cidx);
                children_ms += child.inclusive_ms;
                out.children.push_back(std::move(child));
            }
            // If self_ms was 0 on a synthetic event without precomputed self_ns, derive it cleanly
            if (out.self_ms == 0.0 && out.inclusive_ms > 0.0 && !out.children.empty()) {
                out.self_ms = std::max(0.0, out.inclusive_ms - children_ms);
            } else if (out.self_ms == 0.0 && out.inclusive_ms > 0.0 && out.children.empty()) {
                out.self_ms = out.inclusive_ms;
            }
            return out;
        };

        for (size_t ridx : thread_roots) {
            roots.push_back(materialize(ridx));
        }
    }

    return roots;
}

std::string memory_snapshot_to_json(const MemoryDebugSnapshot& snapshot) {
    std::string out;
    out.reserve(4096u);
    append_memory_snapshot_json_impl(out, snapshot, 0);
    out += "\n";
    return out;
}

std::string memory_diff_to_json(const MemoryDiffReport& diff) {
    std::string out;
    out.reserve(2048u);
    out += "{\n";
    out += "  \"before_label\": ";
    append_json_string(out, diff.before_label);
    out += ",\n  \"after_label\": ";
    append_json_string(out, diff.after_label);
    out += ",\n  \"before_frame\": " + std::to_string(diff.before_frame);
    out += ",\n  \"after_frame\": " + std::to_string(diff.after_frame);
    out += ",\n  \"has_growth\": ";
    out += diff.has_growth() ? "true" : "false";
    out += ",\n  \"cpu_total_delta_bytes\": " + std::to_string(diff.cpu_total_delta_bytes);
    out += ",\n  \"process_rss_delta_bytes\": " + std::to_string(diff.process_rss_delta_bytes);
    out += ",\n  \"gpu_used_delta_bytes\": " + std::to_string(diff.gpu_used_delta_bytes);
    out += ",\n  \"gpu_allocated_delta_bytes\": " + std::to_string(diff.gpu_allocated_delta_bytes);
    out += ",\n  \"residency_cpu_delta_bytes\": " + std::to_string(diff.residency_cpu_delta_bytes);
    out += ",\n  \"residency_gpu_delta_bytes\": " + std::to_string(diff.residency_gpu_delta_bytes);

    auto append_deltas = [&](const char* key, const std::vector<MemoryTagDelta>& list) {
        out += ",\n  \"";
        out += key;
        out += "\": [";
        if (!list.empty()) {
            out += "\n";
            for (size_t i = 0u; i < list.size(); ++i) {
                const auto& d = list[i];
                out += "    {\"name\": ";
                append_json_string(out, d.name);
                out += ", \"before_bytes\": " + std::to_string(d.before_bytes) +
                       ", \"after_bytes\": " + std::to_string(d.after_bytes) +
                       ", \"delta_bytes\": " + std::to_string(d.delta_bytes) +
                       ", \"delta_allocs\": " + std::to_string(d.delta_allocs) +
                       ", \"delta_frees\": " + std::to_string(d.delta_frees) + "}";
                if (i + 1u < list.size()) out += ",";
                out += "\n";
            }
            out += "  ";
        }
        out += "]";
    };

    append_deltas("cpu_tag_deltas", diff.cpu_tag_deltas);
    append_deltas("gpu_category_deltas", diff.gpu_category_deltas);

    out += ",\n  \"suspected_leaks\": [";
    for (size_t i = 0u; i < diff.suspected_leaks.size(); ++i) {
        if (i > 0u) out += ", ";
        append_json_string(out, diff.suspected_leaks[i]);
    }
    out += "]\n}\n";
    return out;
}

std::string frame_debug_capture_to_json(const FrameDebugCapture& capture) {
    std::string out;
    out.reserve(8192u + capture.passes.size() * 512u + capture.resources.size() * 256u);

    out += "{\n";
    out += "  \"schema_version\": 1,\n";
    out += "  \"frame_index\": " + std::to_string(capture.frame_index) + ",\n";
    out += "  \"fixed_tick\": " + std::to_string(capture.fixed_tick) + ",\n";
    out += "  \"cpu_frame_ms\": ";
    append_json_f64(out, capture.cpu_frame_ms);
    out += ",\n  \"gpu_frame_ms\": ";
    append_json_f64(out, capture.gpu_frame_ms);
    out += ",\n  \"backend\": ";
    append_json_string(out, capture.backend);
    out += ",\n  \"gpu_name\": ";
    append_json_string(out, capture.gpu_name);
    out += ",\n  \"width\": " + std::to_string(capture.width);
    out += ",\n  \"height\": " + std::to_string(capture.height);
    out += ",\n  \"render_width\": " + std::to_string(capture.render_width);
    out += ",\n  \"render_height\": " + std::to_string(capture.render_height);
    out += ",\n  \"total_unaliased_bytes\": " + std::to_string(capture.total_unaliased_bytes);
    out += ",\n  \"total_aliased_bytes\": " + std::to_string(capture.total_aliased_bytes);
    out += ",\n  \"alias_savings_bytes\": " + std::to_string(capture.alias_savings_bytes);
    out += ",\n  \"total_barrier_batches\": " + std::to_string(capture.total_barrier_batches);
    out += ",\n  \"total_draw_calls\": " + std::to_string(capture.total_draw_calls);
    out += ",\n  \"total_compute_dispatches\": " + std::to_string(capture.total_compute_dispatches);
    out += ",\n  \"total_meshlet_dispatches\": " + std::to_string(capture.total_meshlet_dispatches);
    out += ",\n  \"total_triangles\": " + std::to_string(capture.total_triangles);
    out += ",\n  \"total_instances\": " + std::to_string(capture.total_instances);
    out += ",\n  \"total_pipeline_binds\": " + std::to_string(capture.total_pipeline_binds);

    // Passes
    out += ",\n  \"passes\": [";
    if (!capture.passes.empty()) {
        out += "\n";
        for (size_t i = 0u; i < capture.passes.size(); ++i) {
            const FrameDebugPass& p = capture.passes[i];
            out += "    {\n";
            out += "      \"pass_index\": " + std::to_string(p.pass_index) + ",\n";
            out += "      \"declaration_index\": " + std::to_string(p.declaration_index) + ",\n";
            out += "      \"name\": ";
            append_json_string(out, p.name);
            out += ",\n      \"stage\": ";
            append_json_string(out, p.stage);
            out += ",\n      \"culled\": ";
            out += p.culled ? "true" : "false";
            out += ",\n      \"depends_on\": [";
            for (size_t j = 0u; j < p.depends_on.size(); ++j) {
                if (j > 0u) out += ", ";
                out += std::to_string(p.depends_on[j]);
            }
            out += "],\n      \"reads\": [";
            for (size_t j = 0u; j < p.reads.size(); ++j) {
                if (j > 0u) out += ", ";
                append_json_string(out, p.reads[j]);
            }
            out += "],\n      \"writes\": [";
            for (size_t j = 0u; j < p.writes.size(); ++j) {
                if (j > 0u) out += ", ";
                append_json_string(out, p.writes[j]);
            }
            out += "],\n      \"barriers\": [";
            if (!p.barriers.empty()) {
                out += "\n";
                for (size_t j = 0u; j < p.barriers.size(); ++j) {
                    const FrameDebugBarrier& b = p.barriers[j];
                    out += "        {\"resource_name\": ";
                    append_json_string(out, b.resource_name);
                    out += ", \"is_image\": " + std::string(b.is_image ? "true" : "false");
                    out += ", \"src_layout\": ";
                    append_json_string(out, b.src_layout);
                    out += ", \"dst_layout\": ";
                    append_json_string(out, b.dst_layout);
                    out += ", \"src_stage\": ";
                    append_json_string(out, b.src_stage);
                    out += ", \"dst_stage\": ";
                    append_json_string(out, b.dst_stage);
                    out += ", \"src_access\": ";
                    append_json_string(out, b.src_access);
                    out += ", \"dst_access\": ";
                    append_json_string(out, b.dst_access);
                    out += "}";
                    if (j + 1u < p.barriers.size()) out += ",";
                    out += "\n";
                }
                out += "      ";
            }
            out += "],\n";
            out += "      \"draw_calls\": " + std::to_string(p.draw_calls) + ",\n";
            out += "      \"meshlet_dispatches\": " + std::to_string(p.meshlet_dispatches) + ",\n";
            out += "      \"compute_dispatches\": " + std::to_string(p.compute_dispatches) + ",\n";
            out += "      \"triangles\": " + std::to_string(p.triangles) + ",\n";
            out += "      \"instances\": " + std::to_string(p.instances) + ",\n";
            out += "      \"pipeline_binds\": " + std::to_string(p.pipeline_binds) + ",\n";
            out += "      \"gpu_ms\": ";
            append_json_f64(out, p.gpu_ms);
            out += ",\n      \"cpu_submit_ms\": ";
            append_json_f64(out, p.cpu_submit_ms);
            out += ",\n      \"preview_png_path\": ";
            append_json_string(out, p.preview_png_path);
            out += ",\n      \"preview_width\": " + std::to_string(p.preview_width);
            out += ",\n      \"preview_height\": " + std::to_string(p.preview_height) + "\n";
            out += "    }";
            if (i + 1u < capture.passes.size()) out += ",";
            out += "\n";
        }
        out += "  ";
    }
    out += "]";

    // Resources
    out += ",\n  \"resources\": [";
    if (!capture.resources.empty()) {
        out += "\n";
        for (size_t i = 0u; i < capture.resources.size(); ++i) {
            const FrameDebugResource& r = capture.resources[i];
            out += "    {\"name\": ";
            append_json_string(out, r.name);
            out += ", \"is_image\": " + std::string(r.is_image ? "true" : "false");
            out += ", \"format\": ";
            append_json_string(out, r.format);
            out += ", \"width\": " + std::to_string(r.width);
            out += ", \"height\": " + std::to_string(r.height);
            out += ", \"depth\": " + std::to_string(r.depth);
            out += ", \"mip_levels\": " + std::to_string(r.mip_levels);
            out += ", \"array_layers\": " + std::to_string(r.array_layers);
            out += ", \"transient\": " + std::string(r.transient ? "true" : "false");
            out += ", \"alive\": " + std::string(r.alive ? "true" : "false");
            out += ", \"is_output\": " + std::string(r.is_output ? "true" : "false");
            out += ", \"first_pass\": " + std::to_string(r.first_pass);
            out += ", \"last_pass\": " + std::to_string(r.last_pass);
            out += ", \"size_bytes\": " + std::to_string(r.size_bytes);
            out += ", \"aliased_offset_bytes\": " + std::to_string(r.aliased_offset_bytes) + "}";
            if (i + 1u < capture.resources.size()) out += ",";
            out += "\n";
        }
        out += "  ";
    }
    out += "]";

    // Hierarchical CPU flame graph
    out += ",\n  \"cpu_flame_graph\": [";
    if (!capture.cpu_flame_roots.empty()) {
        out += "\n";
        for (size_t i = 0u; i < capture.cpu_flame_roots.size(); ++i) {
            append_cpu_node_json(out, capture.cpu_flame_roots[i], 4);
            if (i + 1u < capture.cpu_flame_roots.size()) out += ",";
            out += "\n";
        }
        out += "  ";
    }
    out += "]";

    // Upscaler telemetry
    {
        const FrameDebugUpscalerTelemetry& u = capture.upscaler;
        out += ",\n  \"upscaler\": {\n";
        out += "    \"enabled\": " + std::string(u.enabled ? "true" : "false") + ",\n";
        out += "    \"active\": " + std::string(u.active ? "true" : "false") + ",\n";
        out += "    \"requested_backend\": ";
        append_json_string(out, u.requested_backend);
        out += ",\n    \"active_backend\": ";
        append_json_string(out, u.active_backend);
        out += ",\n    \"quality\": ";
        append_json_string(out, u.quality);
        out += ",\n    \"render_width\": " + std::to_string(u.render_width);
        out += ",\n    \"render_height\": " + std::to_string(u.render_height);
        out += ",\n    \"display_width\": " + std::to_string(u.display_width);
        out += ",\n    \"display_height\": " + std::to_string(u.display_height);
        out += ",\n    \"dispatch_failures\": " + std::to_string(u.dispatch_failures);
        out += ",\n    \"consecutive_failures\": " + std::to_string(u.consecutive_failures);
        out += ",\n    \"recovery_fallbacks\": " + std::to_string(u.recovery_fallbacks);
        out += ",\n    \"history_resets\": " + std::to_string(u.history_resets);
        out += ",\n    \"circuit_breaker_threshold\": " + std::to_string(u.circuit_breaker_threshold);
        out += ",\n    \"fallback_active\": " + std::string(u.fallback_active ? "true" : "false");
        out += ",\n    \"circuit_breaker_tripped\": " + std::string(u.circuit_breaker_tripped ? "true" : "false");
        out += ",\n    \"last_error_code\": ";
        append_json_string(out, u.last_error_code);
        out += ",\n    \"last_error_message\": ";
        append_json_string(out, u.last_error_message);
        out += ",\n    \"fallback_reason\": ";
        append_json_string(out, u.fallback_reason);
        out += "\n  }";
    }

    // Pipeline prewarm & hitch telemetry
    {
        const PipelineHitchStats& ph = capture.pipeline_hitch;
        out += ",\n  \"pipeline_hitch\": {\n";
        out += "    \"cache_hits\": " + std::to_string(ph.cache_hits) + ",\n";
        out += "    \"cache_misses\": " + std::to_string(ph.cache_misses) + ",\n";
        out += "    \"cache_invalidations\": " + std::to_string(ph.cache_invalidations) + ",\n";
        out += "    \"cache_quarantined\": " + std::to_string(ph.cache_quarantined) + ",\n";
        out += "    \"cache_hit_rate\": ";
        append_json_f64(out, ph.cache_hit_rate());
        out += ",\n    \"async_jobs_submitted\": " + std::to_string(ph.async_jobs_submitted);
        out += ",\n    \"async_jobs_completed\": " + std::to_string(ph.async_jobs_completed);
        out += ",\n    \"async_jobs_failed\": " + std::to_string(ph.async_jobs_failed);
        out += ",\n    \"async_jobs_deduped\": " + std::to_string(ph.async_jobs_deduped);
        out += ",\n    \"async_jobs_cancelled\": " + std::to_string(ph.async_jobs_cancelled);
        out += ",\n    \"async_jobs_pending\": " + std::to_string(ph.async_jobs_pending);
        out += ",\n    \"fallback_draws_while_compiling\": " + std::to_string(ph.fallback_draws_while_compiling);
        out += ",\n    \"sync_compile_stalls\": " + std::to_string(ph.sync_compile_stalls);
        out += ",\n    \"promoted_pipelines\": " + std::to_string(ph.promoted_pipelines);
        out += ",\n    \"deferred_pipelines_destroyed\": " + std::to_string(ph.deferred_pipelines_destroyed);
        out += ",\n    \"max_main_thread_compile_ms\": ";
        append_json_f64(out, ph.max_main_thread_compile_ms);
        out += ",\n    \"total_bg_compile_ms\": ";
        append_json_f64(out, ph.total_bg_compile_ms);
        out += ",\n    \"p99_frame_ms\": ";
        append_json_f64(out, ph.p99_frame_ms);
        out += ",\n    \"p999_frame_ms\": ";
        append_json_f64(out, ph.p999_frame_ms);
        out += ",\n    \"hitch_count\": " + std::to_string(ph.hitch_count);
        out += ",\n    \"hitch_threshold_ms\": ";
        append_json_f64(out, ph.hitch_threshold_ms);
        out += ",\n    \"total_frames_recorded\": " + std::to_string(ph.total_frames_recorded);
        out += "\n  }";
    }

    // Memory snapshot
    out += ",\n  \"memory\":\n";
    append_memory_snapshot_json_impl(out, capture.memory, 2);
    out += "\n}\n";
    return out;
}

std::string frame_debug_capture_to_chrome_trace_json(const FrameDebugCapture& capture) {
    const uint64_t pid = os_pid();
    std::string out;
    out.reserve(4096u + capture.passes.size() * 256u);
    out += "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n";

    bool first = true;
    auto sep = [&]() {
        if (!first) out += ",\n";
        first = false;
    };

    sep();
    out += "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":" + std::to_string(pid) +
           ",\"tid\":0,\"args\":{\"name\":\"StratumFrameCapture\"}}";

    // Collect distinct CPU threads from flame roots
    std::map<uint32_t, std::string> threads;
    std::function<void(const FrameDebugCpuNode&)> gather_threads = [&](const FrameDebugCpuNode& n) {
        if (!threads.contains(n.tid)) {
            threads[n.tid] = n.thread_name.empty() ? ("Thread-" + std::to_string(n.tid)) : n.thread_name;
        }
        for (const auto& c : n.children) gather_threads(c);
    };
    for (const auto& r : capture.cpu_flame_roots) gather_threads(r);

    for (const auto& [tid, name] : threads) {
        sep();
        out += "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":" + std::to_string(pid) +
               ",\"tid\":" + std::to_string(tid) + ",\"args\":{\"name\":";
        append_json_string(out, name);
        out += "}}";
    }

    if (!capture.passes.empty()) {
        sep();
        const std::string gpu_track_name =
            "GPU RenderGraph (" +
            (capture.backend.empty() ? std::string("Vulkan") : capture.backend) + ")";
        out += "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":" + std::to_string(pid) +
               ",\"tid\":" + std::to_string(Profiler::kGpuTrackTid) +
               ",\"args\":{\"name\":";
        append_json_string(out, gpu_track_name);
        out += "}}";
    }

    // Emit CPU flame-graph nodes as complete ('X') events
    std::function<void(const FrameDebugCpuNode&)> emit_cpu = [&](const FrameDebugCpuNode& n) {
        sep();
        const double start_safe = (std::isfinite(n.start_us) && n.start_us >= 0.0) ? n.start_us : 0.0;
        const double end_safe = (std::isfinite(n.end_us) && n.end_us >= start_safe) ? n.end_us : start_safe;
        const double dur_us = std::max(0.0, end_safe - start_safe);
        out += "{\"name\":";
        append_json_string(out, n.name);
        out += ",\"cat\":";
        append_json_string(out, n.category.empty() ? "cpu" : n.category);
        out += ",\"ph\":\"X\",\"pid\":" + std::to_string(pid) +
               ",\"tid\":" + std::to_string(n.tid) + ",\"ts\":";
        append_json_f64(out, start_safe);
        out += ",\"dur\":";
        append_json_f64(out, dur_us);
        out += ",\"args\":{\"depth\":" + std::to_string(n.depth) + ",\"self_ms\":";
        append_json_f64(out, n.self_ms);
        out += ",\"frame\":" + std::to_string(capture.frame_index) + "}}";
        for (const auto& c : n.children) emit_cpu(c);
    };
    for (const auto& r : capture.cpu_flame_roots) emit_cpu(r);

    // Emit RenderGraph passes sequentially along the GPU timeline track
    double gpu_cursor_us = 0.0;
    for (const FrameDebugPass& p : capture.passes) {
        if (p.culled) continue;
        const double gpu_ms_safe = (std::isfinite(p.gpu_ms) && p.gpu_ms > 0.0) ? p.gpu_ms : 0.0;
        const double cpu_ms_safe = (std::isfinite(p.cpu_submit_ms) && p.cpu_submit_ms > 0.0) ? p.cpu_submit_ms : 0.0;
        const double raw_us = (gpu_ms_safe > 0.0 ? gpu_ms_safe : cpu_ms_safe) * 1000.0;
        const double dur_us = (std::isfinite(raw_us) && raw_us > 1.0) ? raw_us : 1.0;
        sep();
        out += "{\"name\":";
        append_json_string(out, p.name);
        out += ",\"cat\":\"render_graph\",\"ph\":\"X\",\"pid\":" + std::to_string(pid) +
               ",\"tid\":" + std::to_string(Profiler::kGpuTrackTid) + ",\"ts\":";
        append_json_f64(out, gpu_cursor_us);
        out += ",\"dur\":";
        append_json_f64(out, dur_us);
        out += ",\"args\":{\"stage\":";
        append_json_string(out, p.stage);
        out += ",\"draws\":" + std::to_string(p.draw_calls) +
               ",\"triangles\":" + std::to_string(p.triangles) +
               ",\"pipeline_binds\":" + std::to_string(p.pipeline_binds) +
               ",\"barriers\":" + std::to_string(p.barriers.size()) +
               ",\"gpu_ms\":";
        append_json_f64(out, p.gpu_ms);
        out += ",\"cpu_submit_ms\":";
        append_json_f64(out, p.cpu_submit_ms);
        out += "}}";
        gpu_cursor_us += dur_us;
    }

    // Emit memory counter events
    sep();
    out += "{\"name\":\"Memory\",\"cat\":\"memory\",\"ph\":\"C\",\"pid\":" + std::to_string(pid) +
           ",\"tid\":0,\"ts\":0.0,\"args\":{\"cpu_live_mb\":";
    append_json_f64(out, static_cast<double>(capture.memory.cpu_total_live_bytes) / (1024.0 * 1024.0));
    out += ",\"gpu_used_mb\":";
    append_json_f64(out, static_cast<double>(capture.memory.gpu_tracked_used_bytes) / (1024.0 * 1024.0));
    out += ",\"rss_mb\":";
    append_json_f64(out, static_cast<double>(capture.memory.process.rss_bytes) / (1024.0 * 1024.0));
    out += "}}";

    out += "\n]}\n";
    return out;
}

Status export_frame_debug_capture_json(const std::filesystem::path& path,
                                       const FrameDebugCapture& capture) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Frame debug capture JSON path cannot be empty"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for frame capture JSON: " + ec.message()));
        }
    }
    const std::string payload = frame_debug_capture_to_json(capture);
    return os_write_file_atomic_durable(path, payload, "framecap");
}

Status export_frame_debug_chrome_trace(const std::filesystem::path& path,
                                       const FrameDebugCapture& capture) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Frame debug Chrome Trace path cannot be empty"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for Chrome Trace: " + ec.message()));
        }
    }
    const std::string payload = frame_debug_capture_to_chrome_trace_json(capture);
    return os_write_file_atomic_durable(path, payload, "frametrace");
}

} // namespace stratum::core
