#include "stratum/core/profiler.hpp"

#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stratum::core {

namespace {

static_assert((Profiler::kThreadRingCapacity & (Profiler::kThreadRingCapacity - 1u)) == 0u,
              "kThreadRingCapacity must be a power of 2");
constexpr uint64_t kRingMask = static_cast<uint64_t>(Profiler::kThreadRingCapacity - 1u);
constexpr size_t kMaxRetiredEvents = 65536u;
constexpr size_t kMaxPendingGpuSpans = 16384u;
constexpr size_t kMaxEventsPerFrame = 65536u;

template <typename T>
struct ProfilerAllocator {
    using value_type = T;

    ProfilerAllocator() noexcept = default;
    template <typename U>
    ProfilerAllocator(const ProfilerAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n == 0u) return nullptr;
        return tracked_container_alloc<T>(n * sizeof(T), alignof(T), MemoryTag::Core);
    }

    void deallocate(T* p, size_t n) noexcept {
        if (!p || n == 0u) return;
        tracked_container_free(p, n * sizeof(T), MemoryTag::Core);
    }

    template <typename U>
    bool operator==(const ProfilerAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using ProfVec = std::vector<T, ProfilerAllocator<T>>;

enum class RawEventKind : uint8_t {
    CpuScope = 0,
    Counter = 1
};

struct RawEvent {
    char name[64]{};
    char category[24]{};
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    uint64_t self_ns = 0;
    double counter_value = 0.0;
    uint32_t tid = 0;
    uint32_t depth = 0;
    RawEventKind kind = RawEventKind::CpuScope;
};

struct RawGpuSpan {
    char name[64]{};
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    uint64_t frame_index = 0;
};

inline void copy_cstr(char* dst, size_t cap, std::string_view src) noexcept {
    if (cap == 0u) return;
    const size_t n = std::min(src.size(), cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

// Per-thread SPSC ring buffer allocated via MemoryTracker under MemoryTag::Core.
struct ThreadSlot {
    alignas(64) std::atomic<uint64_t> write_idx{0};
    alignas(64) std::atomic<uint64_t> read_idx{0};
    std::atomic<uint64_t> dropped{0};
    uint32_t tid = 0;
    char thread_name[64]{};
    RawEvent* ring = nullptr;
};

struct StoredFrame {
    uint64_t frame_index = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    ProfVec<RawEvent> cpu_events;
    ProfVec<RawEvent> counters;
    ProfVec<RawGpuSpan> gpu_spans;
};

std::atomic<bool> g_profiler_alive{false};

struct ProfilerState {
    std::atomic<bool> enabled{false};
    std::atomic<uint32_t> in_flight_pushes{0};
    std::atomic<uint64_t> epoch{1};
    std::atomic<uint32_t> next_tid{1};
    std::atomic<uint64_t> dropped_total{0};
    std::atomic<uint64_t> frame_counter{0};

    std::mutex lifecycle_mutex; // Strict lock order: lifecycle_mutex -> registry_mutex
    std::mutex registry_mutex;

    ProfVec<ThreadSlot*> slots;
    ProfVec<RawEvent> retired_events;
    ProfVec<RawGpuSpan> pending_gpu_spans;
    ProfVec<StoredFrame> history;
    uint32_t history_write_pos = 0;
    uint32_t history_count = 0;
    uint64_t current_frame_start_ns = 0;
    uint64_t base_time_ns = 0;

    std::unordered_map<uint32_t, std::string> thread_names;

    ProfilerState() {
        g_profiler_alive.store(true, std::memory_order_release);
    }

    ~ProfilerState() {
        clear_locked_all(true);
        g_profiler_alive.store(false, std::memory_order_release);
    }

    void free_slot(ThreadSlot* slot) noexcept {
        if (!slot) return;
        if (slot->ring) {
            tracked_free(slot->ring,
                         static_cast<size_t>(Profiler::kThreadRingCapacity) * sizeof(RawEvent),
                         MemoryTag::Core);
            slot->ring = nullptr;
        }
        std::destroy_at(slot);
        tracked_free(slot, sizeof(ThreadSlot), MemoryTag::Core);
    }

    void drain_slot_unlocked(ThreadSlot* slot, ProfVec<RawEvent>& out, size_t max_out) {
        if (!slot || !slot->ring) return;
        uint64_t r = slot->read_idx.load(std::memory_order_relaxed);
        const uint64_t w = slot->write_idx.load(std::memory_order_acquire);
        const uint64_t drop = slot->dropped.exchange(0, std::memory_order_relaxed);
        if (drop > 0u) {
            dropped_total.fetch_add(drop, std::memory_order_relaxed);
        }
        while (r < w) {
            if (out.size() < max_out) {
                out.push_back(slot->ring[r & kRingMask]);
            } else {
                dropped_total.fetch_add(1, std::memory_order_relaxed);
            }
            ++r;
        }
        slot->read_idx.store(r, std::memory_order_release);
    }

    void clear_locked_all(bool disable_permanently) noexcept {
        std::scoped_lock life_lock(lifecycle_mutex);
        const bool prev_enabled = enabled.exchange(false, std::memory_order_seq_cst);

        // Wait for any in-flight hot-path pushes to finish (Dekker seq_cst handshake).
        while (in_flight_pushes.load(std::memory_order_seq_cst) != 0u) {
            std::this_thread::yield();
        }

        {
            std::scoped_lock reg_lock(registry_mutex);
            epoch.fetch_add(1, std::memory_order_acq_rel);

            for (ThreadSlot* s : slots) {
                free_slot(s);
            }
            ProfVec<ThreadSlot*>().swap(slots);
            ProfVec<RawEvent>().swap(retired_events);
            ProfVec<RawGpuSpan>().swap(pending_gpu_spans);
            for (StoredFrame& f : history) {
                ProfVec<RawEvent>().swap(f.cpu_events);
                ProfVec<RawEvent>().swap(f.counters);
                ProfVec<RawGpuSpan>().swap(f.gpu_spans);
            }
            ProfVec<StoredFrame>().swap(history);
            thread_names.clear();
            history_write_pos = 0;
            history_count = 0;
            current_frame_start_ns = 0;
            base_time_ns = 0;
            frame_counter.store(0, std::memory_order_relaxed);
            dropped_total.store(0, std::memory_order_relaxed);
        }

        if (!disable_permanently) {
            enabled.store(prev_enabled, std::memory_order_seq_cst);
        }
    }
};

ProfilerState& state() {
    static ProfilerState instance;
    return instance;
}

struct ThreadLocalProfiler {
    uint32_t tid = 0;
    uint32_t depth = 0;
    uint64_t bound_epoch = 0;
    ThreadSlot* slot = nullptr;
    char pending_name[64]{};
    std::array<uint64_t, Profiler::kMaxScopeDepth> child_time_ns{};

    explicit ThreadLocalProfiler(ProfilerState& st) noexcept {
        tid = st.next_tid.fetch_add(1u, std::memory_order_relaxed);
    }

    ~ThreadLocalProfiler() noexcept {
        if (!g_profiler_alive.load(std::memory_order_acquire)) {
            return;
        }
        ProfilerState& st = state();
        std::scoped_lock lock(st.registry_mutex);
        if (slot != nullptr && bound_epoch == st.epoch.load(std::memory_order_acquire)) {
            st.drain_slot_unlocked(slot, st.retired_events, kMaxRetiredEvents);
            auto it = std::find(st.slots.begin(), st.slots.end(), slot);
            if (it != st.slots.end()) {
                st.slots.erase(it);
            }
            st.free_slot(slot);
        }
        slot = nullptr;
        bound_epoch = 0;
    }
};

ThreadLocalProfiler& tls_profiler() noexcept {
    ProfilerState& st = state();
    thread_local ThreadLocalProfiler tls(st);
    return tls;
}

ThreadSlot* ensure_thread_slot(ProfilerState& st, ThreadLocalProfiler& tls, uint64_t ep) noexcept {
    if (tls.slot != nullptr && tls.bound_epoch == ep) {
        return tls.slot;
    }
    std::scoped_lock lock(st.registry_mutex);
    const uint64_t cur_ep = st.epoch.load(std::memory_order_acquire);
    if (cur_ep != ep) {
        return nullptr;
    }
    if (tls.slot != nullptr && tls.bound_epoch == cur_ep) {
        return tls.slot;
    }
    if (tls.tid == 0u) {
        tls.tid = st.next_tid.fetch_add(1u, std::memory_order_relaxed);
    }

    void* slot_mem = tracked_alloc(sizeof(ThreadSlot), alignof(ThreadSlot), MemoryTag::Core);
    ThreadSlot* s = std::construct_at(static_cast<ThreadSlot*>(slot_mem));
    s->tid = tls.tid;
    if (tls.pending_name[0] != '\0') {
        copy_cstr(s->thread_name, sizeof(s->thread_name), tls.pending_name);
    } else {
        std::snprintf(s->thread_name, sizeof(s->thread_name), "Thread-%u", s->tid);
    }
    s->ring = static_cast<RawEvent*>(
        tracked_alloc(static_cast<size_t>(Profiler::kThreadRingCapacity) * sizeof(RawEvent),
                      64,
                      MemoryTag::Core));
    std::uninitialized_value_construct_n(s->ring, Profiler::kThreadRingCapacity);

    st.slots.push_back(s);
    st.thread_names[s->tid] = s->thread_name;
    tls.slot = s;
    tls.bound_epoch = cur_ep;
    return s;
}

void push_raw_event_hot(const RawEvent& ev) noexcept {
    ProfilerState& st = state();
    st.in_flight_pushes.fetch_add(1u, std::memory_order_seq_cst);
    if (!st.enabled.load(std::memory_order_seq_cst)) {
        st.in_flight_pushes.fetch_sub(1u, std::memory_order_release);
        return;
    }

    const uint64_t ep = st.epoch.load(std::memory_order_acquire);
    ThreadLocalProfiler& tls = tls_profiler();
    ThreadSlot* s = ensure_thread_slot(st, tls, ep);
    if (s && s->ring) {
        const uint64_t w = s->write_idx.load(std::memory_order_relaxed);
        const uint64_t r = s->read_idx.load(std::memory_order_acquire);
        if (w - r < static_cast<uint64_t>(Profiler::kThreadRingCapacity)) {
            RawEvent& dst = s->ring[w & kRingMask];
            dst = ev;
            dst.tid = s->tid;
            s->write_idx.store(w + 1u, std::memory_order_release);
        } else {
            s->dropped.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    st.in_flight_pushes.fetch_sub(1u, std::memory_order_release);
}

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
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

void append_f64(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out += "0.0";
        return;
    }
    char buf[64];
    if (std::abs(v) >= 1e15) {
        std::snprintf(buf, sizeof(buf), "%.12e", v);
    } else {
        std::snprintf(buf, sizeof(buf), "%.3f", v);
    }
    out += buf;
}

} // namespace

uint64_t Profiler::now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

void Profiler::set_enabled(bool enabled) noexcept {
    ProfilerState& st = state();
    std::scoped_lock life_lock(st.lifecycle_mutex);
    st.enabled.store(enabled, std::memory_order_seq_cst);
}

bool Profiler::is_enabled() noexcept {
    return state().enabled.load(std::memory_order_relaxed);
}

void Profiler::set_thread_name(std::string_view name) {
    if (name.empty()) return;
    ThreadLocalProfiler& tls = tls_profiler();
    copy_cstr(tls.pending_name, sizeof(tls.pending_name), name);

    ProfilerState& st = state();
    if (!st.enabled.load(std::memory_order_relaxed)) {
        return;
    }
    std::scoped_lock lock(st.registry_mutex);
    if (!st.enabled.load(std::memory_order_acquire)) {
        return;
    }
    st.thread_names[tls.tid] = std::string(tls.pending_name);
    if (tls.slot != nullptr && tls.bound_epoch == st.epoch.load(std::memory_order_acquire)) {
        copy_cstr(tls.slot->thread_name, sizeof(tls.slot->thread_name), tls.pending_name);
    }
}

uint32_t Profiler::current_thread_id() noexcept {
    return tls_profiler().tid;
}

uint32_t Profiler::enter_scope(uint64_t& out_start_ns) noexcept {
    out_start_ns = now_ns();
    ThreadLocalProfiler& tls = tls_profiler();
    const uint32_t d = tls.depth;
    if (d < kMaxScopeDepth) {
        tls.child_time_ns[d] = 0;
    }
    ++tls.depth;
    return d;
}

void Profiler::exit_scope(std::string_view name,
                          std::string_view category,
                          uint32_t depth,
                          uint64_t start_ns) noexcept {
    const uint64_t end_ns = now_ns();
    ThreadLocalProfiler& tls = tls_profiler();
    if (tls.depth > 0u) {
        --tls.depth;
    }

    const uint64_t dur_ns = (end_ns >= start_ns) ? (end_ns - start_ns) : 0ULL;
    const uint64_t child_ns = (depth < kMaxScopeDepth) ? tls.child_time_ns[depth] : 0ULL;
    const uint64_t self_ns = (dur_ns > child_ns) ? (dur_ns - child_ns) : 0ULL;
    if (depth > 0u && (depth - 1u) < kMaxScopeDepth) {
        tls.child_time_ns[depth - 1u] += dur_ns;
    }

    if (!state().enabled.load(std::memory_order_relaxed)) {
        return;
    }

    RawEvent ev{};
    copy_cstr(ev.name, sizeof(ev.name), name);
    copy_cstr(ev.category, sizeof(ev.category), category.empty() ? "cpu" : category);
    ev.start_ns = start_ns;
    ev.end_ns = end_ns;
    ev.self_ns = self_ns;
    ev.depth = depth;
    ev.kind = RawEventKind::CpuScope;
    push_raw_event_hot(ev);
}

void Profiler::record_counter(std::string_view name, double value) {
    if (!state().enabled.load(std::memory_order_relaxed)) {
        return;
    }
    RawEvent ev{};
    copy_cstr(ev.name, sizeof(ev.name), name);
    copy_cstr(ev.category, sizeof(ev.category), "counter");
    ev.start_ns = now_ns();
    ev.end_ns = ev.start_ns;
    ev.counter_value = std::isfinite(value) ? value : 0.0;
    ev.kind = RawEventKind::Counter;
    push_raw_event_hot(ev);
}

void Profiler::record_gpu_span(std::string_view name,
                               uint64_t start_ns,
                               uint64_t end_ns,
                               uint64_t frame_index) {
    ProfilerState& st = state();
    if (!st.enabled.load(std::memory_order_relaxed)) {
        return;
    }
    RawGpuSpan span{};
    copy_cstr(span.name, sizeof(span.name), name);
    span.start_ns = start_ns;
    span.end_ns = (end_ns >= start_ns) ? end_ns : start_ns;
    span.frame_index = frame_index;

    std::scoped_lock lock(st.registry_mutex);
    if (st.pending_gpu_spans.size() < kMaxPendingGpuSpans) {
        st.pending_gpu_spans.push_back(span);
    } else {
        st.dropped_total.fetch_add(1u, std::memory_order_relaxed);
    }
}

void Profiler::begin_frame() {
    ProfilerState& st = state();
    if (!st.enabled.load(std::memory_order_relaxed)) {
        return;
    }
    const uint64_t t = now_ns();
    std::scoped_lock lock(st.registry_mutex);
    st.current_frame_start_ns = t;
    if (st.base_time_ns == 0u) {
        st.base_time_ns = t;
    }
}

void Profiler::end_frame() {
    ProfilerState& st = state();
    if (!st.enabled.load(std::memory_order_relaxed)) {
        return;
    }
    const uint64_t end_t = now_ns();

    std::scoped_lock lock(st.registry_mutex);
    const uint64_t fidx = st.frame_counter.fetch_add(1u, std::memory_order_relaxed) + 1u;

    if (st.history.size() < kMaxHistoryFrames) {
        st.history.resize(kMaxHistoryFrames);
    }

    StoredFrame& dst = st.history[st.history_write_pos];
    dst.frame_index = fidx;
    dst.end_ns = end_t;
    dst.start_ns = (st.current_frame_start_ns != 0u && st.current_frame_start_ns <= end_t)
        ? st.current_frame_start_ns
        : end_t;
    dst.cpu_events.clear();
    dst.counters.clear();
    dst.gpu_spans.clear();

    ProfVec<RawEvent> harvested;
    if (!st.retired_events.empty()) {
        for (const RawEvent& ev : st.retired_events) {
            if (harvested.size() < kMaxEventsPerFrame) {
                harvested.push_back(ev);
            } else {
                st.dropped_total.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        st.retired_events.clear();
    }

    for (ThreadSlot* s : st.slots) {
        st.drain_slot_unlocked(s, harvested, kMaxEventsPerFrame);
    }

    uint64_t min_ts = dst.start_ns;
    for (const RawEvent& ev : harvested) {
        if (ev.start_ns != 0u && (min_ts == 0u || ev.start_ns < min_ts)) {
            min_ts = ev.start_ns;
        }
        if (ev.kind == RawEventKind::Counter) {
            dst.counters.push_back(ev);
        } else {
            dst.cpu_events.push_back(ev);
        }
    }

    if (!st.pending_gpu_spans.empty()) {
        for (const RawGpuSpan& gs : st.pending_gpu_spans) {
            if (gs.start_ns != 0u && (min_ts == 0u || gs.start_ns < min_ts)) {
                min_ts = gs.start_ns;
            }
            dst.gpu_spans.push_back(gs);
        }
        st.pending_gpu_spans.clear();
    }

    if (dst.start_ns == dst.end_ns && min_ts < dst.end_ns) {
        dst.start_ns = min_ts;
    }
    if (st.base_time_ns == 0u || (min_ts != 0u && min_ts < st.base_time_ns)) {
        st.base_time_ns = (min_ts != 0u) ? min_ts : end_t;
    }

    st.history_write_pos = (st.history_write_pos + 1u) % kMaxHistoryFrames;
    if (st.history_count < kMaxHistoryFrames) {
        ++st.history_count;
    }
    st.current_frame_start_ns = end_t;
}

void Profiler::clear() noexcept {
    state().clear_locked_all(false);
}

void Profiler::shutdown() noexcept {
    state().clear_locked_all(true);
}

uint64_t Profiler::frame_count() noexcept {
    return state().frame_counter.load(std::memory_order_relaxed);
}

uint64_t Profiler::dropped_event_count() noexcept {
    return state().dropped_total.load(std::memory_order_relaxed);
}

ProfilerSnapshot Profiler::snapshot(uint32_t max_frames) {
    ProfilerSnapshot out{};
    ProfilerState& st = state();

    std::scoped_lock lock(st.registry_mutex);
    out.total_frames_recorded = st.frame_counter.load(std::memory_order_relaxed);
    out.dropped_events = st.dropped_total.load(std::memory_order_relaxed);

    const uint32_t want = std::min<uint32_t>(max_frames, st.history_count);

    struct ZoneAccum {
        std::string category;
        uint64_t calls = 0;
        double total_inc_ms = 0.0;
        double total_exc_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
        std::vector<double> samples_ms;
    };
    struct GpuAccum {
        uint64_t calls = 0;
        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
    };

    std::unordered_map<std::string, ZoneAccum> zone_map;
    std::unordered_map<std::string, GpuAccum> gpu_map;
    std::unordered_map<std::string, ProfileCounterRecord> counter_map;
    std::vector<double> frame_durations_ms;
    frame_durations_ms.reserve(want);

    const uint32_t oldest_idx = (st.history_count < kMaxHistoryFrames)
        ? 0u
        : st.history_write_pos;
    const uint32_t skip = (st.history_count > want) ? (st.history_count - want) : 0u;

    for (uint32_t i = 0u; i < want; ++i) {
        const uint32_t idx = (oldest_idx + skip + i) % kMaxHistoryFrames;
        const StoredFrame& f = st.history[idx];

        const double f_ms = (f.end_ns >= f.start_ns)
            ? static_cast<double>(f.end_ns - f.start_ns) * 1e-6
            : 0.0;
        frame_durations_ms.push_back(f_ms);

        ProfileFrameSummary fs{};
        fs.frame_index = f.frame_index;
        fs.start_ns = f.start_ns;
        fs.end_ns = f.end_ns;
        fs.frame_ms = f_ms;
        fs.cpu_event_count = static_cast<uint32_t>(f.cpu_events.size());
        fs.gpu_span_count = static_cast<uint32_t>(f.gpu_spans.size());
        fs.counter_count = static_cast<uint32_t>(f.counters.size());
        out.frames.push_back(fs);

        out.total_cpu_events += f.cpu_events.size();
        out.total_gpu_spans += f.gpu_spans.size();
        out.total_counters += f.counters.size();

        for (const RawEvent& ev : f.cpu_events) {
            const double inc_ms = (ev.end_ns >= ev.start_ns)
                ? static_cast<double>(ev.end_ns - ev.start_ns) * 1e-6
                : 0.0;
            const double exc_ms = static_cast<double>(ev.self_ns) * 1e-6;
            auto& acc = zone_map[ev.name];
            if (acc.category.empty()) acc.category = ev.category;
            ++acc.calls;
            acc.total_inc_ms += inc_ms;
            acc.total_exc_ms += exc_ms;
            acc.min_ms = std::min(acc.min_ms, inc_ms);
            acc.max_ms = std::max(acc.max_ms, inc_ms);
            acc.samples_ms.push_back(inc_ms);
        }

        for (const RawGpuSpan& gs : f.gpu_spans) {
            const double dur_ms = (gs.end_ns >= gs.start_ns)
                ? static_cast<double>(gs.end_ns - gs.start_ns) * 1e-6
                : 0.0;
            auto& acc = gpu_map[gs.name];
            ++acc.calls;
            acc.total_ms += dur_ms;
            acc.min_ms = std::min(acc.min_ms, dur_ms);
            acc.max_ms = std::max(acc.max_ms, dur_ms);
        }

        for (const RawEvent& cv : f.counters) {
            counter_map[cv.name] = ProfileCounterRecord{
                cv.name, cv.counter_value, cv.start_ns, f.frame_index
            };
        }
    }

    // Also fold any pending (not yet end_frame'd) GPU spans so readbacks right after
    // flush_and_readback_stats() are immediately visible when max_frames > 0.
    if (max_frames > 0u) {
        for (const RawGpuSpan& gs : st.pending_gpu_spans) {
            const double dur_ms = (gs.end_ns >= gs.start_ns)
                ? static_cast<double>(gs.end_ns - gs.start_ns) * 1e-6
                : 0.0;
            auto& acc = gpu_map[gs.name];
            ++acc.calls;
            acc.total_ms += dur_ms;
            acc.min_ms = std::min(acc.min_ms, dur_ms);
            acc.max_ms = std::max(acc.max_ms, dur_ms);
            ++out.total_gpu_spans;
        }
    }

    if (!frame_durations_ms.empty()) {
        double sum = 0.0;
        for (double v : frame_durations_ms) sum += v;
        std::sort(frame_durations_ms.begin(), frame_durations_ms.end());
        out.avg_frame_ms = sum / static_cast<double>(frame_durations_ms.size());
        out.min_frame_ms = frame_durations_ms.front();
        out.max_frame_ms = frame_durations_ms.back();
        const size_t p95_idx = std::min(frame_durations_ms.size() - 1u,
                                        static_cast<size_t>(std::floor(0.95 * static_cast<double>(frame_durations_ms.size()))));
        out.p95_frame_ms = frame_durations_ms[p95_idx];
    }

    out.cpu_zones.reserve(zone_map.size());
    for (auto& [zname, acc] : zone_map) {
        std::sort(acc.samples_ms.begin(), acc.samples_ms.end());
        const size_t p95_idx = acc.samples_ms.empty()
            ? 0u
            : std::min(acc.samples_ms.size() - 1u,
                       static_cast<size_t>(std::floor(0.95 * static_cast<double>(acc.samples_ms.size()))));
        ProfileZoneSummary z{};
        z.name = zname;
        z.category = acc.category;
        z.call_count = acc.calls;
        z.total_inclusive_ms = acc.total_inc_ms;
        z.total_exclusive_ms = acc.total_exc_ms;
        z.avg_inclusive_ms = (acc.calls > 0u) ? (acc.total_inc_ms / static_cast<double>(acc.calls)) : 0.0;
        z.avg_exclusive_ms = (acc.calls > 0u) ? (acc.total_exc_ms / static_cast<double>(acc.calls)) : 0.0;
        z.min_ms = std::isfinite(acc.min_ms) ? acc.min_ms : 0.0;
        z.max_ms = acc.max_ms;
        z.p95_ms = acc.samples_ms.empty() ? 0.0 : acc.samples_ms[p95_idx];
        out.cpu_zones.push_back(std::move(z));
    }
    std::sort(out.cpu_zones.begin(), out.cpu_zones.end(),
              [](const ProfileZoneSummary& a, const ProfileZoneSummary& b) {
                  if (a.total_inclusive_ms != b.total_inclusive_ms) {
                      return a.total_inclusive_ms > b.total_inclusive_ms;
                  }
                  return a.name < b.name;
              });

    out.gpu_passes.reserve(gpu_map.size());
    for (const auto& [gname, acc] : gpu_map) {
        ProfileGpuPassSummary g{};
        g.name = gname;
        g.call_count = acc.calls;
        g.total_ms = acc.total_ms;
        g.avg_ms = (acc.calls > 0u) ? (acc.total_ms / static_cast<double>(acc.calls)) : 0.0;
        g.min_ms = std::isfinite(acc.min_ms) ? acc.min_ms : 0.0;
        g.max_ms = acc.max_ms;
        out.gpu_passes.push_back(std::move(g));
    }
    std::sort(out.gpu_passes.begin(), out.gpu_passes.end(),
              [](const ProfileGpuPassSummary& a, const ProfileGpuPassSummary& b) {
                  if (a.total_ms != b.total_ms) return a.total_ms > b.total_ms;
                  return a.name < b.name;
              });

    out.latest_counters.reserve(counter_map.size());
    for (auto& [_, rec] : counter_map) {
        out.latest_counters.push_back(std::move(rec));
    }
    std::sort(out.latest_counters.begin(), out.latest_counters.end(),
              [](const ProfileCounterRecord& a, const ProfileCounterRecord& b) {
                  return a.name < b.name;
              });

    return out;
}

ProfilerRawFrame Profiler::snapshot_raw_frame(uint64_t frame_index) {
    ProfilerRawFrame out{};
    ProfilerState& st = state();

    std::scoped_lock lock(st.registry_mutex);
    out.thread_names = st.thread_names;

    if (st.history_count == 0u) {
        if (!st.pending_gpu_spans.empty()) {
            out.gpu_spans.reserve(st.pending_gpu_spans.size());
            for (const RawGpuSpan& gs : st.pending_gpu_spans) {
                out.gpu_spans.push_back(ProfileGpuSpanRecord{
                    gs.name, gs.start_ns, gs.end_ns, gs.frame_index
                });
            }
        }
        return out;
    }

    const uint32_t oldest_idx = (st.history_count < kMaxHistoryFrames)
        ? 0u
        : st.history_write_pos;
    const StoredFrame* selected = nullptr;

    if (frame_index == 0u) {
        const uint32_t latest_idx = (st.history_write_pos + kMaxHistoryFrames - 1u) % kMaxHistoryFrames;
        selected = &st.history[latest_idx];
    } else {
        for (uint32_t i = 0u; i < st.history_count; ++i) {
            const uint32_t idx = (oldest_idx + i) % kMaxHistoryFrames;
            if (st.history[idx].frame_index == frame_index) {
                selected = &st.history[idx];
                break;
            }
        }
        if (!selected) {
            const uint32_t latest_idx = (st.history_write_pos + kMaxHistoryFrames - 1u) % kMaxHistoryFrames;
            selected = &st.history[latest_idx];
        }
    }

    out.frame_index = selected->frame_index;
    out.start_ns = selected->start_ns;
    out.end_ns = selected->end_ns;

    out.cpu_events.reserve(selected->cpu_events.size());
    for (const RawEvent& ev : selected->cpu_events) {
        out.cpu_events.push_back(ProfileEventRecord{
            ev.name,
            ev.category[0] ? std::string(ev.category) : std::string("cpu"),
            ev.tid,
            ev.depth,
            ev.start_ns,
            ev.end_ns,
            ev.self_ns,
            selected->frame_index
        });
    }

    out.counters.reserve(selected->counters.size());
    for (const RawEvent& cv : selected->counters) {
        out.counters.push_back(ProfileCounterRecord{
            cv.name,
            cv.counter_value,
            cv.start_ns,
            selected->frame_index
        });
    }

    out.gpu_spans.reserve(selected->gpu_spans.size() + st.pending_gpu_spans.size());
    for (const RawGpuSpan& gs : selected->gpu_spans) {
        out.gpu_spans.push_back(ProfileGpuSpanRecord{
            gs.name, gs.start_ns, gs.end_ns,
            gs.frame_index != 0u ? gs.frame_index : selected->frame_index
        });
    }
    if (frame_index == 0u && !st.pending_gpu_spans.empty()) {
        for (const RawGpuSpan& gs : st.pending_gpu_spans) {
            out.gpu_spans.push_back(ProfileGpuSpanRecord{
                gs.name, gs.start_ns, gs.end_ns,
                gs.frame_index != 0u ? gs.frame_index : selected->frame_index
            });
        }
    }

    return out;
}

std::string Profiler::to_chrome_trace_json(uint32_t max_frames) {
    ProfilerState& st = state();
    std::scoped_lock lock(st.registry_mutex);

    const uint32_t want = std::min<uint32_t>(max_frames, st.history_count);
    const uint32_t oldest_idx = (st.history_count < kMaxHistoryFrames)
        ? 0u
        : st.history_write_pos;
    const uint32_t skip = (st.history_count > want) ? (st.history_count - want) : 0u;

    // Determine earliest timestamp across selected frames + pending GPU spans
    const bool include_pending_gpu = (max_frames > 0u) && !st.pending_gpu_spans.empty();
    uint64_t origin_ns = std::numeric_limits<uint64_t>::max();
    bool has_gpu = include_pending_gpu;
    for (uint32_t i = 0u; i < want; ++i) {
        const StoredFrame& f = st.history[(oldest_idx + skip + i) % kMaxHistoryFrames];
        for (const RawEvent& ev : f.cpu_events) {
            if (ev.start_ns < origin_ns) origin_ns = ev.start_ns;
        }
        for (const RawEvent& cv : f.counters) {
            if (cv.start_ns < origin_ns) origin_ns = cv.start_ns;
        }
        for (const RawGpuSpan& gs : f.gpu_spans) {
            has_gpu = true;
            if (gs.start_ns < origin_ns) origin_ns = gs.start_ns;
        }
    }
    if (include_pending_gpu) {
        for (const RawGpuSpan& gs : st.pending_gpu_spans) {
            if (gs.start_ns < origin_ns) origin_ns = gs.start_ns;
        }
    }
    if (origin_ns == std::numeric_limits<uint64_t>::max()) {
        origin_ns = st.base_time_ns;
    }

    auto rel_us = [origin_ns](uint64_t t_ns) noexcept -> double {
        return (t_ns >= origin_ns) ? static_cast<double>(t_ns - origin_ns) * 1e-3 : 0.0;
    };

    const uint64_t pid = os_pid();

    std::string json;
    json.reserve(4096u + static_cast<size_t>(want) * 1024u);
    json += "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n";

    bool first = true;
    auto sep = [&]() {
        if (!first) json += ",\n";
        first = false;
    };

    // Process metadata
    sep();
    json += "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":";
    json += std::to_string(pid);
    json += ",\"tid\":0,\"args\":{\"name\":\"Stratum\"}}";

    // Thread metadata (sorted deterministically by tid)
    std::vector<std::pair<uint32_t, std::string>> tnames(st.thread_names.begin(), st.thread_names.end());
    std::sort(tnames.begin(), tnames.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [tid, tname] : tnames) {
        sep();
        json += "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":";
        json += std::to_string(pid);
        json += ",\"tid\":";
        json += std::to_string(tid);
        json += ",\"args\":{\"name\":";
        append_json_escaped(json, tname);
        json += "}}";
    }
    if (has_gpu) {
        sep();
        json += "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":";
        json += std::to_string(pid);
        json += ",\"tid\":";
        json += std::to_string(kGpuTrackTid);
        json += ",\"args\":{\"name\":\"GPU (Vulkan)\"}}";
    }

    auto emit_gpu_span = [&](const RawGpuSpan& gs, uint64_t fallback_frame) {
        sep();
        const double ts_us = rel_us(gs.start_ns);
        const double dur_us = (gs.end_ns >= gs.start_ns)
            ? static_cast<double>(gs.end_ns - gs.start_ns) * 1e-3
            : 0.0;
        const uint64_t fidx = (gs.frame_index != 0u) ? gs.frame_index : fallback_frame;
        json += "{\"name\":";
        append_json_escaped(json, gs.name);
        json += ",\"cat\":\"gpu\",\"ph\":\"X\",\"pid\":";
        json += std::to_string(pid);
        json += ",\"tid\":";
        json += std::to_string(kGpuTrackTid);
        json += ",\"ts\":";
        append_f64(json, ts_us);
        json += ",\"dur\":";
        append_f64(json, dur_us);
        json += ",\"args\":{\"frame\":";
        json += std::to_string(fidx);
        json += "}}";
    };

    for (uint32_t i = 0u; i < want; ++i) {
        const StoredFrame& f = st.history[(oldest_idx + skip + i) % kMaxHistoryFrames];

        for (const RawEvent& ev : f.cpu_events) {
            sep();
            const double ts_us = rel_us(ev.start_ns);
            const double dur_us = (ev.end_ns >= ev.start_ns)
                ? static_cast<double>(ev.end_ns - ev.start_ns) * 1e-3
                : 0.0;
            const double self_us = static_cast<double>(ev.self_ns) * 1e-3;
            json += "{\"name\":";
            append_json_escaped(json, ev.name);
            json += ",\"cat\":";
            append_json_escaped(json, ev.category[0] ? ev.category : "cpu");
            json += ",\"ph\":\"X\",\"pid\":";
            json += std::to_string(pid);
            json += ",\"tid\":";
            json += std::to_string(ev.tid);
            json += ",\"ts\":";
            append_f64(json, ts_us);
            json += ",\"dur\":";
            append_f64(json, dur_us);
            json += ",\"args\":{\"depth\":";
            json += std::to_string(ev.depth);
            json += ",\"self_us\":";
            append_f64(json, self_us);
            json += ",\"frame\":";
            json += std::to_string(f.frame_index);
            json += "}}";
        }

        for (const RawGpuSpan& gs : f.gpu_spans) {
            emit_gpu_span(gs, f.frame_index);
        }

        for (const RawEvent& cv : f.counters) {
            sep();
            json += "{\"name\":";
            append_json_escaped(json, cv.name);
            json += ",\"cat\":\"counter\",\"ph\":\"C\",\"pid\":";
            json += std::to_string(pid);
            json += ",\"tid\":0,\"ts\":";
            append_f64(json, rel_us(cv.start_ns));
            json += ",\"args\":{\"value\":";
            append_f64(json, cv.counter_value);
            json += "}}";
        }
    }

    if (include_pending_gpu) {
        const uint64_t cur_frame = st.frame_counter.load(std::memory_order_relaxed);
        for (const RawGpuSpan& gs : st.pending_gpu_spans) {
            emit_gpu_span(gs, cur_frame);
        }
    }

    json += "\n]}\n";
    return json;
}

Status Profiler::export_chrome_trace_json(const std::filesystem::path& path, uint32_t max_frames) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Chrome Trace export path cannot be empty"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for Chrome Trace: " + ec.message()));
        }
    }

    static std::atomic<uint64_t> export_seq{0};
    const std::string payload = to_chrome_trace_json(max_frames);
    std::filesystem::path tmp_path = path;
    tmp_path += ".tmp." + std::to_string(os_pid()) + "." +
                std::to_string(export_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to open temp Chrome Trace file: " + tmp_path.string()));
        }
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to write Chrome Trace payload: " + tmp_path.string()));
        }
    }

    Status rep = os_atomic_replace_file(tmp_path, path);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return rep;
    }
    return {};
}

} // namespace stratum::core
