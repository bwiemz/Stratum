#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/ecs/component.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace stratum::ecs {

enum class SystemPhase : uint8_t {
    FixedPrePhysics  = 0,
    FixedPhysics     = 1,
    FixedPostPhysics = 2,
    VariableUpdate   = 3,
    RenderPrep       = 4
};

inline constexpr size_t kSystemPhaseCount = 5u;

[[nodiscard]] constexpr std::string_view system_phase_to_string(SystemPhase phase) noexcept {
    switch (phase) {
        case SystemPhase::FixedPrePhysics:  return "FixedPrePhysics";
        case SystemPhase::FixedPhysics:     return "FixedPhysics";
        case SystemPhase::FixedPostPhysics: return "FixedPostPhysics";
        case SystemPhase::VariableUpdate:   return "VariableUpdate";
        case SystemPhase::RenderPrep:       return "RenderPrep";
    }
    return "Unknown";
}

using ResourceId = uint32_t;

[[nodiscard]] constexpr ResourceId resource_id(std::string_view name) noexcept {
    const uint64_t h = stratum::fnv1a_64(name);
    const uint32_t folded = static_cast<uint32_t>((h >> 32) ^ (h & 0xFFFFFFFFULL));
    return (folded == 0u) ? 1u : folded;
}

// Placeholder entity handle returned by CommandBuffer::spawn() before flush().
struct DeferredEntity {
    uint32_t slot = UINT32_MAX;

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return slot != UINT32_MAX;
    }

    constexpr bool operator==(const DeferredEntity&) const = default;
};

// Thread-safe per-system deferred structural command buffer.
// Recorded without locking during parallel wave execution and flushed deterministically
// in canonical system-registration order at the sync barrier between waves.
class CommandBuffer {
public:
    CommandBuffer() noexcept = default;
    ~CommandBuffer() noexcept = default;

    CommandBuffer(const CommandBuffer&) = delete;
    CommandBuffer& operator=(const CommandBuffer&) = delete;
    CommandBuffer(CommandBuffer&&) noexcept = default;
    CommandBuffer& operator=(CommandBuffer&&) noexcept = default;

    [[nodiscard]] DeferredEntity spawn();
    void destroy(Entity e);
    void destroy(DeferredEntity d);

    template <typename T>
    void add_component(Entity e, T value = {}) {
        using CleanT = std::remove_cvref_t<T>;
        push_entity_op(e, [val = std::move(value)](World& w, Entity target) mutable {
            w.add_component<CleanT>(target, std::move(val));
        });
    }

    template <typename T>
    void add_component(DeferredEntity d, T value = {}) {
        using CleanT = std::remove_cvref_t<T>;
        push_deferred_op(d, [val = std::move(value)](World& w, Entity target) mutable {
            w.add_component<CleanT>(target, std::move(val));
        });
    }

    template <typename T>
    void set_component(Entity e, T value) {
        using CleanT = std::remove_cvref_t<T>;
        push_entity_op(e, [val = std::move(value)](World& w, Entity target) mutable {
            if (CleanT* existing = w.get<CleanT>(target)) {
                *existing = std::move(val);
            } else {
                w.add_component<CleanT>(target, std::move(val));
            }
        });
    }

    template <typename T>
    void set_component(DeferredEntity d, T value) {
        using CleanT = std::remove_cvref_t<T>;
        push_deferred_op(d, [val = std::move(value)](World& w, Entity target) mutable {
            if (CleanT* existing = w.get<CleanT>(target)) {
                *existing = std::move(val);
            } else {
                w.add_component<CleanT>(target, std::move(val));
            }
        });
    }

    template <typename T>
    void remove_component(Entity e) {
        using CleanT = std::remove_cvref_t<T>;
        push_entity_op(e, [](World& w, Entity target) {
            w.remove_component<CleanT>(target);
        });
    }

    template <typename T>
    void remove_component(DeferredEntity d) {
        using CleanT = std::remove_cvref_t<T>;
        push_deferred_op(d, [](World& w, Entity target) {
            w.remove_component<CleanT>(target);
        });
    }

    void enqueue_custom(std::function<void(World&)> fn);

    // Executes all recorded structural commands in FIFO order and clears the buffer.
    void flush(World& world);

    void clear() noexcept;
    [[nodiscard]] size_t size() const noexcept { return commands_.size(); }
    [[nodiscard]] bool empty() const noexcept { return commands_.empty(); }

private:
    struct MoveOnlyEntityOp {
        void* ptr = nullptr;
        void (*invoke)(void*, World&, Entity) = nullptr;
        void (*destroy)(void*) noexcept = nullptr;

        MoveOnlyEntityOp() noexcept = default;

        template <typename Fn>
        explicit MoveOnlyEntityOp(Fn&& fn) {
            using F = std::decay_t<Fn>;
            ptr = new F(std::forward<Fn>(fn));
            invoke = [](void* p, World& w, Entity e) {
                (*static_cast<F*>(p))(w, e);
            };
            destroy = [](void* p) noexcept {
                delete static_cast<F*>(p);
            };
        }

        ~MoveOnlyEntityOp() noexcept { reset(); }

        MoveOnlyEntityOp(const MoveOnlyEntityOp&) = delete;
        MoveOnlyEntityOp& operator=(const MoveOnlyEntityOp&) = delete;

        MoveOnlyEntityOp(MoveOnlyEntityOp&& o) noexcept
            : ptr(std::exchange(o.ptr, nullptr)),
              invoke(std::exchange(o.invoke, nullptr)),
              destroy(std::exchange(o.destroy, nullptr)) {}

        MoveOnlyEntityOp& operator=(MoveOnlyEntityOp&& o) noexcept {
            if (this != &o) {
                reset();
                ptr = std::exchange(o.ptr, nullptr);
                invoke = std::exchange(o.invoke, nullptr);
                destroy = std::exchange(o.destroy, nullptr);
            }
            return *this;
        }

        void reset() noexcept {
            if (ptr && destroy) {
                destroy(ptr);
            }
            ptr = nullptr;
            invoke = nullptr;
            destroy = nullptr;
        }

        [[nodiscard]] explicit operator bool() const noexcept {
            return ptr != nullptr && invoke != nullptr;
        }

        void operator()(World& w, Entity e) const {
            invoke(ptr, w, e);
        }
    };

    enum class CommandKind : uint8_t {
        Spawn = 0,
        Destroy = 1,
        EntityOp = 2,
        Custom = 3
    };

    struct Command {
        CommandKind kind = CommandKind::Spawn;
        bool use_deferred = false;
        Entity entity = Entity::null();
        uint32_t deferred_slot = UINT32_MAX;
        MoveOnlyEntityOp op{};
        std::function<void(World&)> custom_op;
    };

    template <typename Fn>
    void push_entity_op(Entity e, Fn&& fn) {
        if (!e.is_valid()) {
            return;
        }
        Command c{};
        c.kind = CommandKind::EntityOp;
        c.use_deferred = false;
        c.entity = e;
        c.op = MoveOnlyEntityOp(std::forward<Fn>(fn));
        commands_.push_back(std::move(c));
    }

    template <typename Fn>
    void push_deferred_op(DeferredEntity d, Fn&& fn) {
        if (!d.is_valid()) {
            return;
        }
        Command c{};
        c.kind = CommandKind::EntityOp;
        c.use_deferred = true;
        c.deferred_slot = d.slot;
        c.op = MoveOnlyEntityOp(std::forward<Fn>(fn));
        commands_.push_back(std::move(c));
    }

    std::vector<Command> commands_;
    uint32_t next_deferred_slot_ = 0u;
};

struct SystemContext {
    World& world;
    CommandBuffer& cmd;
    float dt = 0.0f;
    double sim_time = 0.0;
    uint64_t tick = 0ULL;
    uint32_t wave_index = 0u;
    uint32_t system_index = 0u;
    core::JobSystem* job_system = nullptr;
    void* user_data = nullptr;
};

using SystemExecuteFn = std::function<void(SystemContext&)>;

namespace detail {

[[nodiscard]] std::string extract_short_type_label(std::string_view pretty) noexcept;

} // namespace detail

struct SystemDesc {
    std::string name;
    SystemPhase phase = SystemPhase::FixedPostPhysics;
    std::vector<ComponentId> read_components;
    std::vector<ComponentId> write_components;
    std::vector<ResourceId> read_resources;
    std::vector<ResourceId> write_resources;
    std::vector<std::string> before;
    std::vector<std::string> after;
    bool main_thread_only = false;
    // When true, conflicts with EVERY other system in its phase (used by legacy v1 plugins
    // that do not declare explicit component/resource access sets).
    bool exclusive = false;
    bool enabled = true;
    void* user_data = nullptr;
    SystemExecuteFn execute_fn;

    // Optional human-readable labels for JSON / DOT schedule introspection.
    std::vector<std::pair<ComponentId, std::string>> component_labels;
    std::vector<std::pair<ResourceId, std::string>> resource_labels;

    template <typename... Ts>
    SystemDesc& reads() {
        (read_component(component_id<std::remove_cvref_t<Ts>>(),
                        detail::extract_short_type_label(detail::type_name<std::remove_cvref_t<Ts>>())), ...);
        return *this;
    }

    template <typename... Ts>
    SystemDesc& writes() {
        (write_component(component_id<std::remove_cvref_t<Ts>>(),
                         detail::extract_short_type_label(detail::type_name<std::remove_cvref_t<Ts>>())), ...);
        return *this;
    }

    SystemDesc& read_component(ComponentId id, std::string_view label = {});
    SystemDesc& write_component(ComponentId id, std::string_view label = {});
    SystemDesc& read_resource(ResourceId id, std::string_view label = {});
    SystemDesc& read_resource(std::string_view resource_name);
    SystemDesc& write_resource(ResourceId id, std::string_view label = {});
    SystemDesc& write_resource(std::string_view resource_name);
    SystemDesc& order_before(std::string target_system);
    SystemDesc& order_after(std::string target_system);
    SystemDesc& set_main_thread_only(bool v = true) noexcept {
        main_thread_only = v;
        return *this;
    }
    SystemDesc& set_exclusive(bool v = true) noexcept {
        exclusive = v;
        if (v) main_thread_only = true;
        return *this;
    }
};

// Optional fluent builder whose `.before(...)` / `.after(...)` helpers avoid colliding
// with `SystemDesc::before` / `SystemDesc::after` data members.
class SystemBuilder {
public:
    SystemBuilder(std::string name, SystemPhase phase) {
        desc_.name = std::move(name);
        desc_.phase = phase;
    }

    template <typename... Ts>
    SystemBuilder& reads() {
        desc_.reads<Ts...>();
        return *this;
    }

    template <typename... Ts>
    SystemBuilder& writes() {
        desc_.writes<Ts...>();
        return *this;
    }

    SystemBuilder& read_component(ComponentId id, std::string_view label = {}) {
        desc_.read_component(id, label);
        return *this;
    }

    SystemBuilder& write_component(ComponentId id, std::string_view label = {}) {
        desc_.write_component(id, label);
        return *this;
    }

    SystemBuilder& read_resource(ResourceId id, std::string_view label = {}) {
        desc_.read_resource(id, label);
        return *this;
    }

    SystemBuilder& read_resource(std::string_view name) {
        desc_.read_resource(name);
        return *this;
    }

    SystemBuilder& write_resource(ResourceId id, std::string_view label = {}) {
        desc_.write_resource(id, label);
        return *this;
    }

    SystemBuilder& write_resource(std::string_view name) {
        desc_.write_resource(name);
        return *this;
    }

    SystemBuilder& before(std::string target_name) {
        desc_.order_before(std::move(target_name));
        return *this;
    }

    SystemBuilder& after(std::string target_name) {
        desc_.order_after(std::move(target_name));
        return *this;
    }

    SystemBuilder& main_thread_only(bool v = true) noexcept {
        desc_.main_thread_only = v;
        return *this;
    }

    SystemBuilder& exclusive(bool v = true) noexcept {
        desc_.set_exclusive(v);
        return *this;
    }

    SystemBuilder& user_data(void* ud) noexcept {
        desc_.user_data = ud;
        return *this;
    }

    SystemBuilder& execute(SystemExecuteFn fn) {
        desc_.execute_fn = std::move(fn);
        return *this;
    }

    [[nodiscard]] SystemDesc build() {
        return std::move(desc_);
    }

private:
    SystemDesc desc_{};
};

enum class DependencyReason : uint8_t {
    ExplicitBefore = 0,
    ExplicitAfter,
    ComponentWriteWrite,
    ComponentWriteRead,
    ComponentReadWrite,
    ResourceWriteWrite,
    ResourceWriteRead,
    ResourceReadWrite,
    ExclusiveBarrier
};

[[nodiscard]] constexpr std::string_view dependency_reason_to_string(DependencyReason r) noexcept {
    switch (r) {
        case DependencyReason::ExplicitBefore:      return "explicit_before";
        case DependencyReason::ExplicitAfter:       return "explicit_after";
        case DependencyReason::ComponentWriteWrite: return "component_w_w";
        case DependencyReason::ComponentWriteRead:  return "component_w_r";
        case DependencyReason::ComponentReadWrite:  return "component_r_w";
        case DependencyReason::ResourceWriteWrite:  return "resource_w_w";
        case DependencyReason::ResourceWriteRead:   return "resource_w_r";
        case DependencyReason::ResourceReadWrite:   return "resource_r_w";
        case DependencyReason::ExclusiveBarrier:    return "exclusive_barrier";
    }
    return "unknown";
}

struct SystemDependencyEdge {
    std::string from;
    std::string to;
    DependencyReason reason = DependencyReason::ExplicitBefore;
    std::string detail;
};

struct SystemAccessSummary {
    std::string name;
    SystemPhase phase = SystemPhase::FixedPostPhysics;
    uint32_t registration_index = 0u;
    uint32_t wave_index = 0u;
    bool main_thread_only = false;
    bool exclusive = false;
    bool enabled = true;
    std::vector<std::string> reads_components;
    std::vector<std::string> writes_components;
    std::vector<std::string> reads_resources;
    std::vector<std::string> writes_resources;
    double last_execution_ms = 0.0;
    uint64_t execution_count = 0ULL;
};

struct SystemWaveReport {
    uint32_t wave_index = 0u;
    uint32_t parallel_width = 0u;
    std::vector<std::string> systems;
};

struct PhaseScheduleReport {
    SystemPhase phase = SystemPhase::FixedPostPhysics;
    uint32_t system_count = 0u;
    uint32_t wave_count = 0u;
    uint32_t max_parallel_width = 0u;
    std::vector<SystemWaveReport> waves;
    std::vector<SystemDependencyEdge> edges;
};

struct SystemScheduleReport {
    uint32_t total_systems = 0u;
    uint32_t total_waves = 0u;
    uint32_t max_parallel_width = 0u;
    uint32_t total_conflict_edges = 0u;
    uint32_t total_explicit_edges = 0u;
    std::vector<PhaseScheduleReport> phases;
    std::vector<SystemAccessSummary> systems;

    [[nodiscard]] std::string to_json() const;
    [[nodiscard]] std::string to_dot() const;
};

// Pure-CPU deterministic ECS SystemScheduler with dependency-based parallel waves.
// Compiles explicit ordering + automatic component/resource conflict edges (W-W, W-R, R-W)
// into deterministic topological waves tie-broken strictly by registration order, executes
// conflict-free waves concurrently on core::JobSystem (or inline when single-threaded),
// and flushes per-system CommandBuffers in canonical registration order at wave barriers.
class SystemScheduler {
public:
    SystemScheduler() = default;
    ~SystemScheduler() = default;

    SystemScheduler(const SystemScheduler&) = delete;
    SystemScheduler& operator=(const SystemScheduler&) = delete;
    SystemScheduler(SystemScheduler&&) noexcept = default;
    SystemScheduler& operator=(SystemScheduler&&) noexcept = default;

    [[nodiscard]] Status add_system(SystemDesc desc);
    bool remove_system(std::string_view name);
    void clear() noexcept;

    [[nodiscard]] bool has_system(std::string_view name) const noexcept;
    [[nodiscard]] size_t system_count() const noexcept { return systems_.size(); }
    [[nodiscard]] bool is_compiled() const noexcept { return !dirty_; }

    // Compiles deterministic per-phase DAGs & parallel execution waves.
    // Returns ErrorCode::ValidationError with the exact cycle path if any cycle exists.
    [[nodiscard]] Result<SystemScheduleReport> build_schedule();

    // Returns the latest compiled schedule report populated with live per-system execution timings.
    [[nodiscard]] SystemScheduleReport schedule_report() const;

    // Runs all compiled waves in `phase`. Dispatches waves with >= 2 parallel-eligible systems
    // (or parallel + main_thread_only systems) onto `job_system`, falling back to single-threaded
    // inline execution when `job_system == nullptr` or `job_system->worker_count() == 0`.
    [[nodiscard]] Status run_phase(SystemPhase phase,
                                   World& world,
                                   float dt,
                                   core::JobSystem* job_system = nullptr,
                                   double sim_time = 0.0,
                                   uint64_t tick = 0ULL);

private:
    struct alignas(64) SystemTimingSlot {
        uint64_t last_ns = 0ULL;
        uint64_t exec_count = 0ULL;
    };

    struct RegisteredEntry {
        SystemDesc desc;
        uint32_t registration_index = 0u;
        uint32_t wave_index = 0u;
    };

    struct CompiledWave {
        uint32_t wave_index = 0u;
        // Sorted strictly by global registration_index (ascending) for deterministic flush order.
        std::vector<uint32_t> system_indices;
        std::vector<uint32_t> parallel_indices;
        std::vector<uint32_t> main_thread_indices;
    };

    struct CompiledPhase {
        std::vector<CompiledWave> waves;
        PhaseScheduleReport report{};
    };

    void run_single_system(uint32_t sys_idx,
                           uint32_t wave_idx,
                           World& world,
                           float dt,
                           double sim_time,
                           uint64_t tick,
                           core::JobSystem* job_system);

    std::vector<RegisteredEntry> systems_;
    std::vector<CommandBuffer> cmd_buffers_;
    std::vector<SystemTimingSlot> timings_;
    std::array<CompiledPhase, kSystemPhaseCount> compiled_phases_{};
    SystemScheduleReport cached_report_{};
    bool dirty_ = true;
};

} // namespace stratum::ecs
