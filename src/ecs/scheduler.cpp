#include "stratum/ecs/scheduler.hpp"

#include "stratum/core/profiler.hpp"
#include "stratum/ecs/reflection.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <functional>
#include <queue>
#include <unordered_map>
#include <utility>

namespace stratum::ecs {

namespace {

[[nodiscard]] std::string escape_json_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[7]{};
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string escape_dot_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (char ch : s) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
        }
        if (ch == '\n' || ch == '\r') {
            out.push_back(' ');
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

[[nodiscard]] std::string format_double_json(double v) {
    if (!std::isfinite(v) || v == 0.0) {
        return "0";
    }
    char buf[64]{};
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        return std::string(buf, ptr);
    }
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return std::string(buf);
}

template <typename T>
void sort_and_dedup(std::vector<T>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

[[nodiscard]] bool has_sorted_intersection(const std::vector<uint32_t>& a,
                                           const std::vector<uint32_t>& b,
                                           uint32_t& out_first_match) noexcept {
    size_t i = 0u;
    size_t j = 0u;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            out_first_match = a[i];
            return true;
        }
        if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return false;
}

[[nodiscard]] std::string resolve_component_label(
    ComponentId id,
    const std::unordered_map<ComponentId, std::string>& label_map) {
    if (auto it = label_map.find(id); it != label_map.end() && !it->second.empty()) {
        return it->second;
    }
    if (auto desc = TypeRegistry::instance().find_by_id(id)) {
        return desc->name;
    }
    return std::format("Component(0x{:08X})", id);
}

[[nodiscard]] std::string resolve_resource_label(
    ResourceId id,
    const std::unordered_map<ResourceId, std::string>& label_map) {
    if (auto it = label_map.find(id); it != label_map.end() && !it->second.empty()) {
        return it->second;
    }
    return std::format("Resource(0x{:08X})", id);
}

// Deterministic 3-color DFS returning an exact cycle path in registration order if one exists.
[[nodiscard]] std::string find_cycle_path(const std::vector<std::vector<uint32_t>>& adj,
                                          const std::vector<std::string>& names) {
    const size_t n = adj.size();
    std::vector<uint8_t> color(n, 0u); // 0=unvisited, 1=visiting, 2=done
    std::vector<uint32_t> stack;
    stack.reserve(n);
    std::string cycle;

    auto dfs = [&](auto& self, uint32_t u) -> bool {
        color[u] = 1u;
        stack.push_back(u);
        for (uint32_t v : adj[u]) {
            if (color[v] == 1u) {
                auto pos = std::find(stack.begin(), stack.end(), v);
                for (auto it = pos; it != stack.end(); ++it) {
                    if (!cycle.empty()) cycle += " -> ";
                    cycle += names[*it];
                }
                cycle += " -> " + names[v];
                return true;
            }
            if (color[v] == 0u && self(self, v)) {
                return true;
            }
        }
        stack.pop_back();
        color[u] = 2u;
        return false;
    };

    for (uint32_t i = 0u; i < static_cast<uint32_t>(n); ++i) {
        if (color[i] == 0u && dfs(dfs, i)) {
            return cycle;
        }
    }
    return {};
}

} // namespace

namespace detail {

std::string extract_short_type_label(std::string_view pretty) noexcept {
    // Parse clean unqualified type name from __PRETTY_FUNCTION__ / __FUNCSIG__
    // GCC/Clang: "... [with T = stratum::ecs::TransformComponent]" or "[T = ...]"
    // MSVC:      "... type_name<struct stratum::ecs::TransformComponent>(void)"
    std::string_view sv = pretty;
    if (const size_t eq = sv.find("T = "); eq != std::string_view::npos) {
        sv.remove_prefix(eq + 4u);
        const size_t end = sv.find_first_of(";]");
        if (end != std::string_view::npos) {
            sv = sv.substr(0u, end);
        }
    } else if (const size_t lt = sv.find("type_name<"); lt != std::string_view::npos) {
        sv.remove_prefix(lt + 10u);
        const size_t gt = sv.rfind('>');
        if (gt != std::string_view::npos) {
            sv = sv.substr(0u, gt);
        }
        if (sv.starts_with("struct ")) sv.remove_prefix(7u);
        else if (sv.starts_with("class ")) sv.remove_prefix(6u);
    }
    while (!sv.empty() && sv.front() == ' ') sv.remove_prefix(1u);
    while (!sv.empty() && sv.back() == ' ') sv.remove_suffix(1u);
    if (const size_t sep = sv.rfind("::"); sep != std::string_view::npos) {
        sv.remove_prefix(sep + 2u);
    }
    return std::string(sv);
}

} // namespace detail

// ============================================================================
// CommandBuffer
// ============================================================================

DeferredEntity CommandBuffer::spawn() {
    const uint32_t slot = next_deferred_slot_++;
    Command c{};
    c.kind = CommandKind::Spawn;
    c.use_deferred = true;
    c.deferred_slot = slot;
    commands_.push_back(std::move(c));
    return DeferredEntity{slot};
}

void CommandBuffer::destroy(Entity e) {
    if (!e.is_valid()) {
        return;
    }
    Command c{};
    c.kind = CommandKind::Destroy;
    c.use_deferred = false;
    c.entity = e;
    commands_.push_back(std::move(c));
}

void CommandBuffer::destroy(DeferredEntity d) {
    if (!d.is_valid()) {
        return;
    }
    Command c{};
    c.kind = CommandKind::Destroy;
    c.use_deferred = true;
    c.deferred_slot = d.slot;
    commands_.push_back(std::move(c));
}

void CommandBuffer::enqueue_custom(std::function<void(World&)> fn) {
    if (!fn) {
        return;
    }
    Command c{};
    c.kind = CommandKind::Custom;
    c.custom_op = std::move(fn);
    commands_.push_back(std::move(c));
}

void CommandBuffer::flush(World& world) {
    if (commands_.empty()) {
        next_deferred_slot_ = 0u;
        return;
    }

    std::vector<Entity> spawned(next_deferred_slot_, Entity::null());
    for (Command& c : commands_) {
        switch (c.kind) {
            case CommandKind::Spawn:
                if (c.deferred_slot < spawned.size()) {
                    spawned[c.deferred_slot] = world.create_entity();
                }
                break;
            case CommandKind::Destroy: {
                const Entity target = c.use_deferred
                    ? ((c.deferred_slot < spawned.size()) ? spawned[c.deferred_slot] : Entity::null())
                    : c.entity;
                if (target.is_valid() && world.is_alive(target)) {
                    world.destroy_entity(target);
                }
                break;
            }
            case CommandKind::EntityOp: {
                const Entity target = c.use_deferred
                    ? ((c.deferred_slot < spawned.size()) ? spawned[c.deferred_slot] : Entity::null())
                    : c.entity;
                if (c.op && target.is_valid() && world.is_alive(target)) {
                    c.op(world, target);
                }
                break;
            }
            case CommandKind::Custom:
                if (c.custom_op) {
                    c.custom_op(world);
                }
                break;
        }
    }
    clear();
}

void CommandBuffer::clear() noexcept {
    commands_.clear();
    next_deferred_slot_ = 0u;
}

// ============================================================================
// SystemDesc Helpers
// ============================================================================

SystemDesc& SystemDesc::read_component(ComponentId id, std::string_view label) {
    if (id != 0u) {
        read_components.push_back(id);
        if (!label.empty()) {
            component_labels.emplace_back(id, std::string(label));
        }
    }
    return *this;
}

SystemDesc& SystemDesc::write_component(ComponentId id, std::string_view label) {
    if (id != 0u) {
        write_components.push_back(id);
        if (!label.empty()) {
            component_labels.emplace_back(id, std::string(label));
        }
    }
    return *this;
}

SystemDesc& SystemDesc::read_resource(ResourceId id, std::string_view label) {
    if (id != 0u) {
        read_resources.push_back(id);
        if (!label.empty()) {
            resource_labels.emplace_back(id, std::string(label));
        }
    }
    return *this;
}

SystemDesc& SystemDesc::read_resource(std::string_view resource_name) {
    if (!resource_name.empty()) {
        return read_resource(resource_id(resource_name), resource_name);
    }
    return *this;
}

SystemDesc& SystemDesc::write_resource(ResourceId id, std::string_view label) {
    if (id != 0u) {
        write_resources.push_back(id);
        if (!label.empty()) {
            resource_labels.emplace_back(id, std::string(label));
        }
    }
    return *this;
}

SystemDesc& SystemDesc::write_resource(std::string_view resource_name) {
    if (!resource_name.empty()) {
        return write_resource(resource_id(resource_name), resource_name);
    }
    return *this;
}

SystemDesc& SystemDesc::order_before(std::string target_system) {
    if (!target_system.empty()) {
        before.push_back(std::move(target_system));
    }
    return *this;
}

SystemDesc& SystemDesc::order_after(std::string target_system) {
    if (!target_system.empty()) {
        after.push_back(std::move(target_system));
    }
    return *this;
}

// ============================================================================
// SystemScheduleReport JSON & Graphviz DOT Export
// ============================================================================

std::string SystemScheduleReport::to_json() const {
    auto write_str_array = [](std::string& out, const std::vector<std::string>& items) {
        out.push_back('[');
        for (size_t i = 0u; i < items.size(); ++i) {
            if (i > 0u) out.push_back(',');
            out += escape_json_str(items[i]);
        }
        out.push_back(']');
    };

    std::string out = "{";
    out += "\"total_systems\":" + std::to_string(total_systems);
    out += ",\"total_waves\":" + std::to_string(total_waves);
    out += ",\"max_parallel_width\":" + std::to_string(max_parallel_width);
    out += ",\"total_conflict_edges\":" + std::to_string(total_conflict_edges);
    out += ",\"total_explicit_edges\":" + std::to_string(total_explicit_edges);

    out += ",\"phases\":[";
    for (size_t pi = 0u; pi < phases.size(); ++pi) {
        const PhaseScheduleReport& pr = phases[pi];
        if (pi > 0u) out.push_back(',');
        out += "{";
        out += "\"phase\":" + escape_json_str(system_phase_to_string(pr.phase));
        out += ",\"system_count\":" + std::to_string(pr.system_count);
        out += ",\"wave_count\":" + std::to_string(pr.wave_count);
        out += ",\"max_parallel_width\":" + std::to_string(pr.max_parallel_width);
        out += ",\"waves\":[";
        for (size_t wi = 0u; wi < pr.waves.size(); ++wi) {
            const SystemWaveReport& wr = pr.waves[wi];
            if (wi > 0u) out.push_back(',');
            out += "{\"wave_index\":" + std::to_string(wr.wave_index);
            out += ",\"parallel_width\":" + std::to_string(wr.parallel_width);
            out += ",\"systems\":";
            write_str_array(out, wr.systems);
            out.push_back('}');
        }
        out += "],\"edges\":[";
        for (size_t ei = 0u; ei < pr.edges.size(); ++ei) {
            const SystemDependencyEdge& e = pr.edges[ei];
            if (ei > 0u) out.push_back(',');
            out += "{\"from\":" + escape_json_str(e.from);
            out += ",\"to\":" + escape_json_str(e.to);
            out += ",\"reason\":" + escape_json_str(dependency_reason_to_string(e.reason));
            out += ",\"detail\":" + escape_json_str(e.detail);
            out.push_back('}');
        }
        out += "]}";
    }
    out += "],\"systems\":[";
    for (size_t si = 0u; si < systems.size(); ++si) {
        const SystemAccessSummary& s = systems[si];
        if (si > 0u) out.push_back(',');
        out += "{";
        out += "\"name\":" + escape_json_str(s.name);
        out += ",\"phase\":" + escape_json_str(system_phase_to_string(s.phase));
        out += ",\"registration_index\":" + std::to_string(s.registration_index);
        out += ",\"wave_index\":" + std::to_string(s.wave_index);
        out += ",\"main_thread_only\":" + std::string(s.main_thread_only ? "true" : "false");
        out += ",\"exclusive\":" + std::string(s.exclusive ? "true" : "false");
        out += ",\"enabled\":" + std::string(s.enabled ? "true" : "false");
        out += ",\"reads_components\":";
        write_str_array(out, s.reads_components);
        out += ",\"writes_components\":";
        write_str_array(out, s.writes_components);
        out += ",\"reads_resources\":";
        write_str_array(out, s.reads_resources);
        out += ",\"writes_resources\":";
        write_str_array(out, s.writes_resources);
        out += ",\"last_execution_ms\":" + format_double_json(s.last_execution_ms);
        out += ",\"execution_count\":" + std::to_string(s.execution_count);
        out.push_back('}');
    }
    out += "]}";
    return out;
}

std::string SystemScheduleReport::to_dot() const {
    std::string out = "digraph StratumSystemSchedule {\n";
    out += "  rankdir=LR;\n";
    out += "  node [shape=box, fontname=\"monospace\"];\n";
    for (size_t pi = 0u; pi < phases.size(); ++pi) {
        const PhaseScheduleReport& pr = phases[pi];
        const std::string_view pname = system_phase_to_string(pr.phase);
        out += std::format("  subgraph cluster_{} {{\n", pi);
        out += std::format("    label=\"{} ({} systems, {} waves, max_parallel={})\";\n",
                           pname, pr.system_count, pr.wave_count, pr.max_parallel_width);
        for (const SystemWaveReport& wr : pr.waves) {
            out += "    { rank=same;";
            for (const std::string& sname : wr.systems) {
                out += " \"" + escape_dot_str(sname) + "\";";
            }
            out += " }\n";
        }
        for (const SystemDependencyEdge& e : pr.edges) {
            const bool is_explicit = (e.reason == DependencyReason::ExplicitBefore ||
                                      e.reason == DependencyReason::ExplicitAfter);
            const std::string lbl = e.detail.empty()
                ? std::string(dependency_reason_to_string(e.reason))
                : (std::string(dependency_reason_to_string(e.reason)) + ":" + e.detail);
            out += std::format("    \"{}\" -> \"{}\" [label=\"{}\"{}];\n",
                               escape_dot_str(e.from),
                               escape_dot_str(e.to),
                               escape_dot_str(lbl),
                               is_explicit ? "" : ", style=dashed");
        }
        out += "  }\n";
    }
    out += "}\n";
    return out;
}

// ============================================================================
// SystemScheduler
// ============================================================================

Status SystemScheduler::add_system(SystemDesc desc) {
    if (desc.name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SystemDesc::name cannot be empty"));
    }
    if (!desc.execute_fn) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "System '" + desc.name + "' must provide a valid execute_fn"));
    }
    if (static_cast<size_t>(desc.phase) >= kSystemPhaseCount) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "System '" + desc.name + "' has invalid SystemPhase"));
    }
    for (const RegisteredEntry& existing : systems_) {
        if (existing.desc.name == desc.name) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Duplicate system name registered: '" + desc.name + "'"));
        }
    }

    sort_and_dedup(desc.read_components);
    sort_and_dedup(desc.write_components);
    sort_and_dedup(desc.read_resources);
    sort_and_dedup(desc.write_resources);
    if (desc.exclusive) {
        desc.main_thread_only = true;
    }

    RegisteredEntry entry{};
    entry.desc = std::move(desc);
    entry.registration_index = static_cast<uint32_t>(systems_.size());
    systems_.push_back(std::move(entry));
    cmd_buffers_.emplace_back();
    timings_.emplace_back();
    dirty_ = true;
    return {};
}

bool SystemScheduler::remove_system(std::string_view name) {
    for (size_t i = 0u; i < systems_.size(); ++i) {
        if (systems_[i].desc.name == name) {
            systems_.erase(systems_.begin() + static_cast<ptrdiff_t>(i));
            cmd_buffers_.erase(cmd_buffers_.begin() + static_cast<ptrdiff_t>(i));
            timings_.erase(timings_.begin() + static_cast<ptrdiff_t>(i));
            for (size_t j = 0u; j < systems_.size(); ++j) {
                systems_[j].registration_index = static_cast<uint32_t>(j);
            }
            dirty_ = true;
            return true;
        }
    }
    return false;
}

void SystemScheduler::clear() noexcept {
    systems_.clear();
    cmd_buffers_.clear();
    timings_.clear();
    for (auto& cp : compiled_phases_) {
        cp.waves.clear();
        cp.report = PhaseScheduleReport{};
    }
    cached_report_ = SystemScheduleReport{};
    dirty_ = true;
}

bool SystemScheduler::has_system(std::string_view name) const noexcept {
    for (const RegisteredEntry& entry : systems_) {
        if (entry.desc.name == name) {
            return true;
        }
    }
    return false;
}

Result<SystemScheduleReport> SystemScheduler::build_schedule() {
    // Map system name -> global registration index + build readable component/resource labels
    std::unordered_map<std::string_view, uint32_t> name_to_global;
    name_to_global.reserve(systems_.size());
    std::unordered_map<ComponentId, std::string> comp_labels;
    std::unordered_map<ResourceId, std::string> res_labels;

    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(systems_.size()); ++gi) {
        const SystemDesc& d = systems_[gi].desc;
        name_to_global.emplace(d.name, gi);
        for (const auto& [cid, lbl] : d.component_labels) {
            if (!lbl.empty()) comp_labels.try_emplace(cid, lbl);
        }
        for (const auto& [rid, lbl] : d.resource_labels) {
            if (!lbl.empty()) res_labels.try_emplace(rid, lbl);
        }
    }

    // Validate all explicit before/after references first (existence, self-cycles, cross-phase order)
    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(systems_.size()); ++gi) {
        const SystemDesc& d = systems_[gi].desc;
        for (const std::string& target : d.before) {
            auto it = name_to_global.find(target);
            if (it == name_to_global.end()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "System '" + d.name + "' declares before('" + target + "') targeting unknown system"));
            }
            if (it->second == gi) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Dependency cycle detected in phase " + std::string(system_phase_to_string(d.phase)) +
                    ": " + d.name + " -> " + d.name));
            }
            const SystemDesc& td = systems_[it->second].desc;
            if (static_cast<uint8_t>(d.phase) > static_cast<uint8_t>(td.phase)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Cross-phase dependency violation: '" + d.name + "' (" +
                    std::string(system_phase_to_string(d.phase)) + ") cannot run before '" +
                    td.name + "' (" + std::string(system_phase_to_string(td.phase)) + ")"));
            }
        }
        for (const std::string& target : d.after) {
            auto it = name_to_global.find(target);
            if (it == name_to_global.end()) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "System '" + d.name + "' declares after('" + target + "') targeting unknown system"));
            }
            if (it->second == gi) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Dependency cycle detected in phase " + std::string(system_phase_to_string(d.phase)) +
                    ": " + d.name + " -> " + d.name));
            }
            const SystemDesc& td = systems_[it->second].desc;
            if (static_cast<uint8_t>(d.phase) < static_cast<uint8_t>(td.phase)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Cross-phase dependency violation: '" + d.name + "' (" +
                    std::string(system_phase_to_string(d.phase)) + ") cannot run after '" +
                    td.name + "' (" + std::string(system_phase_to_string(td.phase)) + ")"));
            }
        }
    }

    // Build compiled phases in a local staging array so any failure leaves previous schedule intact!
    std::array<CompiledPhase, kSystemPhaseCount> staged_phases{};
    std::vector<uint32_t> staged_wave_for_global(systems_.size(), 0u);
    SystemScheduleReport report{};
    report.total_systems = static_cast<uint32_t>(systems_.size());
    report.phases.reserve(kSystemPhaseCount);

    for (size_t p_idx = 0u; p_idx < kSystemPhaseCount; ++p_idx) {
        const auto phase = static_cast<SystemPhase>(p_idx);
        std::vector<uint32_t> phase_globals;
        std::vector<std::string> local_names;
        std::unordered_map<uint32_t, uint32_t> global_to_local;

        for (uint32_t gi = 0u; gi < static_cast<uint32_t>(systems_.size()); ++gi) {
            if (systems_[gi].desc.phase == phase) {
                const uint32_t li = static_cast<uint32_t>(phase_globals.size());
                global_to_local.emplace(gi, li);
                phase_globals.push_back(gi);
                local_names.push_back(systems_[gi].desc.name);
            }
        }

        const uint32_t n = static_cast<uint32_t>(phase_globals.size());
        PhaseScheduleReport pr{};
        pr.phase = phase;
        pr.system_count = n;

        if (n == 0u) {
            staged_phases[p_idx].report = pr;
            report.phases.push_back(std::move(pr));
            continue;
        }

        // 1. Collect explicit intra-phase edges
        std::vector<std::vector<uint32_t>> explicit_adj(n);
        std::vector<SystemDependencyEdge> phase_edges;

        auto has_edge = [](const std::vector<std::vector<uint32_t>>& adj, uint32_t u, uint32_t v) noexcept {
            return std::find(adj[u].begin(), adj[u].end(), v) != adj[u].end();
        };

        for (uint32_t li = 0u; li < n; ++li) {
            const SystemDesc& d = systems_[phase_globals[li]].desc;
            for (const std::string& target : d.before) {
                const uint32_t t_global = name_to_global.at(target);
                auto lit = global_to_local.find(t_global);
                if (lit == global_to_local.end()) continue; // cross-phase already validated
                const uint32_t tj = lit->second;
                if (!has_edge(explicit_adj, li, tj)) {
                    explicit_adj[li].push_back(tj);
                    phase_edges.push_back(SystemDependencyEdge{
                        d.name, systems_[t_global].desc.name, DependencyReason::ExplicitBefore, {}
                    });
                    ++report.total_explicit_edges;
                }
            }
            for (const std::string& target : d.after) {
                const uint32_t t_global = name_to_global.at(target);
                auto lit = global_to_local.find(t_global);
                if (lit == global_to_local.end()) continue; // cross-phase already validated
                const uint32_t tj = lit->second;
                if (!has_edge(explicit_adj, tj, li)) {
                    explicit_adj[tj].push_back(li);
                    phase_edges.push_back(SystemDependencyEdge{
                        systems_[t_global].desc.name, d.name, DependencyReason::ExplicitAfter, {}
                    });
                    ++report.total_explicit_edges;
                }
            }
        }
        for (auto& neighbors : explicit_adj) {
            std::sort(neighbors.begin(), neighbors.end());
        }

        // 2. Deterministic cycle check on explicit edges (returns exact cycle path on failure!)
        if (const std::string cycle = find_cycle_path(explicit_adj, local_names); !cycle.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Dependency cycle detected in phase " +
                std::string(system_phase_to_string(phase)) + ": " + cycle));
        }

        // 3. Canonical topological ordering of explicit DAG via Kahn's algorithm with min-heap
        // keyed strictly by registration index (preserves registration order on all ties!).
        std::vector<uint32_t> indeg(n, 0u);
        for (uint32_t u = 0u; u < n; ++u) {
            for (uint32_t v : explicit_adj[u]) {
                ++indeg[v];
            }
        }
        std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
        for (uint32_t u = 0u; u < n; ++u) {
            if (indeg[u] == 0u) {
                ready.push(u);
            }
        }
        std::vector<uint32_t> topo_order;
        topo_order.reserve(n);
        std::vector<uint32_t> topo_rank(n, 0u);
        while (!ready.empty()) {
            const uint32_t u = ready.top();
            ready.pop();
            topo_rank[u] = static_cast<uint32_t>(topo_order.size());
            topo_order.push_back(u);
            for (uint32_t v : explicit_adj[u]) {
                if (--indeg[v] == 0u) {
                    ready.push(v);
                }
            }
        }
        if (topo_order.size() != n) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Dependency cycle detected in phase " + std::string(system_phase_to_string(phase))));
        }

        // 4. Add automatic component/resource conflict edges (W-W, W-R, R-W) and exclusive barriers
        // strictly forward in canonical topo_rank (guarantees 0 false cycles and 100% determinism!).
        std::vector<std::vector<uint32_t>> total_adj = explicit_adj;

        for (uint32_t pos_a = 0u; pos_a < n; ++pos_a) {
            const uint32_t u = topo_order[pos_a];
            const SystemDesc& du = systems_[phase_globals[u]].desc;
            for (uint32_t pos_b = pos_a + 1u; pos_b < n; ++pos_b) {
                const uint32_t v = topo_order[pos_b];
                const SystemDesc& dv = systems_[phase_globals[v]].desc;

                bool conflicts = false;
                DependencyReason reason = DependencyReason::ComponentWriteWrite;
                std::string detail;
                uint32_t matched_id = 0u;

                if (du.exclusive || dv.exclusive) {
                    conflicts = true;
                    reason = DependencyReason::ExclusiveBarrier;
                    detail = du.exclusive ? du.name : dv.name;
                } else if (has_sorted_intersection(du.write_components, dv.write_components, matched_id)) {
                    conflicts = true;
                    reason = DependencyReason::ComponentWriteWrite;
                    detail = resolve_component_label(matched_id, comp_labels);
                } else if (has_sorted_intersection(du.write_components, dv.read_components, matched_id)) {
                    conflicts = true;
                    reason = DependencyReason::ComponentWriteRead;
                    detail = resolve_component_label(matched_id, comp_labels);
                } else if (has_sorted_intersection(du.read_components, dv.write_components, matched_id)) {
                    conflicts = true;
                    reason = DependencyReason::ComponentReadWrite;
                    detail = resolve_component_label(matched_id, comp_labels);
                } else if (has_sorted_intersection(du.write_resources, dv.write_resources, matched_id)) {
                    conflicts = true;
                    reason = DependencyReason::ResourceWriteWrite;
                    detail = resolve_resource_label(matched_id, res_labels);
                } else if (has_sorted_intersection(du.write_resources, dv.read_resources, matched_id)) {
                    conflicts = true;
                    reason = DependencyReason::ResourceWriteRead;
                    detail = resolve_resource_label(matched_id, res_labels);
                } else if (has_sorted_intersection(du.read_resources, dv.write_resources, matched_id)) {
                    conflicts = true;
                    reason = DependencyReason::ResourceReadWrite;
                    detail = resolve_resource_label(matched_id, res_labels);
                }

                if (conflicts) {
                    if (!has_edge(total_adj, u, v)) {
                        total_adj[u].push_back(v);
                    }
                    phase_edges.push_back(SystemDependencyEdge{
                        du.name, dv.name, reason, std::move(detail)
                    });
                    ++report.total_conflict_edges;
                }
            }
        }

        // 5. Assign earliest parallel execution wave level per system in topological order
        std::vector<uint32_t> wave_of(n, 0u);
        uint32_t max_wave = 0u;
        for (uint32_t u : topo_order) {
            for (uint32_t v : total_adj[u]) {
                if (wave_of[u] + 1u > wave_of[v]) {
                    wave_of[v] = wave_of[u] + 1u;
                    if (wave_of[v] > max_wave) {
                        max_wave = wave_of[v];
                    }
                }
            }
        }

        const uint32_t wave_count = max_wave + 1u;
        staged_phases[p_idx].waves.resize(wave_count);
        pr.waves.resize(wave_count);
        pr.wave_count = wave_count;

        for (uint32_t w = 0u; w < wave_count; ++w) {
            staged_phases[p_idx].waves[w].wave_index = w;
            pr.waves[w].wave_index = w;
        }

        // Iterate local indices 0..n-1 (already ascending registration_index!) so every wave's
        // system_indices, parallel_indices, and main_thread_indices are canonically ordered!
        for (uint32_t li = 0u; li < n; ++li) {
            const uint32_t gi = phase_globals[li];
            const uint32_t w = wave_of[li];
            staged_wave_for_global[gi] = w;
            auto& cw = staged_phases[p_idx].waves[w];
            cw.system_indices.push_back(gi);
            if (systems_[gi].desc.main_thread_only || systems_[gi].desc.exclusive) {
                cw.main_thread_indices.push_back(gi);
            } else {
                cw.parallel_indices.push_back(gi);
            }
            pr.waves[w].systems.push_back(systems_[gi].desc.name);
        }

        for (uint32_t w = 0u; w < wave_count; ++w) {
            const uint32_t pw = static_cast<uint32_t>(staged_phases[p_idx].waves[w].parallel_indices.size());
            pr.waves[w].parallel_width = pw;
            if (pw > pr.max_parallel_width) {
                pr.max_parallel_width = pw;
            }
        }

        pr.edges = std::move(phase_edges);
        report.total_waves += wave_count;
        if (pr.max_parallel_width > report.max_parallel_width) {
            report.max_parallel_width = pr.max_parallel_width;
        }
        staged_phases[p_idx].report = pr;
        report.phases.push_back(std::move(pr));
    }

    // Build per-system access summary
    report.systems.reserve(systems_.size());
    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(systems_.size()); ++gi) {
        systems_[gi].wave_index = staged_wave_for_global[gi];
        const SystemDesc& d = systems_[gi].desc;
        SystemAccessSummary s{};
        s.name = d.name;
        s.phase = d.phase;
        s.registration_index = systems_[gi].registration_index;
        s.wave_index = systems_[gi].wave_index;
        s.main_thread_only = d.main_thread_only;
        s.exclusive = d.exclusive;
        s.enabled = d.enabled;
        for (ComponentId cid : d.read_components) {
            s.reads_components.push_back(resolve_component_label(cid, comp_labels));
        }
        for (ComponentId cid : d.write_components) {
            s.writes_components.push_back(resolve_component_label(cid, comp_labels));
        }
        for (ResourceId rid : d.read_resources) {
            s.reads_resources.push_back(resolve_resource_label(rid, res_labels));
        }
        for (ResourceId rid : d.write_resources) {
            s.writes_resources.push_back(resolve_resource_label(rid, res_labels));
        }
        s.last_execution_ms = static_cast<double>(timings_[gi].last_ns) * 1e-6;
        s.execution_count = timings_[gi].exec_count;
        report.systems.push_back(std::move(s));
    }

    compiled_phases_ = std::move(staged_phases);
    cached_report_ = report;
    dirty_ = false;
    return report;
}

SystemScheduleReport SystemScheduler::schedule_report() const {
    SystemScheduleReport rep = cached_report_;
    const size_t n = std::min(rep.systems.size(), timings_.size());
    for (size_t i = 0u; i < n; ++i) {
        rep.systems[i].last_execution_ms = static_cast<double>(timings_[i].last_ns) * 1e-6;
        rep.systems[i].execution_count = timings_[i].exec_count;
    }
    return rep;
}

void SystemScheduler::run_single_system(uint32_t sys_idx,
                                        uint32_t wave_idx,
                                        World& world,
                                        float dt,
                                        double sim_time,
                                        uint64_t tick,
                                        core::JobSystem* job_system) {
    RegisteredEntry& entry = systems_[sys_idx];
    if (!entry.desc.enabled || !entry.desc.execute_fn) {
        return;
    }

    STRATUM_PROFILE_CAT(entry.desc.name, "ecs_system");
    const auto t0 = std::chrono::steady_clock::now();

    SystemContext ctx{
        world,
        cmd_buffers_[sys_idx],
        dt,
        sim_time,
        tick,
        wave_idx,
        sys_idx,
        job_system,
        entry.desc.user_data
    };
    entry.desc.execute_fn(ctx);

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    timings_[sys_idx].last_ns = ns;
    ++timings_[sys_idx].exec_count;
}

Status SystemScheduler::run_phase(SystemPhase phase,
                                  World& world,
                                  float dt,
                                  core::JobSystem* job_system,
                                  double sim_time,
                                  uint64_t tick) {
    if (static_cast<size_t>(phase) >= kSystemPhaseCount) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid SystemPhase"));
    }
    if (dirty_) {
        if (auto st = build_schedule(); !st) {
            return std::unexpected(st.error());
        }
    }

    STRATUM_PROFILE_CAT(system_phase_to_string(phase), "ecs_phase");
    const CompiledPhase& cp = compiled_phases_[static_cast<size_t>(phase)];
    const bool use_jobs = (job_system != nullptr && job_system->worker_count() > 0u);

    std::vector<core::JobHandle> wave_handles;
    for (const CompiledWave& wave : cp.waves) {
        // Count active systems in this wave
        const bool can_parallelize =
            use_jobs &&
            (wave.parallel_indices.size() >= 2u ||
             (!wave.parallel_indices.empty() && !wave.main_thread_indices.empty()));

        if (!can_parallelize) {
            // Single-threaded inline execution in canonical registration order
            for (uint32_t sys_idx : wave.system_indices) {
                run_single_system(sys_idx, wave.wave_index, world, dt, sim_time, tick, job_system);
            }
        } else {
            wave_handles.clear();
            const bool run_first_parallel_inline = wave.main_thread_indices.empty();
            const size_t dispatch_start = run_first_parallel_inline ? 1u : 0u;
            wave_handles.reserve(wave.parallel_indices.size() - dispatch_start);

            for (size_t k = dispatch_start; k < wave.parallel_indices.size(); ++k) {
                const uint32_t sys_idx = wave.parallel_indices[k];
                if (!systems_[sys_idx].desc.enabled) {
                    continue;
                }
                const uint32_t widx = wave.wave_index;
                wave_handles.push_back(job_system->dispatch([this, sys_idx, widx, &world, dt, sim_time, tick, job_system]() {
                    run_single_system(sys_idx, widx, world, dt, sim_time, tick, job_system);
                }));
            }

            if (run_first_parallel_inline) {
                run_single_system(wave.parallel_indices[0], wave.wave_index,
                                  world, dt, sim_time, tick, job_system);
            } else {
                for (uint32_t sys_idx : wave.main_thread_indices) {
                    run_single_system(sys_idx, wave.wave_index, world, dt, sim_time, tick, job_system);
                }
            }

            // Strict acquire-release barrier before flushing deferred CommandBuffers or starting next wave
            for (const core::JobHandle& h : wave_handles) {
                job_system->wait(h);
            }
        }

        // Flush per-system CommandBuffers deterministically in ascending registration order!
        for (uint32_t sys_idx : wave.system_indices) {
            if (!cmd_buffers_[sys_idx].empty()) {
                cmd_buffers_[sys_idx].flush(world);
            }
        }
    }

    return {};
}

} // namespace stratum::ecs
