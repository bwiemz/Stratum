#pragma once

#include "stratum/core/math.hpp"
#include "stratum/scripting/blueprint_graph.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::scripting {

struct ScriptProgram;
struct ScriptVmInstance;

struct BlueprintWatchEntry {
    std::string name;
    BlueprintPinType type = BlueprintPinType::Float;
    uint16_t reg_idx = 0;
    bool bool_val = false;
    int32_t int_val = 0;
    float float_val = 0.0f;
    Float3 vec3_val{0.0f, 0.0f, 0.0f};
    std::string string_val;
    uint64_t entity_val = 0;
};

enum class BlueprintDebugAction : uint8_t {
    Continue = 0,
    Pause = 1
};

class BlueprintDebugger {
public:
    BlueprintDebugger() = default;
    ~BlueprintDebugger() = default;

    // Breakpoint management by Blueprint node_id
    void add_breakpoint(uint32_t node_id);
    void remove_breakpoint(uint32_t node_id);
    bool toggle_breakpoint(uint32_t node_id);
    [[nodiscard]] bool has_breakpoint(uint32_t node_id) const noexcept;
    void clear_breakpoints() noexcept;
    [[nodiscard]] const std::unordered_set<uint32_t>& breakpoints() const noexcept {
        return breakpoints_;
    }

    // Per-frame active node execution trace (drives Editor live node highlight glow)
    void begin_frame() noexcept;
    void record_node_execution(uint32_t node_id);
    [[nodiscard]] const std::unordered_set<uint32_t>& active_nodes() const noexcept {
        return active_nodes_;
    }
    [[nodiscard]] bool was_node_executed(uint32_t node_id) const noexcept {
        return active_nodes_.contains(node_id);
    }
    [[nodiscard]] uint64_t node_exec_count(uint32_t node_id) const noexcept;
    [[nodiscard]] uint64_t total_steps_recorded() const noexcept { return total_steps_; }

    // Execution control: pause / resume / step-over
    [[nodiscard]] bool is_paused() const noexcept { return paused_; }
    [[nodiscard]] uint32_t paused_node_id() const noexcept { return paused_node_id_; }
    [[nodiscard]] uint32_t paused_pc() const noexcept { return paused_pc_; }
    [[nodiscard]] uint64_t paused_entity() const noexcept { return paused_entity_; }
    [[nodiscard]] uint64_t paused_script_id() const noexcept { return paused_script_id_; }

    void resume() noexcept;
    void step_over() noexcept;
    void clear_pause() noexcept;

    // Called by ScriptVm before executing an instruction mapped to `node_id`.
    [[nodiscard]] BlueprintDebugAction on_vm_instruction(uint64_t script_id,
                                                         uint64_t entity,
                                                         uint32_t pc,
                                                         uint32_t node_id);

    // Called when a single bytecode invocation finishes with Return.
    void on_vm_return(uint64_t script_id, uint64_t entity) noexcept;

    // Live variable & register watch snapshot for a running VM instance
    [[nodiscard]] static std::vector<BlueprintWatchEntry> inspect_variables(
        const ScriptProgram& prog,
        const ScriptVmInstance& inst);

    void reset_trace() noexcept;
    void clear() noexcept;

private:
    std::unordered_set<uint32_t> breakpoints_;
    std::unordered_set<uint32_t> active_nodes_;
    std::unordered_map<uint32_t, uint64_t> node_exec_counts_;
    uint64_t total_steps_ = 0;

    bool paused_ = false;
    uint32_t paused_node_id_ = 0;
    uint32_t paused_pc_ = UINT32_MAX;
    uint64_t paused_entity_ = 0;
    uint64_t paused_script_id_ = 0;

    bool stepping_over_ = false;
    uint32_t step_origin_node_id_ = 0;
    uint32_t skip_once_node_id_ = 0;
    uint32_t last_seen_node_id_ = 0;
};

} // namespace stratum::scripting
