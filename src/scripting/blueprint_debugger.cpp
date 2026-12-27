#include "stratum/scripting/blueprint_debugger.hpp"

#include "stratum/scripting/script_vm.hpp"

#include <cmath>

namespace stratum::scripting {

void BlueprintDebugger::add_breakpoint(uint32_t node_id) {
    if (node_id != 0u) {
        breakpoints_.insert(node_id);
    }
}

void BlueprintDebugger::remove_breakpoint(uint32_t node_id) {
    breakpoints_.erase(node_id);
}

bool BlueprintDebugger::toggle_breakpoint(uint32_t node_id) {
    if (node_id == 0u) {
        return false;
    }
    if (breakpoints_.contains(node_id)) {
        breakpoints_.erase(node_id);
        return false;
    }
    breakpoints_.insert(node_id);
    return true;
}

bool BlueprintDebugger::has_breakpoint(uint32_t node_id) const noexcept {
    return breakpoints_.contains(node_id);
}

void BlueprintDebugger::clear_breakpoints() noexcept {
    breakpoints_.clear();
}

void BlueprintDebugger::begin_frame() noexcept {
    if (!paused_) {
        active_nodes_.clear();
        last_seen_node_id_ = 0u;
    }
}

void BlueprintDebugger::record_node_execution(uint32_t node_id) {
    if (node_id == 0u) {
        return;
    }
    active_nodes_.insert(node_id);
    ++node_exec_counts_[node_id];
    ++total_steps_;
}

uint64_t BlueprintDebugger::node_exec_count(uint32_t node_id) const noexcept {
    auto it = node_exec_counts_.find(node_id);
    return (it != node_exec_counts_.end()) ? it->second : 0ULL;
}

void BlueprintDebugger::resume() noexcept {
    if (!paused_) {
        return;
    }
    skip_once_node_id_ = paused_node_id_;
    stepping_over_ = false;
    paused_ = false;
}

void BlueprintDebugger::step_over() noexcept {
    if (!paused_) {
        return;
    }
    step_origin_node_id_ = paused_node_id_;
    skip_once_node_id_ = paused_node_id_;
    stepping_over_ = true;
    paused_ = false;
}

void BlueprintDebugger::clear_pause() noexcept {
    paused_ = false;
    paused_node_id_ = 0u;
    paused_pc_ = UINT32_MAX;
    paused_entity_ = 0ULL;
    paused_script_id_ = 0ULL;
    stepping_over_ = false;
    step_origin_node_id_ = 0u;
    skip_once_node_id_ = 0u;
    last_seen_node_id_ = 0u;
}

BlueprintDebugAction BlueprintDebugger::on_vm_instruction(uint64_t script_id,
                                                          uint64_t entity,
                                                          uint32_t pc,
                                                          uint32_t node_id) {
    if (node_id == 0u) {
        return BlueprintDebugAction::Continue;
    }

    if (skip_once_node_id_ != 0u && node_id != skip_once_node_id_) {
        skip_once_node_id_ = 0u;
    }

    if (stepping_over_) {
        if (node_id != step_origin_node_id_) {
            stepping_over_ = false;
            paused_ = true;
            paused_node_id_ = node_id;
            paused_pc_ = pc;
            paused_entity_ = entity;
            paused_script_id_ = script_id;
            last_seen_node_id_ = node_id;
            record_node_execution(node_id);
            return BlueprintDebugAction::Pause;
        }
        last_seen_node_id_ = node_id;
        record_node_execution(node_id);
        return BlueprintDebugAction::Continue;
    }

    if (skip_once_node_id_ == 0u &&
        node_id != last_seen_node_id_ &&
        breakpoints_.contains(node_id)) {
        paused_ = true;
        paused_node_id_ = node_id;
        paused_pc_ = pc;
        paused_entity_ = entity;
        paused_script_id_ = script_id;
        last_seen_node_id_ = node_id;
        record_node_execution(node_id);
        return BlueprintDebugAction::Pause;
    }

    last_seen_node_id_ = node_id;
    record_node_execution(node_id);
    return BlueprintDebugAction::Continue;
}

void BlueprintDebugger::on_vm_return(uint64_t script_id, uint64_t entity) noexcept {
    (void)script_id;
    (void)entity;
    last_seen_node_id_ = 0u;
    skip_once_node_id_ = 0u;
    if (stepping_over_) {
        stepping_over_ = false;
        paused_ = false;
        paused_pc_ = UINT32_MAX;
        paused_node_id_ = 0u;
    }
}

std::vector<BlueprintWatchEntry> BlueprintDebugger::inspect_variables(
    const ScriptProgram& prog,
    const ScriptVmInstance& inst) {
    std::vector<BlueprintWatchEntry> out;
    out.reserve(prog.var_meta.size());

    for (const VmVarMeta& meta : prog.var_meta) {
        BlueprintWatchEntry e{};
        e.name = prog.get_string(meta.name_str_idx);
        e.type = static_cast<BlueprintPinType>(meta.pin_type);
        e.reg_idx = meta.reg_idx;

        switch (e.type) {
            case BlueprintPinType::Bool:
                if (meta.reg_idx < ScriptVmInstance::kMaxRegisters) {
                    e.bool_val = (inst.regs[meta.reg_idx] != 0.0f);
                }
                break;
            case BlueprintPinType::Int:
                if (meta.reg_idx < ScriptVmInstance::kMaxRegisters) {
                    e.int_val = static_cast<int32_t>(std::llround(inst.regs[meta.reg_idx]));
                }
                break;
            case BlueprintPinType::Float:
                if (meta.reg_idx < ScriptVmInstance::kMaxRegisters) {
                    e.float_val = inst.regs[meta.reg_idx];
                }
                break;
            case BlueprintPinType::Vec3:
                if (static_cast<uint32_t>(meta.reg_idx) + 2u < ScriptVmInstance::kMaxRegisters) {
                    e.vec3_val = Float3{
                        inst.regs[meta.reg_idx],
                        inst.regs[meta.reg_idx + 1u],
                        inst.regs[meta.reg_idx + 2u]
                    };
                }
                break;
            case BlueprintPinType::String:
                if (meta.reg_idx < ScriptVmInstance::kMaxStringRegs) {
                    const uint32_t sidx = inst.string_regs[meta.reg_idx];
                    if (sidx != UINT32_MAX) {
                        e.string_val = inst.resolve_string(prog, sidx);
                    }
                }
                break;
            case BlueprintPinType::Entity:
                if (meta.reg_idx < ScriptVmInstance::kMaxEntityRegs) {
                    e.entity_val = inst.entity_regs[meta.reg_idx];
                }
                break;
            case BlueprintPinType::Exec:
                break;
        }
        out.push_back(std::move(e));
    }
    return out;
}

void BlueprintDebugger::reset_trace() noexcept {
    active_nodes_.clear();
    node_exec_counts_.clear();
    total_steps_ = 0;
    clear_pause();
}

void BlueprintDebugger::clear() noexcept {
    breakpoints_.clear();
    reset_trace();
}

} // namespace stratum::scripting
