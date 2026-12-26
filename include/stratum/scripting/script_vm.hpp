#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scripting/script_abi.hpp"
#include "stratum/scripting/script_host.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string_view>

namespace stratum::scripting {

enum class VmOp : uint8_t {
    Nop = 0,
    Return,

    LoadConst,          // regs[dst] = const_floats[imm]
    Move,               // regs[dst] = regs[src_a]

    Add,                // regs[dst] = regs[src_a] + regs[src_b]
    Sub,                // regs[dst] = regs[src_a] - regs[src_b]
    Mul,                // regs[dst] = regs[src_a] * regs[src_b]
    Div,                // regs[dst] = (regs[src_b] != 0) ? regs[src_a] / regs[src_b] : 0
    Neg,                // regs[dst] = -regs[src_a]

    CmpEq,              // regs[dst] = (regs[src_a] == regs[src_b]) ? 1.0f : 0.0f
    CmpNe,              // regs[dst] = (regs[src_a] != regs[src_b]) ? 1.0f : 0.0f
    CmpLt,              // regs[dst] = (regs[src_a] <  regs[src_b]) ? 1.0f : 0.0f
    CmpLe,              // regs[dst] = (regs[src_a] <= regs[src_b]) ? 1.0f : 0.0f
    CmpGt,              // regs[dst] = (regs[src_a] >  regs[src_b]) ? 1.0f : 0.0f
    CmpGe,              // regs[dst] = (regs[src_a] >= regs[src_b]) ? 1.0f : 0.0f
    LogicalNot,         // regs[dst] = (regs[src_a] == 0.0f) ? 1.0f : 0.0f

    Jump,               // pc = imm
    JumpIfFalse,        // if (regs[src_a] == 0.0f) pc = imm

    LoadDt,             // regs[dst] = dt
    LoadPos,            // regs[dst]=pos.x, regs[dst+1]=pos.y, regs[dst+2]=pos.z
    LoadVel,            // regs[dst]=vel.x, regs[dst+1]=vel.y, regs[dst+2]=vel.z
    GetActionPressed,   // regs[dst] = is_action_pressed(str[imm]) ? 1.0f : 0.0f
    GetActionJustPressed,// regs[dst] = just_action_pressed(str[imm]) ? 1.0f : 0.0f
    GetAxis,            // regs[dst] = get_axis(str[imm])

    SetPos,             // set_position(regs[dst], regs[src_a], regs[src_b])
    AddPos,             // pos += (regs[dst], regs[src_a], regs[src_b])
    SetVel,             // sets velocity via impulse delta: (target - cur)
    AddVel,             // adds velocity delta directly as impulse-equivalent (or vel delta)
    ApplyImpulse,       // apply_impulse(regs[dst], regs[src_a], regs[src_b])
    PlaySound,          // play_audio(str[imm], regs[src_a], regs[src_b])
    Log                 // log_info(str[imm])
};

struct VmInstruction {
    VmOp op = VmOp::Nop;
    uint8_t dst = 0;
    uint8_t src_a = 0;
    uint8_t src_b = 0;
    uint32_t imm = 0;
};
static_assert(sizeof(VmInstruction) == 8);

struct VmActionHook {
    uint32_t action_str_idx = 0;
    uint32_t entry_pc = 0;
    bool on_hold = false;
};

struct VmVarInit {
    uint64_t name_hash = 0;
    uint16_t reg_idx = 0;
    uint16_t pad = 0;
    float initial_value = 0.0f;
};

struct ScriptProgram {
    ScriptingVector<VmInstruction> code;
    ScriptingVector<float> const_floats;
    ScriptingVector<char> string_pool;
    ScriptingVector<uint32_t> string_offsets;
    ScriptingVector<VmActionHook> action_hooks;
    ScriptingVector<VmVarInit> var_inits;

    uint32_t on_init_pc = UINT32_MAX;
    uint32_t on_update_pc = UINT32_MAX;
    uint32_t register_count = 0;
    uint64_t source_hash = 0;

    [[nodiscard]] const char* get_string(uint32_t idx) const noexcept {
        if (idx >= string_offsets.size()) {
            return "";
        }
        const uint32_t off = string_offsets[idx];
        if (off >= string_pool.size()) {
            return "";
        }
        return string_pool.data() + off;
    }

    void clear() noexcept {
        code.clear();
        const_floats.clear();
        string_pool.clear();
        string_offsets.clear();
        action_hooks.clear();
        var_inits.clear();
        on_init_pc = UINT32_MAX;
        on_update_pc = UINT32_MAX;
        register_count = 0;
        source_hash = 0;
    }
};

struct ScriptVmInstance {
    static constexpr uint32_t kMaxRegisters = 64u;

    std::array<float, kMaxRegisters> regs{};
    bool initialized = false;

    void init_from(const ScriptProgram& prog) noexcept {
        regs.fill(0.0f);
        for (const VmVarInit& v : prog.var_inits) {
            if (v.reg_idx < kMaxRegisters) {
                regs[v.reg_idx] = v.initial_value;
            }
        }
        initialized = false;
    }

    void preserve_from(const ScriptProgram& old_prog, const ScriptProgram& new_prog) noexcept {
        std::array<float, kMaxRegisters> next_regs{};
        for (const VmVarInit& nv : new_prog.var_inits) {
            if (nv.reg_idx >= kMaxRegisters) {
                continue;
            }
            float val = nv.initial_value;
            for (const VmVarInit& ov : old_prog.var_inits) {
                if (ov.name_hash == nv.name_hash && ov.reg_idx < kMaxRegisters) {
                    val = regs[ov.reg_idx];
                    break;
                }
            }
            next_regs[nv.reg_idx] = val;
        }
        regs = next_regs;
    }
};

struct ScriptVmExtApi {
    bool (*set_velocity)(void* host_ctx, uint64_t entity, StratumVec3 vel) = nullptr;
    bool (*add_velocity)(void* host_ctx, uint64_t entity, StratumVec3 delta_vel) = nullptr;
};

class ScriptVm {
public:
    static constexpr size_t kMaxSourceBytes = 1024u * 1024u;
    static constexpr uint32_t kMaxNestingDepth = 32u;
    static constexpr uint32_t kMaxInstructions = 16384u;
    static constexpr uint32_t kMaxStrings = 256u;
    static constexpr uint32_t kMaxExecSteps = 65536u;

    // Compiles `.stscript` text rules or JSON action graphs into compact register bytecode.
    [[nodiscard]] static Result<ScriptProgram> compile(std::string_view source);

    // Reads and compiles a `.stscript` or JSON file from disk.
    [[nodiscard]] static Result<ScriptProgram> compile_file(const std::filesystem::path& path);

    // Runs only the `on_init` block if present and marks `inst.initialized = true`.
    static void execute_init(const ScriptProgram& prog,
                             ScriptVmInstance& inst,
                             const StratumScriptHostApi& api,
                             void* host_ctx,
                             uint64_t entity) noexcept;

    // Executes one frame (`on_init` if uninitialized, `on_update`, and matching `on_action` hooks)
    // with zero heap allocations.
    static void execute_frame(const ScriptProgram& prog,
                              ScriptVmInstance& inst,
                              const StratumScriptHostApi& api,
                              void* host_ctx,
                              uint64_t entity,
                              float dt,
                              const ScriptVmExtApi* ext = nullptr) noexcept;
};

} // namespace stratum::scripting
