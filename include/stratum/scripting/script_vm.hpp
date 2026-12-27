#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scripting/script_abi.hpp"
#include "stratum/scripting/script_host.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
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
    Log,                // log_info(str[imm])

    // Rank 34 Visual Blueprint VM extensions (zero-allocation register ops)
    Min,                // regs[dst] = min(regs[src_a], regs[src_b])
    Max,                // regs[dst] = max(regs[src_a], regs[src_b])
    Abs,                // regs[dst] = abs(regs[src_a])
    Sin,                // regs[dst] = sin(regs[src_a])
    Cos,                // regs[dst] = cos(regs[src_a])
    Floor,              // regs[dst] = floor(regs[src_a])
    Clamp,              // regs[dst] = clamp(regs[src_a], regs[src_b], regs[imm])
    Lerp,               // regs[dst] = lerp(regs[src_a], regs[src_b], regs[imm])
    LogicalAnd,         // regs[dst] = (regs[src_a] != 0 && regs[src_b] != 0) ? 1 : 0
    LogicalOr,          // regs[dst] = (regs[src_a] != 0 || regs[src_b] != 0) ? 1 : 0
    LogicalXor,         // regs[dst] = ((regs[src_a] != 0) != (regs[src_b] != 0)) ? 1 : 0
    Vec3Length,         // regs[dst] = length(regs[src_a..+2])
    Vec3Normalize,      // regs[dst..+2] = normalize(regs[src_a..+2])
    Vec3Dot,            // regs[dst] = dot(regs[src_a..+2], regs[src_b..+2])
    Vec3Cross,          // regs[dst..+2] = cross(regs[src_a..+2], regs[src_b..+2])
    Vec3Distance,       // regs[dst] = distance(regs[src_a..+2], regs[src_b..+2])
    LoadEntitySelf,     // entity_regs[dst] = current entity
    LoadEventEntity,    // entity_regs[dst] = inst.last_event_entity
    LoadEventFloat,     // regs[dst] = inst.last_event_float
    LoadEventString,    // string_regs[dst] = inst.last_event_str_idx
    MoveEntity,         // entity_regs[dst] = entity_regs[src_a]
    MoveString,         // string_regs[dst] = string_regs[src_a]
    LoadStringConst,    // string_regs[dst] = imm
    FindEntityByName,   // entity_regs[dst] = entity_find(str[imm])
    LoadPosEnt,         // regs[dst..+2] = get_position(entity_regs[src_a] or self if src_a==255)
    SetPosEnt,          // set_position(entity_regs[imm] or self if imm==255, regs[dst], regs[src_a], regs[src_b])
    AddPosEnt,          // add_position(entity_regs[imm] or self if imm==255, regs[dst], regs[src_a], regs[src_b])
    LoadVelEnt,         // regs[dst..+2] = get_velocity(entity_regs[src_a] or self if src_a==255)
    SetVelEnt,          // set_velocity(entity_regs[imm] or self if imm==255, regs[dst], regs[src_a], regs[src_b])
    ApplyImpulseEnt,    // apply_impulse(entity_regs[imm] or self if imm==255, regs[dst], regs[src_a], regs[src_b])
    Raycast,            // origin=regs[src_a..+2], dir=regs[src_b..+2], max_dist=regs[imm&0xFF], out regs[dst..+7], ent[(imm>>8)&0xFF]
    TriggerParticleBurst, // target=entity_regs[src_a] (or str[imm] if src_a==255), count=regs[src_b]
    SetAnimParam,       // param=str[imm], type=dst(0=f,1=b,2=i,3=trig), ent=src_a(255=self), val=regs[src_b]
    EmitEvent,          // event=str[imm], val=regs[src_a] (0 if 255), payload=string_regs[src_b] (empty if 255)
    SpawnPrefab,        // uri=str[imm], pos=regs[src_a..+2], out entity_regs[dst]
    LogFormatted        // msg=str[imm], opt float=src_a(255=none), opt str_reg=src_b(255=none)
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

struct VmCustomEventHook {
    uint32_t event_str_idx = 0;
    uint32_t entry_pc = 0;
};

struct VmPcSourceMapEntry {
    uint32_t pc = 0;
    uint32_t node_id = 0;
};

struct VmVarMeta {
    uint32_t name_str_idx = 0;
    uint64_t name_hash = 0;
    uint8_t pin_type = 3; // BlueprintPinType cast to uint8_t
    uint8_t pad = 0;
    uint16_t reg_idx = 0;
};

struct VmStringVarInit {
    uint64_t name_hash = 0;
    uint16_t reg_idx = 0;
    uint16_t pad = 0;
    uint32_t str_idx = 0;
};

struct ScriptProgram {
    ScriptingVector<VmInstruction> code;
    ScriptingVector<float> const_floats;
    ScriptingVector<char> string_pool;
    ScriptingVector<uint32_t> string_offsets;
    ScriptingVector<VmActionHook> action_hooks;
    ScriptingVector<VmVarInit> var_inits;
    ScriptingVector<VmStringVarInit> string_var_inits;
    ScriptingVector<VmCustomEventHook> custom_event_hooks;
    ScriptingVector<VmPcSourceMapEntry> source_map;
    ScriptingVector<VmVarMeta> var_meta;

    uint32_t on_init_pc = UINT32_MAX;
    uint32_t on_update_pc = UINT32_MAX;
    uint32_t on_trigger_enter_pc = UINT32_MAX;
    uint32_t on_trigger_filter_str_idx = UINT32_MAX;
    uint32_t on_collision_pc = UINT32_MAX;
    uint32_t on_collision_filter_str_idx = UINT32_MAX;
    uint32_t register_count = 0;
    uint64_t source_hash = 0;
    bool is_blueprint = false;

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

    [[nodiscard]] uint32_t node_id_for_pc(uint32_t pc) const noexcept {
        if (source_map.empty()) {
            return 0u;
        }
        size_t lo = 0;
        size_t hi = source_map.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2u;
            if (source_map[mid].pc < pc) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < source_map.size() && source_map[lo].pc == pc) {
            return source_map[lo].node_id;
        }
        return 0u;
    }

    void clear() noexcept {
        code.clear();
        const_floats.clear();
        string_pool.clear();
        string_offsets.clear();
        action_hooks.clear();
        var_inits.clear();
        string_var_inits.clear();
        custom_event_hooks.clear();
        source_map.clear();
        var_meta.clear();
        on_init_pc = UINT32_MAX;
        on_update_pc = UINT32_MAX;
        on_trigger_enter_pc = UINT32_MAX;
        on_trigger_filter_str_idx = UINT32_MAX;
        on_collision_pc = UINT32_MAX;
        on_collision_filter_str_idx = UINT32_MAX;
        register_count = 0;
        source_hash = 0;
        is_blueprint = false;
    }
};

struct ScriptVmInstance {
    static constexpr uint32_t kMaxRegisters = 128u;
    static constexpr uint32_t kMaxEntityRegs = 16u;
    static constexpr uint32_t kMaxStringRegs = 16u;
    static constexpr uint32_t kDynamicStringBase = 0x80000000u;
    static constexpr uint32_t kEventStringSlot = kMaxStringRegs;
    static constexpr uint32_t kDynamicStringSlots = kMaxStringRegs + 1u;
    static constexpr size_t kDynamicStringCapacity = 128u;
    static constexpr uint8_t kVarPinTypeString = 5u;
    static constexpr uint8_t kVarPinTypeEntity = 6u;

    std::array<float, kMaxRegisters> regs{};
    std::array<uint64_t, kMaxEntityRegs> entity_regs{};
    std::array<uint32_t, kMaxStringRegs> string_regs{};
    std::array<std::array<char, kDynamicStringCapacity>, kDynamicStringSlots> dynamic_strings{};
    uint64_t last_event_entity = STRATUM_SCRIPT_NULL_ENTITY;
    float last_event_float = 0.0f;
    uint32_t last_event_str_idx = UINT32_MAX;
    uint32_t paused_pc = UINT32_MAX;
    uint32_t paused_node_id = 0;
    bool is_paused = false;
    bool initialized = false;

    static void copy_into_slot(std::array<char, kDynamicStringCapacity>& dst, std::string_view src) noexcept {
        const size_t n = std::min(src.size(), kDynamicStringCapacity - 1u);
        if (n > 0u) {
            std::memcpy(dst.data(), src.data(), n);
        }
        dst[n] = '\0';
    }

    void set_event_payload(std::string_view payload) noexcept {
        copy_into_slot(dynamic_strings[kEventStringSlot], payload);
        last_event_str_idx = kDynamicStringBase | kEventStringSlot;
    }

    void set_dynamic_string_reg(uint32_t reg_idx, std::string_view text) noexcept {
        if (reg_idx >= kMaxStringRegs) {
            return;
        }
        copy_into_slot(dynamic_strings[reg_idx], text);
        string_regs[reg_idx] = kDynamicStringBase | reg_idx;
    }

    [[nodiscard]] const char* resolve_string(const ScriptProgram& prog, uint32_t str_idx) const noexcept {
        if (str_idx == UINT32_MAX) {
            return "";
        }
        if ((str_idx & kDynamicStringBase) != 0u) {
            const uint32_t slot = str_idx & ~kDynamicStringBase;
            if (slot < kDynamicStringSlots) {
                return dynamic_strings[slot].data();
            }
            return "";
        }
        return prog.get_string(str_idx);
    }

    void init_from(const ScriptProgram& prog) noexcept {
        regs.fill(0.0f);
        entity_regs.fill(STRATUM_SCRIPT_NULL_ENTITY);
        string_regs.fill(UINT32_MAX);
        for (auto& buf : dynamic_strings) {
            buf[0] = '\0';
        }
        for (const VmVarInit& v : prog.var_inits) {
            if (v.reg_idx < kMaxRegisters) {
                regs[v.reg_idx] = v.initial_value;
            }
        }
        for (const VmStringVarInit& sv : prog.string_var_inits) {
            if (sv.reg_idx < kMaxStringRegs) {
                string_regs[sv.reg_idx] = sv.str_idx;
            }
        }
        last_event_entity = STRATUM_SCRIPT_NULL_ENTITY;
        last_event_float = 0.0f;
        last_event_str_idx = UINT32_MAX;
        paused_pc = UINT32_MAX;
        paused_node_id = 0;
        is_paused = false;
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

        // Preserve Entity variables matched by name_hash across variable reordering
        std::array<uint64_t, kMaxEntityRegs> next_entities{};
        next_entities.fill(STRATUM_SCRIPT_NULL_ENTITY);
        for (const VmVarMeta& nm : new_prog.var_meta) {
            if (nm.pin_type != kVarPinTypeEntity || nm.reg_idx >= kMaxEntityRegs) {
                continue;
            }
            for (const VmVarMeta& om : old_prog.var_meta) {
                if (om.pin_type == kVarPinTypeEntity && om.name_hash == nm.name_hash &&
                    om.reg_idx < kMaxEntityRegs) {
                    next_entities[nm.reg_idx] = entity_regs[om.reg_idx];
                    break;
                }
            }
        }
        entity_regs = next_entities;

        // Preserve String variables (both literal pool and dynamic payload strings) matched by name_hash
        std::array<uint32_t, kMaxStringRegs> next_strs{};
        next_strs.fill(UINT32_MAX);
        std::array<std::array<char, kDynamicStringCapacity>, kDynamicStringSlots> next_dyn{};
        for (auto& buf : next_dyn) {
            buf[0] = '\0';
        }
        next_dyn[kEventStringSlot] = dynamic_strings[kEventStringSlot];

        for (const VmStringVarInit& ns : new_prog.string_var_inits) {
            if (ns.reg_idx < kMaxStringRegs) {
                next_strs[ns.reg_idx] = ns.str_idx;
            }
        }
        for (const VmVarMeta& nm : new_prog.var_meta) {
            if (nm.pin_type != kVarPinTypeString || nm.reg_idx >= kMaxStringRegs) {
                continue;
            }
            for (const VmVarMeta& om : old_prog.var_meta) {
                if (om.pin_type == kVarPinTypeString && om.name_hash == nm.name_hash &&
                    om.reg_idx < kMaxStringRegs) {
                    const uint32_t old_sidx = string_regs[om.reg_idx];
                    if (old_sidx != UINT32_MAX) {
                        const char* old_text = resolve_string(old_prog, old_sidx);
                        copy_into_slot(next_dyn[nm.reg_idx], old_text);
                        next_strs[nm.reg_idx] = kDynamicStringBase | static_cast<uint32_t>(nm.reg_idx);
                    }
                    break;
                }
            }
        }
        string_regs = next_strs;
        dynamic_strings = next_dyn;
        paused_pc = UINT32_MAX;
        paused_node_id = 0;
        is_paused = false;
    }
};

class BlueprintDebugger;

struct ScriptVmExtApi {
    bool (*set_velocity)(void* host_ctx, uint64_t entity, StratumVec3 vel) = nullptr;
    bool (*add_velocity)(void* host_ctx, uint64_t entity, StratumVec3 delta_vel) = nullptr;
    bool (*raycast)(void* host_ctx, StratumVec3 origin, StratumVec3 dir, float max_dist,
                    StratumVec3* out_point, StratumVec3* out_normal, float* out_dist,
                    uint64_t* out_entity) = nullptr;
    bool (*trigger_particle_burst)(void* host_ctx, uint64_t target_entity,
                                   const char* target_name, uint32_t count) = nullptr;
    bool (*set_anim_param)(void* host_ctx, uint64_t target_entity,
                           const char* param_name, uint8_t param_type, float value) = nullptr;
    void (*emit_event)(void* host_ctx, uint64_t source_entity,
                       const char* event_name, float value, const char* payload) = nullptr;
    uint64_t (*spawn_prefab)(void* host_ctx, const char* prefab_uri, StratumVec3 pos) = nullptr;
    BlueprintDebugger* debugger = nullptr;
    uint64_t active_script_id = 0;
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

    // Resumes a breakpoint-paused VM instance from `inst.paused_pc`.
    static void resume_paused(const ScriptProgram& prog,
                              ScriptVmInstance& inst,
                              const StratumScriptHostApi& api,
                              void* host_ctx,
                              uint64_t entity,
                              float dt,
                              const ScriptVmExtApi* ext = nullptr) noexcept;

    // Executes an explicit event entrypoint (OnTriggerEnter, OnCollision, OnCustomEvent).
    static void execute_entry(const ScriptProgram& prog,
                              ScriptVmInstance& inst,
                              const StratumScriptHostApi& api,
                              void* host_ctx,
                              uint64_t entity,
                              float dt,
                              uint32_t entry_pc,
                              const ScriptVmExtApi* ext = nullptr) noexcept;
};

} // namespace stratum::scripting
