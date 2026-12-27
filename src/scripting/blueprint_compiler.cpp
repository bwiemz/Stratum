#include "stratum/scripting/blueprint_compiler.hpp"

#include "stratum/core/hash.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace stratum::scripting {

namespace {

static_assert(static_cast<uint8_t>(BlueprintPinType::String) == ScriptVmInstance::kVarPinTypeString);
static_assert(static_cast<uint8_t>(BlueprintPinType::Entity) == ScriptVmInstance::kVarPinTypeEntity);

constexpr uint32_t kMaxCompileDepth = 64u;
constexpr uint32_t kMaxForLoopSteps = 4096u;
constexpr uint8_t kNoReg = 255u;

struct RegRef {
    BlueprintPinType type = BlueprintPinType::Float;
    uint8_t base_reg = 0; // Float/Bool/Int/Vec3 -> regs[base..], Entity -> entity_regs[base], String -> string_regs[base]
};

struct VarSlot {
    BlueprintPinType type = BlueprintPinType::Float;
    uint8_t reg_idx = 0;
};

struct DelaySlot {
    uint32_t node_id = 0;
    uint8_t timer_reg = 0;
    uint8_t dur_reg = 0;
};

struct RaycastCache {
    uint8_t hit_reg = 0;
    uint8_t px_reg = 0;
    uint8_t nx_reg = 0;
    uint8_t dist_reg = 0;
    uint8_t ent_reg = 0;
};

class BlueprintCompilerImpl {
public:
    explicit BlueprintCompilerImpl(const BlueprintGraph& graph) : graph_(graph) {}

    Result<ScriptProgram> compile() {
        if (auto vst = validate_blueprint_graph(graph_); !vst) {
            return std::unexpected(vst.error());
        }

        prog_.is_blueprint = true;
        prog_.source_hash = fnv1a_64(format_stbp(graph_));

        // 1. Allocate persistent variable registers (recorded in var_inits + var_meta)
        for (const BlueprintVariable& v : graph_.variables) {
            auto str_idx = add_string(v.name);
            if (!str_idx) return std::unexpected(str_idx.error());
            const uint64_t nhash = fnv1a_64(v.name);

            switch (v.type) {
                case BlueprintPinType::Bool:
                case BlueprintPinType::Int:
                case BlueprintPinType::Float: {
                    auto r = alloc_persistent_float(1u);
                    if (!r) return std::unexpected(r.error());
                    float init_v = 0.0f;
                    if (v.type == BlueprintPinType::Bool) init_v = v.default_value.bool_val ? 1.0f : 0.0f;
                    else if (v.type == BlueprintPinType::Int) init_v = static_cast<float>(v.default_value.int_val);
                    else init_v = v.default_value.float_val;
                    prog_.var_inits.push_back(VmVarInit{nhash, *r, 0u, init_v});
                    prog_.var_meta.push_back(VmVarMeta{*str_idx, nhash, static_cast<uint8_t>(v.type), 0u, *r});
                    vars_[v.name] = VarSlot{v.type, *r};
                    break;
                }
                case BlueprintPinType::Vec3: {
                    auto r = alloc_persistent_float(3u);
                    if (!r) return std::unexpected(r.error());
                    prog_.var_inits.push_back(VmVarInit{fnv1a_64(v.name + ".x"), *r, 0u, v.default_value.vec3_val.x});
                    prog_.var_inits.push_back(VmVarInit{fnv1a_64(v.name + ".y"), static_cast<uint16_t>(*r + 1u), 0u, v.default_value.vec3_val.y});
                    prog_.var_inits.push_back(VmVarInit{fnv1a_64(v.name + ".z"), static_cast<uint16_t>(*r + 2u), 0u, v.default_value.vec3_val.z});
                    prog_.var_meta.push_back(VmVarMeta{*str_idx, nhash, static_cast<uint8_t>(v.type), 0u, *r});
                    vars_[v.name] = VarSlot{v.type, *r};
                    break;
                }
                case BlueprintPinType::String: {
                    auto r = alloc_persistent_string();
                    if (!r) return std::unexpected(r.error());
                    auto def_s = add_string(v.default_value.string_val);
                    if (!def_s) return std::unexpected(def_s.error());
                    prog_.string_var_inits.push_back(VmStringVarInit{nhash, *r, 0u, *def_s});
                    prog_.var_meta.push_back(VmVarMeta{*str_idx, nhash, static_cast<uint8_t>(v.type), 0u, *r});
                    vars_[v.name] = VarSlot{v.type, *r};
                    break;
                }
                case BlueprintPinType::Entity: {
                    auto r = alloc_persistent_entity();
                    if (!r) return std::unexpected(r.error());
                    prog_.var_meta.push_back(VmVarMeta{*str_idx, nhash, static_cast<uint8_t>(v.type), 0u, *r});
                    vars_[v.name] = VarSlot{v.type, *r};
                    break;
                }
                case BlueprintPinType::Exec:
                    break;
            }
        }

        // 2. Allocate persistent state registers for stateful Flow nodes (Delay, DoOnce, Gate, ForLoop index)
        for (const BlueprintNode& n : graph_.nodes) {
            if (n.kind == BlueprintNodeKind::Delay) {
                auto r = alloc_persistent_float(2u);
                if (!r) return std::unexpected(r.error());
                prog_.var_inits.push_back(VmVarInit{fnv1a_64("__bp_delay_t_" + std::to_string(n.id)), *r, 0u, -1.0f});
                const float def_dur = (n.float_param > 0.0f) ? n.float_param : 1.0f;
                prog_.var_inits.push_back(VmVarInit{fnv1a_64("__bp_delay_d_" + std::to_string(n.id)), static_cast<uint16_t>(*r + 1u), 0u, def_dur});
                delays_.push_back(DelaySlot{n.id, *r, static_cast<uint8_t>(*r + 1u)});
                delay_map_[n.id] = DelaySlot{n.id, *r, static_cast<uint8_t>(*r + 1u)};
            } else if (n.kind == BlueprintNodeKind::DoOnce) {
                auto r = alloc_persistent_float(1u);
                if (!r) return std::unexpected(r.error());
                prog_.var_inits.push_back(VmVarInit{fnv1a_64("__bp_once_" + std::to_string(n.id)), *r, 0u, 0.0f});
                do_once_reg_[n.id] = *r;
            } else if (n.kind == BlueprintNodeKind::Gate) {
                auto r = alloc_persistent_float(1u);
                if (!r) return std::unexpected(r.error());
                prog_.var_inits.push_back(VmVarInit{fnv1a_64("__bp_gate_" + std::to_string(n.id)), *r, 0u, n.bool_param ? 1.0f : 0.0f});
                gate_reg_[n.id] = *r;
            } else if (n.kind == BlueprintNodeKind::ForLoop) {
                auto r = alloc_persistent_float(1u);
                if (!r) return std::unexpected(r.error());
                for_index_reg_[n.id] = *r;
            } else if (n.kind == BlueprintNodeKind::SpawnPrefab) {
                auto er = alloc_persistent_entity();
                if (!er) return std::unexpected(er.error());
                spawn_out_ent_reg_[n.id] = *er;
            }
        }

        // 3. Compile event entrypoints deterministically (sorted by node_id)
        std::vector<const BlueprintNode*> sorted_nodes;
        sorted_nodes.reserve(graph_.nodes.size());
        for (const BlueprintNode& n : graph_.nodes) sorted_nodes.push_back(&n);
        std::sort(sorted_nodes.begin(), sorted_nodes.end(),
                  [](const BlueprintNode* a, const BlueprintNode* b) { return a->id < b->id; });

        // OnInit
        std::vector<const BlueprintNode*> on_inits;
        std::vector<const BlueprintNode*> on_updates;
        std::vector<const BlueprintNode*> on_triggers;
        std::vector<const BlueprintNode*> on_collisions;
        for (const BlueprintNode* n : sorted_nodes) {
            if (n->kind == BlueprintNodeKind::OnInit) on_inits.push_back(n);
            else if (n->kind == BlueprintNodeKind::OnUpdate) on_updates.push_back(n);
            else if (n->kind == BlueprintNodeKind::OnTriggerEnter) on_triggers.push_back(n);
            else if (n->kind == BlueprintNodeKind::OnCollision) on_collisions.push_back(n);
        }

        if (!on_inits.empty()) {
            prog_.on_init_pc = current_pc();
            for (const BlueprintNode* n : on_inits) {
                if (auto st = emit(n->id, VmOp::Nop); !st) return std::unexpected(st.error());
                if (auto st = compile_exec_from(n->id, "exec", 0u); !st) return std::unexpected(st.error());
            }
            if (auto st = emit(0u, VmOp::Return); !st) return std::unexpected(st.error());
        }

        // OnUpdate (plus Delay timer tick prologue so one-shot event Delays advance every frame!)
        if (!on_updates.empty() || !delays_.empty()) {
            prog_.on_update_pc = current_pc();
            for (const DelaySlot& ds : delays_) {
                if (auto st = emit_delay_tick(ds); !st) return std::unexpected(st.error());
            }
            for (const BlueprintNode* n : on_updates) {
                if (auto st = emit(n->id, VmOp::Nop); !st) return std::unexpected(st.error());
                if (auto st = compile_exec_from(n->id, "exec", 0u); !st) return std::unexpected(st.error());
            }
            if (auto st = emit(0u, VmOp::Return); !st) return std::unexpected(st.error());
        }

        // OnAction hooks
        for (const BlueprintNode* n : sorted_nodes) {
            if (n->kind != BlueprintNodeKind::OnAction) continue;
            auto act_s = add_string(n->str_param.empty() ? "Fire" : n->str_param);
            if (!act_s) return std::unexpected(act_s.error());
            const uint32_t entry_pc = current_pc();
            if (auto st = emit(n->id, VmOp::Nop); !st) return std::unexpected(st.error());
            if (auto st = compile_exec_from(n->id, "exec", 0u); !st) return std::unexpected(st.error());
            if (auto st = emit(0u, VmOp::Return); !st) return std::unexpected(st.error());
            prog_.action_hooks.push_back(VmActionHook{*act_s, entry_pc, n->bool_param});
        }

        // OnTriggerEnter
        if (!on_triggers.empty()) {
            prog_.on_trigger_enter_pc = current_pc();
            if (!on_triggers.front()->str_param.empty()) {
                auto fs = add_string(on_triggers.front()->str_param);
                if (!fs) return std::unexpected(fs.error());
                prog_.on_trigger_filter_str_idx = *fs;
            }
            for (const BlueprintNode* n : on_triggers) {
                if (auto st = emit(n->id, VmOp::Nop); !st) return std::unexpected(st.error());
                if (auto st = compile_exec_from(n->id, "exec", 0u); !st) return std::unexpected(st.error());
            }
            if (auto st = emit(0u, VmOp::Return); !st) return std::unexpected(st.error());
        }

        // OnCollision
        if (!on_collisions.empty()) {
            prog_.on_collision_pc = current_pc();
            if (!on_collisions.front()->str_param.empty()) {
                auto fs = add_string(on_collisions.front()->str_param);
                if (!fs) return std::unexpected(fs.error());
                prog_.on_collision_filter_str_idx = *fs;
            }
            for (const BlueprintNode* n : on_collisions) {
                if (auto st = emit(n->id, VmOp::Nop); !st) return std::unexpected(st.error());
                if (auto st = compile_exec_from(n->id, "exec", 0u); !st) return std::unexpected(st.error());
            }
            if (auto st = emit(0u, VmOp::Return); !st) return std::unexpected(st.error());
        }

        // OnCustomEvent hooks
        for (const BlueprintNode* n : sorted_nodes) {
            if (n->kind != BlueprintNodeKind::OnCustomEvent) continue;
            auto ev_s = add_string(n->str_param);
            if (!ev_s) return std::unexpected(ev_s.error());
            const uint32_t entry_pc = current_pc();
            if (auto st = emit(n->id, VmOp::Nop); !st) return std::unexpected(st.error());
            if (auto st = compile_exec_from(n->id, "exec", 0u); !st) return std::unexpected(st.error());
            if (auto st = emit(0u, VmOp::Return); !st) return std::unexpected(st.error());
            prog_.custom_event_hooks.push_back(VmCustomEventHook{*ev_s, entry_pc});
        }

        prog_.register_count = std::min<uint32_t>(peak_float_reg_, ScriptVmInstance::kMaxRegisters);
        return std::move(prog_);
    }

private:
    uint32_t current_pc() const noexcept { return static_cast<uint32_t>(prog_.code.size()); }

    Status emit(uint32_t node_id, VmOp op, uint8_t dst = 0, uint8_t a = 0, uint8_t b = 0, uint32_t imm = 0) {
        if (prog_.code.size() >= ScriptVm::kMaxInstructions) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds max VM instructions"));
        }
        const uint32_t pc = current_pc();
        prog_.code.push_back(VmInstruction{op, dst, a, b, imm});
        if (node_id != 0u) {
            prog_.source_map.push_back(VmPcSourceMapEntry{pc, node_id});
        }
        return {};
    }

    Result<uint32_t> add_const_float(float v) {
        for (size_t i = 0; i < prog_.const_floats.size(); ++i) {
            if (prog_.const_floats[i] == v) return static_cast<uint32_t>(i);
        }
        const uint32_t idx = static_cast<uint32_t>(prog_.const_floats.size());
        prog_.const_floats.push_back(v);
        return idx;
    }

    Result<uint32_t> add_string(std::string_view sv) {
        for (size_t i = 0; i < prog_.string_offsets.size(); ++i) {
            if (std::string_view(prog_.get_string(static_cast<uint32_t>(i))) == sv) {
                return static_cast<uint32_t>(i);
            }
        }
        if (prog_.string_offsets.size() >= ScriptVm::kMaxStrings) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds max string pool count"));
        }
        const uint32_t off = static_cast<uint32_t>(prog_.string_pool.size());
        prog_.string_offsets.push_back(off);
        prog_.string_pool.insert(prog_.string_pool.end(), sv.begin(), sv.end());
        prog_.string_pool.push_back('\0');
        return static_cast<uint32_t>(prog_.string_offsets.size() - 1u);
    }

    Result<uint8_t> alloc_persistent_float(uint32_t count) {
        if (next_persistent_float_ + count > 64u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds 64 persistent float registers"));
        }
        const uint8_t base = static_cast<uint8_t>(next_persistent_float_);
        next_persistent_float_ += count;
        temp_float_top_ = next_persistent_float_;
        peak_float_reg_ = std::max(peak_float_reg_, next_persistent_float_);
        return base;
    }

    Result<uint8_t> alloc_persistent_entity() {
        if (next_persistent_ent_ >= 8u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds 8 persistent entity registers"));
        }
        const uint8_t r = static_cast<uint8_t>(next_persistent_ent_++);
        temp_ent_top_ = next_persistent_ent_;
        return r;
    }

    Result<uint8_t> alloc_persistent_string() {
        if (next_persistent_str_ >= 8u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds 8 persistent string registers"));
        }
        const uint8_t r = static_cast<uint8_t>(next_persistent_str_++);
        temp_str_top_ = next_persistent_str_;
        return r;
    }

    Result<uint8_t> alloc_temp_float(uint32_t count = 1u) {
        if (temp_float_top_ + count > ScriptVmInstance::kMaxRegisters) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint expression exceeds VM register limit"));
        }
        const uint8_t base = static_cast<uint8_t>(temp_float_top_);
        temp_float_top_ += count;
        peak_float_reg_ = std::max(peak_float_reg_, temp_float_top_);
        return base;
    }

    Result<uint8_t> alloc_temp_entity() {
        if (temp_ent_top_ >= ScriptVmInstance::kMaxEntityRegs) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds entity temp register limit"));
        }
        return static_cast<uint8_t>(temp_ent_top_++);
    }

    Result<uint8_t> alloc_temp_string() {
        if (temp_str_top_ >= ScriptVmInstance::kMaxStringRegs) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exceeds string temp register limit"));
        }
        return static_cast<uint8_t>(temp_str_top_++);
    }

    struct TempScope {
        BlueprintCompilerImpl& c;
        uint32_t saved_f;
        uint32_t saved_e;
        uint32_t saved_s;
        std::unordered_map<uint32_t, RaycastCache> saved_rc;
        explicit TempScope(BlueprintCompilerImpl& comp)
            : c(comp), saved_f(comp.temp_float_top_), saved_e(comp.temp_ent_top_),
              saved_s(comp.temp_str_top_), saved_rc(std::move(comp.raycast_cache_)) {
            c.raycast_cache_.clear();
        }
        ~TempScope() {
            c.temp_float_top_ = saved_f;
            c.temp_ent_top_ = saved_e;
            c.temp_str_top_ = saved_s;
            c.raycast_cache_ = std::move(saved_rc);
        }
    };

    const BlueprintLink* find_data_input_link(uint32_t to_node, std::string_view to_pin) const noexcept {
        for (const BlueprintLink& lk : graph_.links) {
            if (!lk.is_exec && lk.to_node == to_node && lk.to_pin == to_pin) {
                return &lk;
            }
        }
        return nullptr;
    }

    std::vector<const BlueprintLink*> find_exec_output_links(uint32_t from_node, std::string_view from_pin) const {
        std::vector<const BlueprintLink*> out;
        for (const BlueprintLink& lk : graph_.links) {
            if (lk.is_exec && lk.from_node == from_node && lk.from_pin == from_pin) {
                out.push_back(&lk);
            }
        }
        return out;
    }

    Status emit_load_float(uint32_t node_id, uint8_t dst, float val) {
        auto c = add_const_float(val);
        if (!c) return std::unexpected(c.error());
        return emit(node_id, VmOp::LoadConst, dst, 0, 0, *c);
    }

    Result<RegRef> eval_input(const BlueprintNode& consumer, std::string_view pin_name,
                              BlueprintPinType expected_type, BlueprintValue fallback = {}) {
        if (const BlueprintLink* lk = find_data_input_link(consumer.id, pin_name)) {
            return eval_output(lk->from_node, lk->from_pin, 0u);
        }
        BlueprintValue def = fallback;
        def.type = expected_type;
        if (const BlueprintValue* explicit_def = consumer.find_input_default(pin_name)) {
            def = *explicit_def;
        }
        switch (expected_type) {
            case BlueprintPinType::Bool: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(consumer.id, *r, def.bool_val ? 1.0f : 0.0f); !st) return std::unexpected(st.error());
                return RegRef{expected_type, *r};
            }
            case BlueprintPinType::Int: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(consumer.id, *r, static_cast<float>(def.int_val)); !st) return std::unexpected(st.error());
                return RegRef{expected_type, *r};
            }
            case BlueprintPinType::Float: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(consumer.id, *r, def.float_val); !st) return std::unexpected(st.error());
                return RegRef{expected_type, *r};
            }
            case BlueprintPinType::Vec3: {
                auto r = alloc_temp_float(3u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(consumer.id, *r, def.vec3_val.x); !st) return std::unexpected(st.error());
                if (auto st = emit_load_float(consumer.id, static_cast<uint8_t>(*r + 1u), def.vec3_val.y); !st) return std::unexpected(st.error());
                if (auto st = emit_load_float(consumer.id, static_cast<uint8_t>(*r + 2u), def.vec3_val.z); !st) return std::unexpected(st.error());
                return RegRef{expected_type, *r};
            }
            case BlueprintPinType::String: {
                auto r = alloc_temp_string();
                if (!r) return std::unexpected(r.error());
                auto s = add_string(def.string_val);
                if (!s) return std::unexpected(s.error());
                if (auto st = emit(consumer.id, VmOp::LoadStringConst, *r, 0, 0, *s); !st) return std::unexpected(st.error());
                return RegRef{expected_type, *r};
            }
            case BlueprintPinType::Entity: {
                auto r = alloc_temp_entity();
                if (!r) return std::unexpected(r.error());
                if (!consumer.str_param2.empty()) {
                    auto ns = add_string(consumer.str_param2);
                    if (!ns) return std::unexpected(ns.error());
                    if (auto st = emit(consumer.id, VmOp::FindEntityByName, *r, 0, 0, *ns); !st) return std::unexpected(st.error());
                } else {
                    if (auto st = emit(consumer.id, VmOp::LoadEntitySelf, *r); !st) return std::unexpected(st.error());
                }
                return RegRef{expected_type, *r};
            }
            case BlueprintPinType::Exec:
                return RegRef{BlueprintPinType::Exec, 0};
        }
        return RegRef{BlueprintPinType::Float, 0};
    }

    Result<RegRef> eval_output(uint32_t node_id, std::string_view out_pin, uint32_t depth) {
        if (depth > kMaxCompileDepth) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint data depth limit exceeded"));
        }
        const BlueprintNode* node = graph_.find_node(node_id);
        if (!node) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing Blueprint node " + std::to_string(node_id)));
        }

        switch (node->kind) {
            case BlueprintNodeKind::OnUpdate: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit(node->id, VmOp::LoadDt, *r); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *r};
            }
            case BlueprintNodeKind::OnTriggerEnter: {
                auto r = alloc_temp_entity();
                if (!r) return std::unexpected(r.error());
                if (auto st = emit(node->id, VmOp::LoadEventEntity, *r); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Entity, *r};
            }
            case BlueprintNodeKind::OnCollision: {
                if (out_pin == "other") {
                    auto r = alloc_temp_entity();
                    if (!r) return std::unexpected(r.error());
                    if (auto st = emit(node->id, VmOp::LoadEventEntity, *r); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Entity, *r};
                }
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit(node->id, VmOp::LoadEventFloat, *r); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *r};
            }
            case BlueprintNodeKind::OnCustomEvent: {
                if (out_pin == "payload") {
                    auto r = alloc_temp_string();
                    if (!r) return std::unexpected(r.error());
                    if (auto st = emit(node->id, VmOp::LoadEventString, *r); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::String, *r};
                }
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit(node->id, VmOp::LoadEventFloat, *r); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *r};
            }
            case BlueprintNodeKind::ForLoop: {
                auto it = for_index_reg_.find(node->id);
                if (it == for_index_reg_.end()) {
                    return std::unexpected(make_error(ErrorCode::Internal, "Missing ForLoop index register"));
                }
                return RegRef{BlueprintPinType::Int, it->second};
            }
            case BlueprintNodeKind::SpawnPrefab: {
                auto it = spawn_out_ent_reg_.find(node->id);
                if (it == spawn_out_ent_reg_.end()) {
                    return std::unexpected(make_error(ErrorCode::Internal, "Missing SpawnPrefab entity register"));
                }
                return RegRef{BlueprintPinType::Entity, it->second};
            }

            case BlueprintNodeKind::ConstBool: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(node->id, *r, node->bool_param ? 1.0f : 0.0f); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Bool, *r};
            }
            case BlueprintNodeKind::ConstInt: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(node->id, *r, static_cast<float>(node->int_param)); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Int, *r};
            }
            case BlueprintNodeKind::ConstFloat: {
                auto r = alloc_temp_float(1u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(node->id, *r, node->float_param); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *r};
            }
            case BlueprintNodeKind::ConstVec3: {
                auto r = alloc_temp_float(3u);
                if (!r) return std::unexpected(r.error());
                if (auto st = emit_load_float(node->id, *r, node->vec3_param.x); !st) return std::unexpected(st.error());
                if (auto st = emit_load_float(node->id, static_cast<uint8_t>(*r + 1u), node->vec3_param.y); !st) return std::unexpected(st.error());
                if (auto st = emit_load_float(node->id, static_cast<uint8_t>(*r + 2u), node->vec3_param.z); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Vec3, *r};
            }
            case BlueprintNodeKind::ConstString: {
                auto r = alloc_temp_string();
                if (!r) return std::unexpected(r.error());
                auto s = add_string(node->str_param);
                if (!s) return std::unexpected(s.error());
                if (auto st = emit(node->id, VmOp::LoadStringConst, *r, 0, 0, *s); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::String, *r};
            }

            case BlueprintNodeKind::GetVar:
            case BlueprintNodeKind::SetVar: {
                auto it = vars_.find(node->str_param);
                if (it == vars_.end()) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Unknown variable: " + node->str_param));
                }
                return RegRef{it->second.type, it->second.reg_idx};
            }

            case BlueprintNodeKind::FloatMath: {
                auto a = eval_input(*node, "a", BlueprintPinType::Float);
                if (!a) return std::unexpected(a.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                const std::string_view op = node->op.empty() ? std::string_view("add") : std::string_view(node->op);
                if (op == "abs" || op == "sin" || op == "cos" || op == "neg") {
                    const VmOp vop = (op == "abs") ? VmOp::Abs :
                                     (op == "sin") ? VmOp::Sin :
                                     (op == "cos") ? VmOp::Cos : VmOp::Neg;
                    if (auto st = emit(node->id, vop, *dst, a->base_reg); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Float, *dst};
                }
                auto b = eval_input(*node, "b", BlueprintPinType::Float);
                if (!b) return std::unexpected(b.error());
                VmOp vop = VmOp::Add;
                if (op == "sub") vop = VmOp::Sub;
                else if (op == "mul") vop = VmOp::Mul;
                else if (op == "div") vop = VmOp::Div;
                else if (op == "min") vop = VmOp::Min;
                else if (op == "max") vop = VmOp::Max;
                if (auto st = emit(node->id, vop, *dst, a->base_reg, b->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *dst};
            }

            case BlueprintNodeKind::Vec3Math: {
                auto a = eval_input(*node, "a", BlueprintPinType::Vec3);
                if (!a) return std::unexpected(a.error());
                const std::string_view op = node->op.empty() ? std::string_view("add") : std::string_view(node->op);
                const bool scalar_op = (op == "length" || op == "dot");
                if (scalar_op && out_pin != "scalar_out") {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Vec3Math scalar op '" + std::string(op) + "' requires output pin 'scalar_out'"));
                }
                if (!scalar_op && out_pin != "result") {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                        "Vec3Math vector op '" + std::string(op) + "' requires output pin 'result'"));
                }
                if (op == "length") {
                    auto dst = alloc_temp_float(1u);
                    if (!dst) return std::unexpected(dst.error());
                    if (auto st = emit(node->id, VmOp::Vec3Length, *dst, a->base_reg); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Float, *dst};
                }
                if (op == "normalize") {
                    auto dst = alloc_temp_float(3u);
                    if (!dst) return std::unexpected(dst.error());
                    if (auto st = emit(node->id, VmOp::Vec3Normalize, *dst, a->base_reg); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Vec3, *dst};
                }
                if (op == "scale") {
                    auto sc = eval_input(*node, "scalar", BlueprintPinType::Float, BlueprintValue::make_float(1.0f));
                    if (!sc) return std::unexpected(sc.error());
                    auto dst = alloc_temp_float(3u);
                    if (!dst) return std::unexpected(dst.error());
                    for (uint8_t k = 0; k < 3u; ++k) {
                        if (auto st = emit(node->id, VmOp::Mul, static_cast<uint8_t>(*dst + k),
                                           static_cast<uint8_t>(a->base_reg + k), sc->base_reg); !st) {
                            return std::unexpected(st.error());
                        }
                    }
                    return RegRef{BlueprintPinType::Vec3, *dst};
                }
                auto b = eval_input(*node, "b", BlueprintPinType::Vec3);
                if (!b) return std::unexpected(b.error());
                if (op == "dot") {
                    auto dst = alloc_temp_float(1u);
                    if (!dst) return std::unexpected(dst.error());
                    if (auto st = emit(node->id, VmOp::Vec3Dot, *dst, a->base_reg, b->base_reg); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Float, *dst};
                }
                if (op == "cross") {
                    auto dst = alloc_temp_float(3u);
                    if (!dst) return std::unexpected(dst.error());
                    if (auto st = emit(node->id, VmOp::Vec3Cross, *dst, a->base_reg, b->base_reg); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Vec3, *dst};
                }
                auto dst = alloc_temp_float(3u);
                if (!dst) return std::unexpected(dst.error());
                const VmOp vop = (op == "sub") ? VmOp::Sub : VmOp::Add;
                for (uint8_t k = 0; k < 3u; ++k) {
                    if (auto st = emit(node->id, vop, static_cast<uint8_t>(*dst + k),
                                       static_cast<uint8_t>(a->base_reg + k),
                                       static_cast<uint8_t>(b->base_reg + k)); !st) {
                        return std::unexpected(st.error());
                    }
                }
                return RegRef{BlueprintPinType::Vec3, *dst};
            }

            case BlueprintNodeKind::Compare: {
                auto a = eval_input(*node, "a", BlueprintPinType::Float);
                if (!a) return std::unexpected(a.error());
                auto b = eval_input(*node, "b", BlueprintPinType::Float);
                if (!b) return std::unexpected(b.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                const std::string_view op = node->op.empty() ? std::string_view("lt") : std::string_view(node->op);
                VmOp vop = VmOp::CmpLt;
                if (op == "eq") vop = VmOp::CmpEq;
                else if (op == "ne") vop = VmOp::CmpNe;
                else if (op == "le") vop = VmOp::CmpLe;
                else if (op == "gt") vop = VmOp::CmpGt;
                else if (op == "ge") vop = VmOp::CmpGe;
                if (auto st = emit(node->id, vop, *dst, a->base_reg, b->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Bool, *dst};
            }

            case BlueprintNodeKind::Logic: {
                auto a = eval_input(*node, "a", BlueprintPinType::Bool);
                if (!a) return std::unexpected(a.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                const std::string_view op = node->op.empty() ? std::string_view("and") : std::string_view(node->op);
                if (op == "not") {
                    if (auto st = emit(node->id, VmOp::LogicalNot, *dst, a->base_reg); !st) return std::unexpected(st.error());
                    return RegRef{BlueprintPinType::Bool, *dst};
                }
                auto b = eval_input(*node, "b", BlueprintPinType::Bool);
                if (!b) return std::unexpected(b.error());
                const VmOp vop = (op == "or") ? VmOp::LogicalOr : (op == "xor") ? VmOp::LogicalXor : VmOp::LogicalAnd;
                if (auto st = emit(node->id, vop, *dst, a->base_reg, b->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Bool, *dst};
            }

            case BlueprintNodeKind::Clamp: {
                auto val = eval_input(*node, "value", BlueprintPinType::Float);
                if (!val) return std::unexpected(val.error());
                auto mn = eval_input(*node, "min", BlueprintPinType::Float, BlueprintValue::make_float(0.0f));
                if (!mn) return std::unexpected(mn.error());
                auto mx = eval_input(*node, "max", BlueprintPinType::Float, BlueprintValue::make_float(1.0f));
                if (!mx) return std::unexpected(mx.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::Clamp, *dst, val->base_reg, mn->base_reg, mx->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *dst};
            }

            case BlueprintNodeKind::Lerp: {
                auto a = eval_input(*node, "a", BlueprintPinType::Float);
                if (!a) return std::unexpected(a.error());
                auto b = eval_input(*node, "b", BlueprintPinType::Float);
                if (!b) return std::unexpected(b.error());
                auto al = eval_input(*node, "alpha", BlueprintPinType::Float, BlueprintValue::make_float(0.5f));
                if (!al) return std::unexpected(al.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::Lerp, *dst, a->base_reg, b->base_reg, al->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *dst};
            }

            case BlueprintNodeKind::Distance: {
                auto a = eval_input(*node, "a", BlueprintPinType::Vec3);
                if (!a) return std::unexpected(a.error());
                auto b = eval_input(*node, "b", BlueprintPinType::Vec3);
                if (!b) return std::unexpected(b.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::Vec3Distance, *dst, a->base_reg, b->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *dst};
            }

            case BlueprintNodeKind::MakeVec3: {
                auto x = eval_input(*node, "x", BlueprintPinType::Float);
                if (!x) return std::unexpected(x.error());
                auto y = eval_input(*node, "y", BlueprintPinType::Float);
                if (!y) return std::unexpected(y.error());
                auto z = eval_input(*node, "z", BlueprintPinType::Float);
                if (!z) return std::unexpected(z.error());
                auto dst = alloc_temp_float(3u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::Move, *dst, x->base_reg); !st) return std::unexpected(st.error());
                if (auto st = emit(node->id, VmOp::Move, static_cast<uint8_t>(*dst + 1u), y->base_reg); !st) return std::unexpected(st.error());
                if (auto st = emit(node->id, VmOp::Move, static_cast<uint8_t>(*dst + 2u), z->base_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Vec3, *dst};
            }

            case BlueprintNodeKind::BreakVec3: {
                auto v = eval_input(*node, "vec", BlueprintPinType::Vec3);
                if (!v) return std::unexpected(v.error());
                const uint8_t off = (out_pin == "y") ? 1u : ((out_pin == "z") ? 2u : 0u);
                return RegRef{BlueprintPinType::Float, static_cast<uint8_t>(v->base_reg + off)};
            }

            case BlueprintNodeKind::GetPosition: {
                uint8_t ent_reg = kNoReg;
                if (find_data_input_link(node->id, "target") != nullptr || !node->str_param2.empty()) {
                    auto t = eval_input(*node, "target", BlueprintPinType::Entity);
                    if (!t) return std::unexpected(t.error());
                    ent_reg = t->base_reg;
                }
                auto dst = alloc_temp_float(3u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::LoadPosEnt, *dst, ent_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Vec3, *dst};
            }

            case BlueprintNodeKind::GetVelocity: {
                uint8_t ent_reg = kNoReg;
                if (find_data_input_link(node->id, "target") != nullptr || !node->str_param2.empty()) {
                    auto t = eval_input(*node, "target", BlueprintPinType::Entity);
                    if (!t) return std::unexpected(t.error());
                    ent_reg = t->base_reg;
                }
                auto dst = alloc_temp_float(3u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::LoadVelEnt, *dst, ent_reg); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Vec3, *dst};
            }

            case BlueprintNodeKind::GetActionPressed: {
                auto s = add_string(node->str_param);
                if (!s) return std::unexpected(s.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                const VmOp vop = node->bool_param ? VmOp::GetActionJustPressed : VmOp::GetActionPressed;
                if (auto st = emit(node->id, vop, *dst, 0, 0, *s); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Bool, *dst};
            }

            case BlueprintNodeKind::GetAxis: {
                auto s = add_string(node->str_param);
                if (!s) return std::unexpected(s.error());
                auto dst = alloc_temp_float(1u);
                if (!dst) return std::unexpected(dst.error());
                if (auto st = emit(node->id, VmOp::GetAxis, *dst, 0, 0, *s); !st) return std::unexpected(st.error());
                return RegRef{BlueprintPinType::Float, *dst};
            }

            case BlueprintNodeKind::Raycast: {
                auto cit = raycast_cache_.find(node->id);
                if (cit == raycast_cache_.end()) {
                    auto orig = eval_input(*node, "origin", BlueprintPinType::Vec3);
                    if (!orig) return std::unexpected(orig.error());
                    auto dir = eval_input(*node, "dir", BlueprintPinType::Vec3, BlueprintValue::make_vec3({0.0f, 0.0f, 1.0f}));
                    if (!dir) return std::unexpected(dir.error());
                    auto md = eval_input(*node, "max_dist", BlueprintPinType::Float, BlueprintValue::make_float(100.0f));
                    if (!md) return std::unexpected(md.error());
                    auto out_f = alloc_temp_float(8u); // hit, px, py, pz, nx, ny, nz, dist
                    if (!out_f) return std::unexpected(out_f.error());
                    auto out_e = alloc_temp_entity();
                    if (!out_e) return std::unexpected(out_e.error());
                    const uint32_t imm = static_cast<uint32_t>(md->base_reg) | (static_cast<uint32_t>(*out_e) << 8u);
                    if (auto st = emit(node->id, VmOp::Raycast, *out_f, orig->base_reg, dir->base_reg, imm); !st) {
                        return std::unexpected(st.error());
                    }
                    cit = raycast_cache_.emplace(node->id, RaycastCache{
                        *out_f,
                        static_cast<uint8_t>(*out_f + 1u),
                        static_cast<uint8_t>(*out_f + 4u),
                        static_cast<uint8_t>(*out_f + 7u),
                        *out_e
                    }).first;
                }
                if (out_pin == "hit")      return RegRef{BlueprintPinType::Bool, cit->second.hit_reg};
                if (out_pin == "point")    return RegRef{BlueprintPinType::Vec3, cit->second.px_reg};
                if (out_pin == "normal")   return RegRef{BlueprintPinType::Vec3, cit->second.nx_reg};
                if (out_pin == "distance") return RegRef{BlueprintPinType::Float, cit->second.dist_reg};
                return RegRef{BlueprintPinType::Entity, cit->second.ent_reg};
            }

            default:
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Node " + std::to_string(node->id) + " has no readable data output '" + std::string(out_pin) + "'"));
        }
    }

    Status emit_delay_tick(const DelaySlot& ds) {
        TempScope scope(*this);
        auto zero_r = alloc_temp_float(1u);
        auto cond_r = alloc_temp_float(1u);
        auto dt_r = alloc_temp_float(1u);
        if (!zero_r || !cond_r || !dt_r) return std::unexpected(make_error(ErrorCode::ValidationError, "Register overflow in Delay"));

        // if (timer < 0) skip
        if (auto st = emit_load_float(ds.node_id, *zero_r, 0.0f); !st) return st;
        if (auto st = emit(ds.node_id, VmOp::CmpGe, *cond_r, ds.timer_reg, *zero_r); !st) return st;
        const uint32_t jmp_inactive = current_pc();
        if (auto st = emit(ds.node_id, VmOp::JumpIfFalse, 0, *cond_r, 0, 0); !st) return st;

        // timer += dt; if (timer >= dur) { timer = -1; <completed chain> }
        if (auto st = emit(ds.node_id, VmOp::LoadDt, *dt_r); !st) return st;
        if (auto st = emit(ds.node_id, VmOp::Add, ds.timer_reg, ds.timer_reg, *dt_r); !st) return st;
        if (auto st = emit(ds.node_id, VmOp::CmpGe, *cond_r, ds.timer_reg, ds.dur_reg); !st) return st;
        const uint32_t jmp_not_done = current_pc();
        if (auto st = emit(ds.node_id, VmOp::JumpIfFalse, 0, *cond_r, 0, 0); !st) return st;

        if (auto st = emit_load_float(ds.node_id, ds.timer_reg, -1.0f); !st) return st;
        if (auto st = compile_exec_from(ds.node_id, "completed", 1u); !st) return st;

        const uint32_t end_pc = current_pc();
        prog_.code[jmp_inactive].imm = end_pc;
        prog_.code[jmp_not_done].imm = end_pc;
        return {};
    }

    Status compile_exec_from(uint32_t from_node, std::string_view from_pin, uint32_t depth) {
        if (depth > kMaxCompileDepth) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exec nesting limit exceeded"));
        }
        const auto links = find_exec_output_links(from_node, from_pin);
        for (const BlueprintLink* lk : links) {
            if (auto st = compile_exec_node(lk->to_node, lk->to_pin, depth + 1u); !st) {
                return st;
            }
        }
        return {};
    }

    Status compile_exec_node(uint32_t node_id, std::string_view in_pin, uint32_t depth) {
        if (depth > kMaxCompileDepth) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint exec depth limit exceeded"));
        }
        const BlueprintNode* node = graph_.find_node(node_id);
        if (!node) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing exec target node " + std::to_string(node_id)));
        }

        TempScope scope(*this);

        switch (node->kind) {
            case BlueprintNodeKind::Branch: {
                auto cond = eval_input(*node, "cond", BlueprintPinType::Bool);
                if (!cond) return std::unexpected(cond.error());
                const uint32_t jmp_false = current_pc();
                if (auto st = emit(node->id, VmOp::JumpIfFalse, 0, cond->base_reg, 0, 0); !st) return st;
                if (auto st = compile_exec_from(node->id, "true", depth + 1u); !st) return st;
                const uint32_t jmp_end = current_pc();
                if (auto st = emit(node->id, VmOp::Jump, 0, 0, 0, 0); !st) return st;
                prog_.code[jmp_false].imm = current_pc();
                if (auto st = compile_exec_from(node->id, "false", depth + 1u); !st) return st;
                prog_.code[jmp_end].imm = current_pc();
                return {};
            }

            case BlueprintNodeKind::Sequence: {
                if (auto st = emit(node->id, VmOp::Nop); !st) return st;
                if (auto st = compile_exec_from(node->id, "then_0", depth + 1u); !st) return st;
                if (auto st = compile_exec_from(node->id, "then_1", depth + 1u); !st) return st;
                if (auto st = compile_exec_from(node->id, "then_2", depth + 1u); !st) return st;
                return {};
            }

            case BlueprintNodeKind::ForLoop: {
                auto first = eval_input(*node, "first", BlueprintPinType::Int, BlueprintValue::make_int(0));
                if (!first) return std::unexpected(first.error());
                auto last = eval_input(*node, "last", BlueprintPinType::Int, BlueprintValue::make_int(0));
                if (!last) return std::unexpected(last.error());
                const uint8_t idx_reg = for_index_reg_.at(node->id);
                auto step_reg = alloc_temp_float(1u);
                auto max_step_reg = alloc_temp_float(1u);
                auto one_reg = alloc_temp_float(1u);
                auto cond_a = alloc_temp_float(1u);
                auto cond_b = alloc_temp_float(1u);
                if (!step_reg || !max_step_reg || !one_reg || !cond_a || !cond_b) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Register overflow in ForLoop"));
                }

                const uint32_t max_steps = static_cast<uint32_t>(
                    std::clamp<int32_t>(node->int_param > 0 ? node->int_param : 256, 1, static_cast<int32_t>(kMaxForLoopSteps)));

                if (auto st = emit(node->id, VmOp::Floor, idx_reg, first->base_reg); !st) return st;
                if (auto st = emit_load_float(node->id, *step_reg, 0.0f); !st) return st;
                if (auto st = emit_load_float(node->id, *max_step_reg, static_cast<float>(max_steps)); !st) return st;
                if (auto st = emit_load_float(node->id, *one_reg, 1.0f); !st) return st;

                const uint32_t loop_head = current_pc();
                if (auto st = emit(node->id, VmOp::CmpLe, *cond_a, idx_reg, last->base_reg); !st) return st;
                if (auto st = emit(node->id, VmOp::CmpLt, *cond_b, *step_reg, *max_step_reg); !st) return st;
                if (auto st = emit(node->id, VmOp::LogicalAnd, *cond_a, *cond_a, *cond_b); !st) return st;
                const uint32_t jmp_done = current_pc();
                if (auto st = emit(node->id, VmOp::JumpIfFalse, 0, *cond_a, 0, 0); !st) return st;

                if (auto st = compile_exec_from(node->id, "body", depth + 1u); !st) return st;

                if (auto st = emit(node->id, VmOp::Add, idx_reg, idx_reg, *one_reg); !st) return st;
                if (auto st = emit(node->id, VmOp::Add, *step_reg, *step_reg, *one_reg); !st) return st;
                if (auto st = emit(node->id, VmOp::Jump, 0, 0, 0, loop_head); !st) return st;

                prog_.code[jmp_done].imm = current_pc();
                return compile_exec_from(node->id, "completed", depth + 1u);
            }

            case BlueprintNodeKind::Delay: {
                const DelaySlot& ds = delay_map_.at(node->id);
                auto dur = eval_input(*node, "duration", BlueprintPinType::Float,
                                      BlueprintValue::make_float(node->float_param > 0.0f ? node->float_param : 1.0f));
                if (!dur) return std::unexpected(dur.error());
                auto zero_r = alloc_temp_float(1u);
                auto cond_r = alloc_temp_float(1u);
                if (!zero_r || !cond_r) return std::unexpected(make_error(ErrorCode::ValidationError, "Register overflow in Delay"));
                // Arm timer only if currently inactive (timer < 0)
                if (auto st = emit_load_float(node->id, *zero_r, 0.0f); !st) return st;
                if (auto st = emit(node->id, VmOp::CmpLt, *cond_r, ds.timer_reg, *zero_r); !st) return st;
                const uint32_t jmp_armed = current_pc();
                if (auto st = emit(node->id, VmOp::JumpIfFalse, 0, *cond_r, 0, 0); !st) return st;
                if (auto st = emit(node->id, VmOp::Move, ds.dur_reg, dur->base_reg); !st) return st;
                if (auto st = emit_load_float(node->id, ds.timer_reg, 0.0f); !st) return st;
                prog_.code[jmp_armed].imm = current_pc();
                return {};
            }

            case BlueprintNodeKind::DoOnce: {
                const uint8_t flag_reg = do_once_reg_.at(node->id);
                if (in_pin == "reset") {
                    return emit_load_float(node->id, flag_reg, 0.0f);
                }
                auto zero_r = alloc_temp_float(1u);
                auto cond_r = alloc_temp_float(1u);
                if (!zero_r || !cond_r) return std::unexpected(make_error(ErrorCode::ValidationError, "Register overflow in DoOnce"));
                if (auto st = emit_load_float(node->id, *zero_r, 0.0f); !st) return st;
                if (auto st = emit(node->id, VmOp::CmpEq, *cond_r, flag_reg, *zero_r); !st) return st;
                const uint32_t jmp_skip = current_pc();
                if (auto st = emit(node->id, VmOp::JumpIfFalse, 0, *cond_r, 0, 0); !st) return st;
                if (auto st = emit_load_float(node->id, flag_reg, 1.0f); !st) return st;
                if (auto st = compile_exec_from(node->id, "completed", depth + 1u); !st) return st;
                prog_.code[jmp_skip].imm = current_pc();
                return {};
            }

            case BlueprintNodeKind::Gate: {
                const uint8_t open_reg = gate_reg_.at(node->id);
                if (in_pin == "open") {
                    return emit_load_float(node->id, open_reg, 1.0f);
                }
                if (in_pin == "close") {
                    return emit_load_float(node->id, open_reg, 0.0f);
                }
                if (in_pin == "toggle") {
                    return emit(node->id, VmOp::LogicalNot, open_reg, open_reg);
                }
                const uint32_t jmp_closed = current_pc();
                if (auto st = emit(node->id, VmOp::JumpIfFalse, 0, open_reg, 0, 0); !st) return st;
                if (auto st = compile_exec_from(node->id, "exit", depth + 1u); !st) return st;
                prog_.code[jmp_closed].imm = current_pc();
                return {};
            }

            case BlueprintNodeKind::SetVar: {
                const VarSlot& vs = vars_.at(node->str_param);
                auto val = eval_input(*node, "value", vs.type);
                if (!val) return std::unexpected(val.error());
                switch (vs.type) {
                    case BlueprintPinType::Bool:
                    case BlueprintPinType::Int:
                    case BlueprintPinType::Float:
                        if (auto st = emit(node->id, VmOp::Move, vs.reg_idx, val->base_reg); !st) return st;
                        break;
                    case BlueprintPinType::Vec3:
                        for (uint8_t k = 0; k < 3u; ++k) {
                            if (auto st = emit(node->id, VmOp::Move, static_cast<uint8_t>(vs.reg_idx + k),
                                               static_cast<uint8_t>(val->base_reg + k)); !st) return st;
                        }
                        break;
                    case BlueprintPinType::String:
                        if (auto st = emit(node->id, VmOp::MoveString, vs.reg_idx, val->base_reg); !st) return st;
                        break;
                    case BlueprintPinType::Entity:
                        if (auto st = emit(node->id, VmOp::MoveEntity, vs.reg_idx, val->base_reg); !st) return st;
                        break;
                    case BlueprintPinType::Exec:
                        break;
                }
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::SetPosition:
            case BlueprintNodeKind::AddPosition:
            case BlueprintNodeKind::SetVelocity:
            case BlueprintNodeKind::ApplyImpulse: {
                const char* vec_pin = (node->kind == BlueprintNodeKind::SetPosition) ? "pos" :
                                      (node->kind == BlueprintNodeKind::AddPosition) ? "delta" :
                                      (node->kind == BlueprintNodeKind::SetVelocity) ? "vel" : "impulse";
                auto v = eval_input(*node, vec_pin, BlueprintPinType::Vec3);
                if (!v) return std::unexpected(v.error());
                uint32_t ent_reg = kNoReg;
                if (find_data_input_link(node->id, "target") != nullptr || !node->str_param2.empty()) {
                    auto t = eval_input(*node, "target", BlueprintPinType::Entity);
                    if (!t) return std::unexpected(t.error());
                    ent_reg = t->base_reg;
                }
                const VmOp vop = (node->kind == BlueprintNodeKind::SetPosition) ? VmOp::SetPosEnt :
                                 (node->kind == BlueprintNodeKind::AddPosition) ? VmOp::AddPosEnt :
                                 (node->kind == BlueprintNodeKind::SetVelocity) ? VmOp::SetVelEnt :
                                 VmOp::ApplyImpulseEnt;
                if (auto st = emit(node->id, vop, v->base_reg,
                                   static_cast<uint8_t>(v->base_reg + 1u),
                                   static_cast<uint8_t>(v->base_reg + 2u), ent_reg); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::PlaySound: {
                auto vol = eval_input(*node, "volume", BlueprintPinType::Float, BlueprintValue::make_float(1.0f));
                if (!vol) return std::unexpected(vol.error());
                auto pitch = eval_input(*node, "pitch", BlueprintPinType::Float, BlueprintValue::make_float(1.0f));
                if (!pitch) return std::unexpected(pitch.error());
                auto s = add_string(node->str_param);
                if (!s) return std::unexpected(s.error());
                if (auto st = emit(node->id, VmOp::PlaySound, 0, vol->base_reg, pitch->base_reg, *s); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::TriggerParticleBurst: {
                const int32_t default_count = (node->int_param > 0) ? node->int_param : 24;
                auto cnt = eval_input(*node, "count", BlueprintPinType::Int, BlueprintValue::make_int(default_count));
                if (!cnt) return std::unexpected(cnt.error());
                uint8_t ent_reg = kNoReg;
                if (find_data_input_link(node->id, "target") != nullptr) {
                    auto t = eval_input(*node, "target", BlueprintPinType::Entity);
                    if (!t) return std::unexpected(t.error());
                    ent_reg = t->base_reg;
                }
                auto ts = add_string(node->str_param.empty() ? node->str_param2 : node->str_param);
                if (!ts) return std::unexpected(ts.error());
                if (auto st = emit(node->id, VmOp::TriggerParticleBurst, 0, ent_reg, cnt->base_reg, *ts); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::SetAnimParam: {
                uint8_t ent_reg = kNoReg;
                if (find_data_input_link(node->id, "target") != nullptr) {
                    auto t = eval_input(*node, "target", BlueprintPinType::Entity);
                    if (!t) return std::unexpected(t.error());
                    ent_reg = t->base_reg;
                }
                uint8_t ptype = 0u; // 0=float, 1=bool, 2=int, 3=trigger
                if (node->str_param2 == "bool") ptype = 1u;
                else if (node->str_param2 == "int") ptype = 2u;
                else if (node->str_param2 == "trigger") ptype = 3u;
                auto val = (ptype == 1u)
                               ? eval_input(*node, "flag", BlueprintPinType::Bool, BlueprintValue::make_bool(node->bool_param))
                               : eval_input(*node, "value", BlueprintPinType::Float, BlueprintValue::make_float(node->float_param));
                if (!val) return std::unexpected(val.error());
                auto ps = add_string(node->str_param);
                if (!ps) return std::unexpected(ps.error());
                if (auto st = emit(node->id, VmOp::SetAnimParam, ptype, ent_reg, val->base_reg, *ps); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::EmitEvent: {
                auto val = eval_input(*node, "value", BlueprintPinType::Float, BlueprintValue::make_float(node->float_param));
                if (!val) return std::unexpected(val.error());
                uint8_t pl_reg = kNoReg;
                if (find_data_input_link(node->id, "payload") != nullptr || node->find_input_default("payload") != nullptr) {
                    auto pl = eval_input(*node, "payload", BlueprintPinType::String);
                    if (!pl) return std::unexpected(pl.error());
                    pl_reg = pl->base_reg;
                }
                auto es = add_string(node->str_param);
                if (!es) return std::unexpected(es.error());
                if (auto st = emit(node->id, VmOp::EmitEvent, 0, val->base_reg, pl_reg, *es); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::SpawnPrefab: {
                auto pos = eval_input(*node, "pos", BlueprintPinType::Vec3);
                if (!pos) return std::unexpected(pos.error());
                auto us = add_string(node->str_param);
                if (!us) return std::unexpected(us.error());
                const uint8_t dst_ent = spawn_out_ent_reg_.at(node->id);
                if (auto st = emit(node->id, VmOp::SpawnPrefab, dst_ent, pos->base_reg, 0, *us); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            case BlueprintNodeKind::Log: {
                uint8_t val_reg = kNoReg;
                if (find_data_input_link(node->id, "value") != nullptr || node->find_input_default("value") != nullptr) {
                    auto val = eval_input(*node, "value", BlueprintPinType::Float);
                    if (!val) return std::unexpected(val.error());
                    val_reg = val->base_reg;
                }
                uint8_t txt_reg = kNoReg;
                if (find_data_input_link(node->id, "text") != nullptr || node->find_input_default("text") != nullptr) {
                    auto txt = eval_input(*node, "text", BlueprintPinType::String);
                    if (!txt) return std::unexpected(txt.error());
                    txt_reg = txt->base_reg;
                }
                auto ms = add_string(node->str_param.empty() ? "Blueprint Log" : node->str_param);
                if (!ms) return std::unexpected(ms.error());
                if (auto st = emit(node->id, VmOp::LogFormatted, 0, val_reg, txt_reg, *ms); !st) return st;
                return compile_exec_from(node->id, "exec", depth + 1u);
            }

            default:
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Node " + std::to_string(node->id) + " is not an executable Blueprint node"));
        }
    }

    const BlueprintGraph& graph_;
    ScriptProgram prog_{};

    uint32_t next_persistent_float_ = 0;
    uint32_t next_persistent_ent_ = 0;
    uint32_t next_persistent_str_ = 0;
    uint32_t temp_float_top_ = 0;
    uint32_t temp_ent_top_ = 0;
    uint32_t temp_str_top_ = 0;
    uint32_t peak_float_reg_ = 0;

    std::unordered_map<std::string, VarSlot> vars_;
    std::vector<DelaySlot> delays_;
    std::unordered_map<uint32_t, DelaySlot> delay_map_;
    std::unordered_map<uint32_t, uint8_t> do_once_reg_;
    std::unordered_map<uint32_t, uint8_t> gate_reg_;
    std::unordered_map<uint32_t, uint8_t> for_index_reg_;
    std::unordered_map<uint32_t, uint8_t> spawn_out_ent_reg_;
    std::unordered_map<uint32_t, RaycastCache> raycast_cache_;
};

} // namespace

Result<ScriptProgram> compile_blueprint(const BlueprintGraph& graph) {
    BlueprintCompilerImpl impl(graph);
    return impl.compile();
}

Result<ScriptProgram> compile_blueprint_source(std::string_view source) {
    auto g = parse_blueprint_source(source);
    if (!g) return std::unexpected(g.error());
    return compile_blueprint(*g);
}

Result<ScriptProgram> compile_blueprint_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Blueprint file not found: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return compile_blueprint_source(ss.str());
}

} // namespace stratum::scripting
