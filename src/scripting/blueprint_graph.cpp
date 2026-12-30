#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::scripting {

// --- BlueprintNode / BlueprintGraph Helpers ---

const BlueprintValue* BlueprintNode::find_input_default(std::string_view pin) const noexcept {
    for (const auto& [k, v] : input_defaults) {
        if (k == pin) {
            return &v;
        }
    }
    return nullptr;
}

void BlueprintNode::set_input_default(std::string pin, BlueprintValue val) {
    for (auto& [k, v] : input_defaults) {
        if (k == pin) {
            v = std::move(val);
            return;
        }
    }
    input_defaults.emplace_back(std::move(pin), std::move(val));
}

const BlueprintNode* BlueprintGraph::find_node(uint32_t id) const noexcept {
    for (const BlueprintNode& n : nodes) {
        if (n.id == id) {
            return &n;
        }
    }
    return nullptr;
}

BlueprintNode* BlueprintGraph::find_node(uint32_t id) noexcept {
    for (BlueprintNode& n : nodes) {
        if (n.id == id) {
            return &n;
        }
    }
    return nullptr;
}

const BlueprintVariable* BlueprintGraph::find_variable(std::string_view var_name) const noexcept {
    for (const BlueprintVariable& v : variables) {
        if (v.name == var_name) {
            return &v;
        }
    }
    return nullptr;
}

BlueprintVariable* BlueprintGraph::find_variable(std::string_view var_name) noexcept {
    for (BlueprintVariable& v : variables) {
        if (v.name == var_name) {
            return &v;
        }
    }
    return nullptr;
}

// --- Pin & Node Metadata ---

std::string_view blueprint_pin_type_name(BlueprintPinType type) noexcept {
    switch (type) {
        case BlueprintPinType::Exec:   return "Exec";
        case BlueprintPinType::Bool:   return "Bool";
        case BlueprintPinType::Int:    return "Int";
        case BlueprintPinType::Float:  return "Float";
        case BlueprintPinType::Vec3:   return "Vec3";
        case BlueprintPinType::String: return "String";
        case BlueprintPinType::Entity: return "Entity";
    }
    return "Float";
}

bool parse_blueprint_pin_type(std::string_view text, BlueprintPinType& out) noexcept {
    if (text == "Exec" || text == "exec")     { out = BlueprintPinType::Exec;   return true; }
    if (text == "Bool" || text == "bool")     { out = BlueprintPinType::Bool;   return true; }
    if (text == "Int" || text == "int")       { out = BlueprintPinType::Int;    return true; }
    if (text == "Float" || text == "float")   { out = BlueprintPinType::Float;  return true; }
    if (text == "Vec3" || text == "vec3")     { out = BlueprintPinType::Vec3;   return true; }
    if (text == "String" || text == "string") { out = BlueprintPinType::String; return true; }
    if (text == "Entity" || text == "entity") { out = BlueprintPinType::Entity; return true; }
    return false;
}

std::string_view blueprint_node_kind_name(BlueprintNodeKind kind) noexcept {
    switch (kind) {
        case BlueprintNodeKind::OnInit:               return "OnInit";
        case BlueprintNodeKind::OnUpdate:             return "OnUpdate";
        case BlueprintNodeKind::OnAction:             return "OnAction";
        case BlueprintNodeKind::OnTriggerEnter:       return "OnTriggerEnter";
        case BlueprintNodeKind::OnCollision:          return "OnCollision";
        case BlueprintNodeKind::OnCustomEvent:        return "OnCustomEvent";
        case BlueprintNodeKind::Branch:               return "Branch";
        case BlueprintNodeKind::Sequence:             return "Sequence";
        case BlueprintNodeKind::ForLoop:              return "ForLoop";
        case BlueprintNodeKind::Delay:                return "Delay";
        case BlueprintNodeKind::DoOnce:               return "DoOnce";
        case BlueprintNodeKind::Gate:                 return "Gate";
        case BlueprintNodeKind::ConstBool:            return "ConstBool";
        case BlueprintNodeKind::ConstInt:             return "ConstInt";
        case BlueprintNodeKind::ConstFloat:           return "ConstFloat";
        case BlueprintNodeKind::ConstVec3:            return "ConstVec3";
        case BlueprintNodeKind::ConstString:          return "ConstString";
        case BlueprintNodeKind::FloatMath:            return "FloatMath";
        case BlueprintNodeKind::Vec3Math:             return "Vec3Math";
        case BlueprintNodeKind::Compare:              return "Compare";
        case BlueprintNodeKind::Logic:                return "Logic";
        case BlueprintNodeKind::Clamp:                return "Clamp";
        case BlueprintNodeKind::Lerp:                 return "Lerp";
        case BlueprintNodeKind::Distance:             return "Distance";
        case BlueprintNodeKind::MakeVec3:             return "MakeVec3";
        case BlueprintNodeKind::BreakVec3:            return "BreakVec3";
        case BlueprintNodeKind::GetVar:               return "GetVar";
        case BlueprintNodeKind::SetVar:               return "SetVar";
        case BlueprintNodeKind::GetPosition:          return "GetPosition";
        case BlueprintNodeKind::SetPosition:          return "SetPosition";
        case BlueprintNodeKind::AddPosition:          return "AddPosition";
        case BlueprintNodeKind::GetVelocity:          return "GetVelocity";
        case BlueprintNodeKind::SetVelocity:          return "SetVelocity";
        case BlueprintNodeKind::ApplyImpulse:         return "ApplyImpulse";
        case BlueprintNodeKind::GetActionPressed:     return "GetActionPressed";
        case BlueprintNodeKind::GetAxis:              return "GetAxis";
        case BlueprintNodeKind::Raycast:              return "Raycast";
        case BlueprintNodeKind::PlaySound:            return "PlaySound";
        case BlueprintNodeKind::TriggerParticleBurst: return "TriggerParticleBurst";
        case BlueprintNodeKind::SetAnimParam:         return "SetAnimParam";
        case BlueprintNodeKind::EmitEvent:            return "EmitEvent";
        case BlueprintNodeKind::SpawnPrefab:          return "SpawnPrefab";
        case BlueprintNodeKind::Log:                  return "Log";
    }
    return "OnUpdate";
}

bool parse_blueprint_node_kind(std::string_view text, BlueprintNodeKind& out) noexcept {
    constexpr BlueprintNodeKind kAll[] = {
        BlueprintNodeKind::OnInit, BlueprintNodeKind::OnUpdate, BlueprintNodeKind::OnAction,
        BlueprintNodeKind::OnTriggerEnter, BlueprintNodeKind::OnCollision, BlueprintNodeKind::OnCustomEvent,
        BlueprintNodeKind::Branch, BlueprintNodeKind::Sequence, BlueprintNodeKind::ForLoop,
        BlueprintNodeKind::Delay, BlueprintNodeKind::DoOnce, BlueprintNodeKind::Gate,
        BlueprintNodeKind::ConstBool, BlueprintNodeKind::ConstInt, BlueprintNodeKind::ConstFloat,
        BlueprintNodeKind::ConstVec3, BlueprintNodeKind::ConstString,
        BlueprintNodeKind::FloatMath, BlueprintNodeKind::Vec3Math, BlueprintNodeKind::Compare,
        BlueprintNodeKind::Logic, BlueprintNodeKind::Clamp, BlueprintNodeKind::Lerp,
        BlueprintNodeKind::Distance, BlueprintNodeKind::MakeVec3, BlueprintNodeKind::BreakVec3,
        BlueprintNodeKind::GetVar, BlueprintNodeKind::SetVar,
        BlueprintNodeKind::GetPosition, BlueprintNodeKind::SetPosition, BlueprintNodeKind::AddPosition,
        BlueprintNodeKind::GetVelocity, BlueprintNodeKind::SetVelocity, BlueprintNodeKind::ApplyImpulse,
        BlueprintNodeKind::GetActionPressed, BlueprintNodeKind::GetAxis, BlueprintNodeKind::Raycast,
        BlueprintNodeKind::PlaySound, BlueprintNodeKind::TriggerParticleBurst, BlueprintNodeKind::SetAnimParam,
        BlueprintNodeKind::EmitEvent, BlueprintNodeKind::SpawnPrefab, BlueprintNodeKind::Log
    };
    for (BlueprintNodeKind k : kAll) {
        if (blueprint_node_kind_name(k) == text) {
            out = k;
            return true;
        }
    }
    return false;
}

bool is_blueprint_event_node(BlueprintNodeKind kind) noexcept {
    switch (kind) {
        case BlueprintNodeKind::OnInit:
        case BlueprintNodeKind::OnUpdate:
        case BlueprintNodeKind::OnAction:
        case BlueprintNodeKind::OnTriggerEnter:
        case BlueprintNodeKind::OnCollision:
        case BlueprintNodeKind::OnCustomEvent:
            return true;
        default:
            return false;
    }
}

bool is_blueprint_pure_node(BlueprintNodeKind kind) noexcept {
    switch (kind) {
        case BlueprintNodeKind::ConstBool:
        case BlueprintNodeKind::ConstInt:
        case BlueprintNodeKind::ConstFloat:
        case BlueprintNodeKind::ConstVec3:
        case BlueprintNodeKind::ConstString:
        case BlueprintNodeKind::FloatMath:
        case BlueprintNodeKind::Vec3Math:
        case BlueprintNodeKind::Compare:
        case BlueprintNodeKind::Logic:
        case BlueprintNodeKind::Clamp:
        case BlueprintNodeKind::Lerp:
        case BlueprintNodeKind::Distance:
        case BlueprintNodeKind::MakeVec3:
        case BlueprintNodeKind::BreakVec3:
        case BlueprintNodeKind::GetVar:
        case BlueprintNodeKind::GetPosition:
        case BlueprintNodeKind::GetVelocity:
        case BlueprintNodeKind::GetActionPressed:
        case BlueprintNodeKind::GetAxis:
        case BlueprintNodeKind::Raycast:
            return true;
        default:
            return false;
    }
}

std::vector<BlueprintPinDesc> describe_blueprint_node_pins(
    const BlueprintGraph& graph,
    const BlueprintNode& node) {
    using PT = BlueprintPinType;
    std::vector<BlueprintPinDesc> pins;
    auto in = [&](const char* n, PT t) { pins.push_back(BlueprintPinDesc{n, t, false}); };
    auto out = [&](const char* n, PT t) { pins.push_back(BlueprintPinDesc{n, t, true}); };

    switch (node.kind) {
        case BlueprintNodeKind::OnInit:
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::OnUpdate:
            out("exec", PT::Exec);
            out("dt", PT::Float);
            break;
        case BlueprintNodeKind::OnAction:
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::OnTriggerEnter:
            out("exec", PT::Exec);
            out("other", PT::Entity);
            break;
        case BlueprintNodeKind::OnCollision:
            out("exec", PT::Exec);
            out("other", PT::Entity);
            out("impulse", PT::Float);
            break;
        case BlueprintNodeKind::OnCustomEvent:
            out("exec", PT::Exec);
            out("value", PT::Float);
            out("payload", PT::String);
            break;

        case BlueprintNodeKind::Branch:
            in("exec", PT::Exec);
            in("cond", PT::Bool);
            out("true", PT::Exec);
            out("false", PT::Exec);
            break;
        case BlueprintNodeKind::Sequence:
            in("exec", PT::Exec);
            out("then_0", PT::Exec);
            out("then_1", PT::Exec);
            out("then_2", PT::Exec);
            break;
        case BlueprintNodeKind::ForLoop:
            in("exec", PT::Exec);
            in("first", PT::Int);
            in("last", PT::Int);
            out("body", PT::Exec);
            out("index", PT::Int);
            out("completed", PT::Exec);
            break;
        case BlueprintNodeKind::Delay:
            in("exec", PT::Exec);
            in("duration", PT::Float);
            out("completed", PT::Exec);
            break;
        case BlueprintNodeKind::DoOnce:
            in("exec", PT::Exec);
            in("reset", PT::Exec);
            out("completed", PT::Exec);
            break;
        case BlueprintNodeKind::Gate:
            in("enter", PT::Exec);
            in("open", PT::Exec);
            in("close", PT::Exec);
            in("toggle", PT::Exec);
            out("exit", PT::Exec);
            break;

        case BlueprintNodeKind::ConstBool:   out("value", PT::Bool);   break;
        case BlueprintNodeKind::ConstInt:    out("value", PT::Int);    break;
        case BlueprintNodeKind::ConstFloat:  out("value", PT::Float);  break;
        case BlueprintNodeKind::ConstVec3:   out("value", PT::Vec3);   break;
        case BlueprintNodeKind::ConstString: out("value", PT::String); break;

        case BlueprintNodeKind::FloatMath:
            in("a", PT::Float);
            in("b", PT::Float);
            out("result", PT::Float);
            break;
        case BlueprintNodeKind::Vec3Math:
            in("a", PT::Vec3);
            if (node.op == "scale") {
                in("scalar", PT::Float);
                out("result", PT::Vec3);
            } else if (node.op == "length") {
                out("scalar_out", PT::Float);
            } else if (node.op == "normalize") {
                out("result", PT::Vec3);
            } else if (node.op == "dot") {
                in("b", PT::Vec3);
                out("scalar_out", PT::Float);
            } else {
                in("b", PT::Vec3);
                out("result", PT::Vec3);
            }
            break;
        case BlueprintNodeKind::Compare:
            in("a", PT::Float);
            in("b", PT::Float);
            out("result", PT::Bool);
            break;
        case BlueprintNodeKind::Logic:
            in("a", PT::Bool);
            in("b", PT::Bool);
            out("result", PT::Bool);
            break;
        case BlueprintNodeKind::Clamp:
            in("value", PT::Float);
            in("min", PT::Float);
            in("max", PT::Float);
            out("result", PT::Float);
            break;
        case BlueprintNodeKind::Lerp:
            in("a", PT::Float);
            in("b", PT::Float);
            in("alpha", PT::Float);
            out("result", PT::Float);
            break;
        case BlueprintNodeKind::Distance:
            in("a", PT::Vec3);
            in("b", PT::Vec3);
            out("dist", PT::Float);
            break;
        case BlueprintNodeKind::MakeVec3:
            in("x", PT::Float);
            in("y", PT::Float);
            in("z", PT::Float);
            out("vec", PT::Vec3);
            break;
        case BlueprintNodeKind::BreakVec3:
            in("vec", PT::Vec3);
            out("x", PT::Float);
            out("y", PT::Float);
            out("z", PT::Float);
            break;

        case BlueprintNodeKind::GetVar: {
            PT vt = PT::Float;
            if (const BlueprintVariable* v = graph.find_variable(node.str_param)) {
                vt = v->type;
            }
            out("value", vt);
            break;
        }
        case BlueprintNodeKind::SetVar: {
            PT vt = PT::Float;
            if (const BlueprintVariable* v = graph.find_variable(node.str_param)) {
                vt = v->type;
            }
            in("exec", PT::Exec);
            in("value", vt);
            out("exec", PT::Exec);
            out("value", vt);
            break;
        }

        case BlueprintNodeKind::GetPosition:
            in("target", PT::Entity);
            out("pos", PT::Vec3);
            break;
        case BlueprintNodeKind::SetPosition:
            in("exec", PT::Exec);
            in("target", PT::Entity);
            in("pos", PT::Vec3);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::AddPosition:
            in("exec", PT::Exec);
            in("target", PT::Entity);
            in("delta", PT::Vec3);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::GetVelocity:
            in("target", PT::Entity);
            out("vel", PT::Vec3);
            break;
        case BlueprintNodeKind::SetVelocity:
            in("exec", PT::Exec);
            in("target", PT::Entity);
            in("vel", PT::Vec3);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::ApplyImpulse:
            in("exec", PT::Exec);
            in("target", PT::Entity);
            in("impulse", PT::Vec3);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::GetActionPressed:
            out("pressed", PT::Bool);
            break;
        case BlueprintNodeKind::GetAxis:
            out("value", PT::Float);
            break;
        case BlueprintNodeKind::Raycast:
            in("origin", PT::Vec3);
            in("dir", PT::Vec3);
            in("max_dist", PT::Float);
            out("hit", PT::Bool);
            out("point", PT::Vec3);
            out("normal", PT::Vec3);
            out("distance", PT::Float);
            out("entity", PT::Entity);
            break;
        case BlueprintNodeKind::PlaySound:
            in("exec", PT::Exec);
            in("volume", PT::Float);
            in("pitch", PT::Float);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::TriggerParticleBurst:
            in("exec", PT::Exec);
            in("target", PT::Entity);
            in("count", PT::Int);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::SetAnimParam:
            in("exec", PT::Exec);
            in("target", PT::Entity);
            in("value", PT::Float);
            in("flag", PT::Bool);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::EmitEvent:
            in("exec", PT::Exec);
            in("value", PT::Float);
            in("payload", PT::String);
            out("exec", PT::Exec);
            break;
        case BlueprintNodeKind::SpawnPrefab:
            in("exec", PT::Exec);
            in("pos", PT::Vec3);
            out("exec", PT::Exec);
            out("spawned", PT::Entity);
            break;
        case BlueprintNodeKind::Log:
            in("exec", PT::Exec);
            in("value", PT::Float);
            in("text", PT::String);
            out("exec", PT::Exec);
            break;
    }
    return pins;
}

bool find_blueprint_pin(const BlueprintGraph& graph,
                        uint32_t node_id,
                        std::string_view pin_name,
                        bool is_output,
                        BlueprintPinDesc& out_pin) {
    const BlueprintNode* node = graph.find_node(node_id);
    if (!node) {
        return false;
    }
    const auto pins = describe_blueprint_node_pins(graph, *node);
    for (const BlueprintPinDesc& p : pins) {
        if (p.is_output == is_output && p.name == pin_name) {
            out_pin = p;
            return true;
        }
    }
    return false;
}

// --- Validation & Data-Cycle Detection ---

bool would_create_blueprint_data_cycle(const BlueprintGraph& graph,
                                       uint32_t from_node,
                                       uint32_t to_node) {
    if (from_node == to_node) {
        return true;
    }
    // Check if `from_node` is reachable starting from `to_node` along existing data edges.
    std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
    for (const BlueprintLink& lk : graph.links) {
        if (!lk.is_exec) {
            adj[lk.from_node].push_back(lk.to_node);
        }
    }
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> stack;
    stack.push_back(to_node);
    while (!stack.empty()) {
        const uint32_t cur = stack.back();
        stack.pop_back();
        if (cur == from_node) {
            return true;
        }
        if (!visited.insert(cur).second) {
            continue;
        }
        if (auto it = adj.find(cur); it != adj.end()) {
            for (uint32_t nxt : it->second) {
                stack.push_back(nxt);
            }
        }
    }
    return false;
}

Status validate_blueprint_graph(const BlueprintGraph& graph) {
    if (graph.name.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint name cannot be empty"));
    }

    std::unordered_set<std::string> var_names;
    for (const BlueprintVariable& v : graph.variables) {
        if (v.name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint variable name cannot be empty"));
        }
        if (v.type == BlueprintPinType::Exec) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Blueprint variable '" + v.name + "' cannot have Exec type"));
        }
        if (!var_names.insert(v.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Duplicate Blueprint variable: " + v.name));
        }
    }

    std::unordered_set<uint32_t> node_ids;
    for (const BlueprintNode& n : graph.nodes) {
        if (n.id == 0u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Blueprint node id must be > 0"));
        }
        if (!node_ids.insert(n.id).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Duplicate Blueprint node id: " + std::to_string(n.id)));
        }
        if (n.kind == BlueprintNodeKind::GetVar || n.kind == BlueprintNodeKind::SetVar) {
            if (!var_names.contains(n.str_param)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Node " + std::to_string(n.id) + " references unknown Blueprint variable '" + n.str_param + "'"));
            }
        }
    }

    std::unordered_set<std::string> bound_data_inputs;
    std::unordered_map<uint32_t, std::vector<uint32_t>> data_adj;

    for (const BlueprintLink& lk : graph.links) {
        BlueprintPinDesc from_p{};
        if (!find_blueprint_pin(graph, lk.from_node, lk.from_pin, true, from_p)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Unknown output pin " + std::to_string(lk.from_node) + "." + lk.from_pin));
        }
        BlueprintPinDesc to_p{};
        if (!find_blueprint_pin(graph, lk.to_node, lk.to_pin, false, to_p)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Unknown input pin " + std::to_string(lk.to_node) + "." + lk.to_pin));
        }

        const bool from_exec = (from_p.type == BlueprintPinType::Exec);
        const bool to_exec = (to_p.type == BlueprintPinType::Exec);
        if (from_exec != to_exec) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Cannot link Exec pin with Data pin (" +
                std::to_string(lk.from_node) + "." + lk.from_pin + " -> " +
                std::to_string(lk.to_node) + "." + lk.to_pin + ")"));
        }
        if (lk.is_exec != from_exec) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Link exec/data flag mismatch on " +
                std::to_string(lk.from_node) + "." + lk.from_pin));
        }
        if (from_p.type != to_p.type) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                "Type mismatch linking " + std::string(blueprint_pin_type_name(from_p.type)) +
                " to " + std::string(blueprint_pin_type_name(to_p.type)) + " (" +
                std::to_string(lk.from_node) + "." + lk.from_pin + " -> " +
                std::to_string(lk.to_node) + "." + lk.to_pin + ")"));
        }

        if (!lk.is_exec) {
            if (lk.from_node == lk.to_node) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Self-referential data cycle on node " + std::to_string(lk.from_node)));
            }
            const std::string key = std::to_string(lk.to_node) + ":" + lk.to_pin;
            if (!bound_data_inputs.insert(key).second) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Multiple data links connected to input pin " +
                    std::to_string(lk.to_node) + "." + lk.to_pin));
            }
            data_adj[lk.from_node].push_back(lk.to_node);
        }
    }

    // 3-color DFS cycle detection over the data dependency subgraph (0=unvisited, 1=visiting, 2=done)
    std::unordered_map<uint32_t, uint8_t> color;
    for (const BlueprintNode& n : graph.nodes) {
        if (color[n.id] != 0u) {
            continue;
        }
        struct Frame {
            uint32_t id = 0;
            size_t next_idx = 0;
        };
        std::vector<Frame> stack;
        stack.push_back(Frame{n.id, 0});
        color[n.id] = 1u;

        while (!stack.empty()) {
            Frame& top = stack.back();
            auto it = data_adj.find(top.id);
            if (it == data_adj.end() || top.next_idx >= it->second.size()) {
                color[top.id] = 2u;
                stack.pop_back();
                continue;
            }
            const uint32_t nxt = it->second[top.next_idx++];
            const uint8_t c = color[nxt];
            if (c == 1u) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Data dependency cycle detected involving node " + std::to_string(nxt)));
            }
            if (c == 0u) {
                color[nxt] = 1u;
                stack.push_back(Frame{nxt, 0});
            }
        }
    }

    return {};
}

// --- JSON Serialization (Lossless) ---

namespace {

scene::JsonValue value_to_json(const BlueprintValue& v) {
    scene::JsonValue obj = scene::JsonValue::make_object();
    obj.set("type", std::string(blueprint_pin_type_name(v.type)));
    switch (v.type) {
        case BlueprintPinType::Bool:
            obj.set("value", v.bool_val);
            break;
        case BlueprintPinType::Int:
            obj.set("value", static_cast<int64_t>(v.int_val));
            break;
        case BlueprintPinType::Float:
            obj.set("value", static_cast<double>(v.float_val));
            break;
        case BlueprintPinType::Vec3: {
            scene::JsonValue arr = scene::JsonValue::make_array();
            arr.push_back(static_cast<double>(v.vec3_val.x));
            arr.push_back(static_cast<double>(v.vec3_val.y));
            arr.push_back(static_cast<double>(v.vec3_val.z));
            obj.set("value", std::move(arr));
            break;
        }
        case BlueprintPinType::String:
            obj.set("value", v.string_val);
            break;
        case BlueprintPinType::Entity:
            obj.set("value", static_cast<uint64_t>(v.entity_val));
            break;
        case BlueprintPinType::Exec:
            obj.set("value", nullptr);
            break;
    }
    return obj;
}

Result<BlueprintValue> value_from_json(const scene::JsonValue& j) {
    if (!j.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "BlueprintValue JSON must be object"));
    }
    const auto* tj = j.find("type");
    if (!tj || !tj->is_string()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "BlueprintValue missing 'type'"));
    }
    BlueprintPinType pt = BlueprintPinType::Float;
    if (!parse_blueprint_pin_type(tj->string_val, pt)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unknown BlueprintPinType: " + tj->string_val));
    }
    BlueprintValue out{};
    out.type = pt;
    const auto* vj = j.find("value");
    if (!vj) {
        return out;
    }
    switch (pt) {
        case BlueprintPinType::Bool:
            out.bool_val = vj->is_bool() ? vj->bool_val : (vj->is_number() && vj->number_val != 0.0);
            break;
        case BlueprintPinType::Int:
            out.int_val = vj->is_number() ? static_cast<int32_t>(std::llround(vj->number_val)) : 0;
            break;
        case BlueprintPinType::Float:
            out.float_val = vj->is_number() ? static_cast<float>(vj->number_val) : 0.0f;
            break;
        case BlueprintPinType::Vec3:
            if (vj->is_array() && vj->array_val.size() == 3u) {
                out.vec3_val = Float3{
                    static_cast<float>(vj->array_val[0].number_val),
                    static_cast<float>(vj->array_val[1].number_val),
                    static_cast<float>(vj->array_val[2].number_val)
                };
            }
            break;
        case BlueprintPinType::String:
            if (vj->is_string()) out.string_val = vj->string_val;
            break;
        case BlueprintPinType::Entity:
            if (vj->is_number()) out.entity_val = static_cast<uint64_t>(std::max(0.0, vj->number_val));
            break;
        case BlueprintPinType::Exec:
            break;
    }
    return out;
}

std::string escape_stbp_string(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 4);
    out.push_back('"');
    for (char c : sv) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

std::string format_float_clean(float v) {
    if (!std::isfinite(v)) return "0";
    if (v == 0.0f) return "0";
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(v));
    return std::string(buf);
}

std::string format_value_dsl(const BlueprintValue& v) {
    switch (v.type) {
        case BlueprintPinType::Bool:
            return std::string("Bool(") + (v.bool_val ? "true" : "false") + ")";
        case BlueprintPinType::Int:
            return "Int(" + std::to_string(v.int_val) + ")";
        case BlueprintPinType::Float:
            return "Float(" + format_float_clean(v.float_val) + ")";
        case BlueprintPinType::Vec3:
            return "Vec3(" + format_float_clean(v.vec3_val.x) + ", " +
                   format_float_clean(v.vec3_val.y) + ", " +
                   format_float_clean(v.vec3_val.z) + ")";
        case BlueprintPinType::String:
            return "String(" + escape_stbp_string(v.string_val) + ")";
        case BlueprintPinType::Entity:
            return "Entity(" + std::to_string(v.entity_val) + ")";
        case BlueprintPinType::Exec:
            return "Exec()";
    }
    return "Float(0)";
}

// --- `.stbp` Text DSL Lexer / Parser ---

enum class BpTokKind : uint8_t {
    Eof = 0,
    Ident,
    Number,
    String,
    LBrace,
    RBrace,
    LParen,
    RParen,
    Comma,
    Dot,
    Equals,
    At,
    Arrow
};

struct BpTok {
    BpTokKind kind = BpTokKind::Eof;
    std::string text;
    double number = 0.0;
    uint32_t line = 1;
};

Result<std::vector<BpTok>> lex_stbp(std::string_view src) {
    std::vector<BpTok> toks;
    size_t pos = 0;
    uint32_t line = 1;

    while (pos < src.size()) {
        const char c = src[pos];
        if (c == ' ' || c == '\t' || c == '\r') {
            ++pos;
            continue;
        }
        if (c == '\n') {
            ++pos;
            ++line;
            continue;
        }
        if (c == '#' || (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/')) {
            while (pos < src.size() && src[pos] != '\n') ++pos;
            continue;
        }
        if (c == '"') {
            ++pos;
            std::string val;
            bool closed = false;
            while (pos < src.size()) {
                const char ch = src[pos++];
                if (ch == '"') {
                    closed = true;
                    break;
                }
                if (ch == '\\' && pos < src.size()) {
                    const char esc = src[pos++];
                    switch (esc) {
                        case 'n':  val.push_back('\n'); break;
                        case 't':  val.push_back('\t'); break;
                        case '"':  val.push_back('"');  break;
                        case '\\': val.push_back('\\'); break;
                        default:   val.push_back(esc);  break;
                    }
                } else {
                    if (ch == '\n') ++line;
                    val.push_back(ch);
                }
            }
            if (!closed) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Unterminated string literal in .stbp on line " + std::to_string(line)));
            }
            toks.push_back(BpTok{BpTokKind::String, std::move(val), 0.0, line});
            continue;
        }
        if (c == '-' && pos + 1 < src.size() && src[pos + 1] == '>') {
            toks.push_back(BpTok{BpTokKind::Arrow, "->", 0.0, line});
            pos += 2;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '-' && pos + 1 < src.size() &&
             (std::isdigit(static_cast<unsigned char>(src[pos + 1])) || src[pos + 1] == '.'))) {
            const size_t start = pos;
            size_t end = pos;
            if (src[end] == '-') ++end;
            while (end < src.size() && std::isdigit(static_cast<unsigned char>(src[end]))) ++end;
            // Only consume '.' as decimal point when followed by a digit (never consume '.' in `1.exec`!)
            if (end + 1 < src.size() && src[end] == '.' &&
                std::isdigit(static_cast<unsigned char>(src[end + 1]))) {
                ++end;
                while (end < src.size() && std::isdigit(static_cast<unsigned char>(src[end]))) ++end;
            }
            if (end < src.size() && (src[end] == 'e' || src[end] == 'E')) {
                size_t exp_end = end + 1;
                if (exp_end < src.size() && (src[exp_end] == '+' || src[exp_end] == '-')) ++exp_end;
                if (exp_end < src.size() && std::isdigit(static_cast<unsigned char>(src[exp_end]))) {
                    while (exp_end < src.size() && std::isdigit(static_cast<unsigned char>(src[exp_end]))) ++exp_end;
                    end = exp_end;
                }
            }
            double v = 0.0;
            const auto fc = stratum::core::from_chars_fp(src.data() + start, src.data() + end, v);
            if (fc.ec != std::errc{} || fc.ptr != src.data() + end || !std::isfinite(v)) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Invalid number in .stbp on line " + std::to_string(line)));
            }
            pos = end;
            toks.push_back(BpTok{BpTokKind::Number, std::string(src.substr(start, end - start)), v, line});
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            const size_t start = pos;
            while (pos < src.size() && (std::isalnum(static_cast<unsigned char>(src[pos])) || src[pos] == '_')) {
                ++pos;
            }
            toks.push_back(BpTok{BpTokKind::Ident, std::string(src.substr(start, pos - start)), 0.0, line});
            continue;
        }
        switch (c) {
            case '{': toks.push_back(BpTok{BpTokKind::LBrace, "{", 0.0, line}); ++pos; break;
            case '}': toks.push_back(BpTok{BpTokKind::RBrace, "}", 0.0, line}); ++pos; break;
            case '(': toks.push_back(BpTok{BpTokKind::LParen, "(", 0.0, line}); ++pos; break;
            case ')': toks.push_back(BpTok{BpTokKind::RParen, ")", 0.0, line}); ++pos; break;
            case ',': toks.push_back(BpTok{BpTokKind::Comma,  ",", 0.0, line}); ++pos; break;
            case '.': toks.push_back(BpTok{BpTokKind::Dot,    ".", 0.0, line}); ++pos; break;
            case '=': toks.push_back(BpTok{BpTokKind::Equals, "=", 0.0, line}); ++pos; break;
            case '@': toks.push_back(BpTok{BpTokKind::At,     "@", 0.0, line}); ++pos; break;
            default:
                return std::unexpected(make_error(ErrorCode::ParseError,
                    std::string("Unexpected character '") + c + "' in .stbp on line " + std::to_string(line)));
        }
    }
    toks.push_back(BpTok{BpTokKind::Eof, "", 0.0, line});
    return toks;
}

class StbpParser {
public:
    explicit StbpParser(const std::vector<BpTok>& toks) : toks_(toks) {}

    Result<BlueprintGraph> parse() {
        BlueprintGraph g{};
        if (!expect_ident("blueprint")) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected 'blueprint' header"));
        }
        auto name_tok = expect_kind(BpTokKind::String, "blueprint name string");
        if (!name_tok) return std::unexpected(name_tok.error());
        g.name = name_tok->text;

        if (peek().kind == BpTokKind::Ident && peek().text == "version") {
            advance();
            auto vtok = expect_kind(BpTokKind::Number, "blueprint version number");
            if (!vtok) return std::unexpected(vtok.error());
            g.version = static_cast<uint32_t>(std::max(1.0, vtok->number));
        }

        if (auto st = expect_kind(BpTokKind::LBrace, "'{'"); !st) return std::unexpected(st.error());

        while (peek().kind != BpTokKind::RBrace && peek().kind != BpTokKind::Eof) {
            if (peek().kind != BpTokKind::Ident) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Expected declaration (var/node/exec/data) on line " + std::to_string(peek().line)));
            }
            const std::string kw = advance().text;
            if (kw == "version") {
                auto vtok = expect_kind(BpTokKind::Number, "blueprint version number");
                if (!vtok) return std::unexpected(vtok.error());
                g.version = static_cast<uint32_t>(std::max(1.0, vtok->number));
            } else if (kw == "var") {
                auto vres = parse_var();
                if (!vres) return std::unexpected(vres.error());
                g.variables.push_back(std::move(*vres));
            } else if (kw == "node") {
                auto nres = parse_node();
                if (!nres) return std::unexpected(nres.error());
                g.nodes.push_back(std::move(*nres));
            } else if (kw == "exec" || kw == "data") {
                auto lres = parse_link(kw == "exec");
                if (!lres) return std::unexpected(lres.error());
                g.links.push_back(std::move(*lres));
            } else {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Unknown Blueprint declaration '" + kw + "' on line " + std::to_string(peek().line)));
            }
        }

        if (auto st = expect_kind(BpTokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        return g;
    }

private:
    const BpTok& peek() const noexcept { return toks_[idx_]; }
    const BpTok& advance() noexcept {
        const BpTok& t = toks_[idx_];
        if (idx_ + 1 < toks_.size()) ++idx_;
        return t;
    }

    bool expect_ident(std::string_view expected) noexcept {
        if (peek().kind == BpTokKind::Ident && peek().text == expected) {
            advance();
            return true;
        }
        return false;
    }

    Result<BpTok> expect_kind(BpTokKind k, const char* desc) {
        if (peek().kind != k) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                std::string("Expected ") + desc + " on line " + std::to_string(peek().line)));
        }
        return advance();
    }

    Result<Float3> parse_vec3_tuple() {
        if (auto st = expect_kind(BpTokKind::LParen, "'('"); !st) return std::unexpected(st.error());
        auto x = expect_kind(BpTokKind::Number, "vec3.x");
        if (!x) return std::unexpected(x.error());
        if (auto st = expect_kind(BpTokKind::Comma, "','"); !st) return std::unexpected(st.error());
        auto y = expect_kind(BpTokKind::Number, "vec3.y");
        if (!y) return std::unexpected(y.error());
        if (auto st = expect_kind(BpTokKind::Comma, "','"); !st) return std::unexpected(st.error());
        auto z = expect_kind(BpTokKind::Number, "vec3.z");
        if (!z) return std::unexpected(z.error());
        if (auto st = expect_kind(BpTokKind::RParen, "')'"); !st) return std::unexpected(st.error());
        return Float3{static_cast<float>(x->number), static_cast<float>(y->number), static_cast<float>(z->number)};
    }

    Result<BlueprintValue> parse_typed_value(BlueprintPinType expected_type) {
        BlueprintValue bv{};
        bv.type = expected_type;
        switch (expected_type) {
            case BlueprintPinType::Bool: {
                auto t = expect_kind(BpTokKind::Ident, "bool literal");
                if (!t) return std::unexpected(t.error());
                if (t->text == "true") bv.bool_val = true;
                else if (t->text == "false") bv.bool_val = false;
                else return std::unexpected(make_error(ErrorCode::ParseError, "Invalid bool literal: " + t->text));
                return bv;
            }
            case BlueprintPinType::Int: {
                auto t = expect_kind(BpTokKind::Number, "int literal");
                if (!t) return std::unexpected(t.error());
                bv.int_val = static_cast<int32_t>(std::llround(t->number));
                return bv;
            }
            case BlueprintPinType::Float: {
                auto t = expect_kind(BpTokKind::Number, "float literal");
                if (!t) return std::unexpected(t.error());
                bv.float_val = static_cast<float>(t->number);
                return bv;
            }
            case BlueprintPinType::Vec3: {
                auto v = parse_vec3_tuple();
                if (!v) return std::unexpected(v.error());
                bv.vec3_val = *v;
                return bv;
            }
            case BlueprintPinType::String: {
                auto t = expect_kind(BpTokKind::String, "string literal");
                if (!t) return std::unexpected(t.error());
                bv.string_val = t->text;
                return bv;
            }
            case BlueprintPinType::Entity: {
                auto t = expect_kind(BpTokKind::Number, "entity id literal");
                if (!t) return std::unexpected(t.error());
                bv.entity_val = static_cast<uint64_t>(std::max(0.0, t->number));
                return bv;
            }
            case BlueprintPinType::Exec:
                return bv;
        }
        return bv;
    }

    Result<BlueprintValue> parse_tagged_value() {
        auto type_tok = expect_kind(BpTokKind::Ident, "value type tag");
        if (!type_tok) return std::unexpected(type_tok.error());
        BlueprintPinType pt = BlueprintPinType::Float;
        if (!parse_blueprint_pin_type(type_tok->text, pt)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unknown value type: " + type_tok->text));
        }
        if (pt == BlueprintPinType::Vec3) {
            auto v = parse_vec3_tuple();
            if (!v) return std::unexpected(v.error());
            return BlueprintValue::make_vec3(*v);
        }
        if (auto st = expect_kind(BpTokKind::LParen, "'('"); !st) return std::unexpected(st.error());
        auto val = parse_typed_value(pt);
        if (!val) return std::unexpected(val.error());
        if (auto st = expect_kind(BpTokKind::RParen, "')'"); !st) return std::unexpected(st.error());
        return val;
    }

    Result<BlueprintVariable> parse_var() {
        auto ttok = expect_kind(BpTokKind::Ident, "variable type");
        if (!ttok) return std::unexpected(ttok.error());
        BlueprintVariable var{};
        if (!parse_blueprint_pin_type(ttok->text, var.type)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unknown variable type: " + ttok->text));
        }
        auto ntok = expect_kind(BpTokKind::Ident, "variable name");
        if (!ntok) return std::unexpected(ntok.error());
        var.name = ntok->text;
        var.default_value.type = var.type;

        if (peek().kind == BpTokKind::Equals) {
            advance();
            auto vres = parse_typed_value(var.type);
            if (!vres) return std::unexpected(vres.error());
            var.default_value = std::move(*vres);
        }
        return var;
    }

    Result<BlueprintNode> parse_node() {
        auto id_tok = expect_kind(BpTokKind::Number, "node id");
        if (!id_tok) return std::unexpected(id_tok.error());
        auto kind_tok = expect_kind(BpTokKind::Ident, "node kind");
        if (!kind_tok) return std::unexpected(kind_tok.error());

        BlueprintNode node{};
        node.id = static_cast<uint32_t>(std::max(0.0, id_tok->number));
        if (!parse_blueprint_node_kind(kind_tok->text, node.kind)) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Unknown BlueprintNodeKind '" + kind_tok->text + "' on line " + std::to_string(kind_tok->line)));
        }

        if (peek().kind == BpTokKind::At) {
            advance();
            if (auto st = expect_kind(BpTokKind::LParen, "'('"); !st) return std::unexpected(st.error());
            auto px = expect_kind(BpTokKind::Number, "pos.x");
            if (!px) return std::unexpected(px.error());
            if (auto st = expect_kind(BpTokKind::Comma, "','"); !st) return std::unexpected(st.error());
            auto py = expect_kind(BpTokKind::Number, "pos.y");
            if (!py) return std::unexpected(py.error());
            if (auto st = expect_kind(BpTokKind::RParen, "')'"); !st) return std::unexpected(st.error());
            node.pos = Float2{static_cast<float>(px->number), static_cast<float>(py->number)};
        }

        if (peek().kind == BpTokKind::LBrace) {
            advance();
            while (peek().kind != BpTokKind::RBrace && peek().kind != BpTokKind::Eof) {
                auto prop = expect_kind(BpTokKind::Ident, "node property");
                if (!prop) return std::unexpected(prop.error());
                if (prop->text == "title") {
                    auto s = expect_kind(BpTokKind::String, "title string");
                    if (!s) return std::unexpected(s.error());
                    node.title = s->text;
                } else if (prop->text == "op") {
                    auto s = expect_kind(BpTokKind::String, "op string");
                    if (!s) return std::unexpected(s.error());
                    node.op = s->text;
                } else if (prop->text == "str") {
                    auto s = expect_kind(BpTokKind::String, "str param");
                    if (!s) return std::unexpected(s.error());
                    node.str_param = s->text;
                } else if (prop->text == "str2") {
                    auto s = expect_kind(BpTokKind::String, "str2 param");
                    if (!s) return std::unexpected(s.error());
                    node.str_param2 = s->text;
                } else if (prop->text == "bool") {
                    auto b = expect_kind(BpTokKind::Ident, "bool param");
                    if (!b) return std::unexpected(b.error());
                    node.bool_param = (b->text == "true");
                } else if (prop->text == "int") {
                    auto iv = expect_kind(BpTokKind::Number, "int param");
                    if (!iv) return std::unexpected(iv.error());
                    node.int_param = static_cast<int32_t>(std::llround(iv->number));
                } else if (prop->text == "float") {
                    auto fv = expect_kind(BpTokKind::Number, "float param");
                    if (!fv) return std::unexpected(fv.error());
                    node.float_param = static_cast<float>(fv->number);
                } else if (prop->text == "vec3") {
                    auto v3 = parse_vec3_tuple();
                    if (!v3) return std::unexpected(v3.error());
                    node.vec3_param = *v3;
                } else if (prop->text == "in") {
                    auto pin = expect_kind(BpTokKind::Ident, "input pin name");
                    if (!pin) return std::unexpected(pin.error());
                    if (auto st = expect_kind(BpTokKind::Equals, "'='"); !st) return std::unexpected(st.error());
                    auto val = parse_tagged_value();
                    if (!val) return std::unexpected(val.error());
                    node.set_input_default(pin->text, std::move(*val));
                } else {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Unknown node property '" + prop->text + "' on line " + std::to_string(prop->line)));
                }
            }
            if (auto st = expect_kind(BpTokKind::RBrace, "'}'"); !st) return std::unexpected(st.error());
        }
        return node;
    }

    Result<BlueprintLink> parse_link(bool is_exec) {
        auto fn = expect_kind(BpTokKind::Number, "source node id");
        if (!fn) return std::unexpected(fn.error());
        if (auto st = expect_kind(BpTokKind::Dot, "'.'"); !st) return std::unexpected(st.error());
        auto fp = expect_kind(BpTokKind::Ident, "source pin name");
        if (!fp) return std::unexpected(fp.error());
        if (auto st = expect_kind(BpTokKind::Arrow, "'->'"); !st) return std::unexpected(st.error());
        auto tn = expect_kind(BpTokKind::Number, "target node id");
        if (!tn) return std::unexpected(tn.error());
        if (auto st = expect_kind(BpTokKind::Dot, "'.'"); !st) return std::unexpected(st.error());
        auto tp = expect_kind(BpTokKind::Ident, "target pin name");
        if (!tp) return std::unexpected(tp.error());

        BlueprintLink lk{};
        lk.from_node = static_cast<uint32_t>(std::max(0.0, fn->number));
        lk.from_pin = fp->text;
        lk.to_node = static_cast<uint32_t>(std::max(0.0, tn->number));
        lk.to_pin = tp->text;
        lk.is_exec = is_exec;
        return lk;
    }

    const std::vector<BpTok>& toks_;
    size_t idx_ = 0;
};

} // namespace

bool is_blueprint_source(std::string_view src) noexcept {
    size_t i = 0;
    while (i < src.size()) {
        while (i < src.size() && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) {
            ++i;
        }
        if (i < src.size() && src[i] == '#') {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '/') {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        break;
    }
    if (i >= src.size()) {
        return false;
    }
    const std::string_view rest = src.substr(i);
    if (rest.starts_with("blueprint ") || rest.starts_with("blueprint\t") || rest.starts_with("blueprint\"")) {
        return true;
    }
    if (rest.front() == '{') {
        if (rest.find("\"format\"") != std::string_view::npos &&
            rest.find("\"stbp\"") != std::string_view::npos) {
            return true;
        }
        if (rest.find("\"nodes\"") != std::string_view::npos &&
            rest.find("\"links\"") != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

Result<BlueprintGraph> parse_stbp(std::string_view src) {
    auto toks = lex_stbp(src);
    if (!toks) return std::unexpected(toks.error());
    StbpParser parser(*toks);
    return parser.parse();
}

std::string format_stbp(const BlueprintGraph& graph) {
    std::ostringstream oss;
    oss << "blueprint " << escape_stbp_string(graph.name)
        << " version " << graph.version << " {\n";

    for (const BlueprintVariable& v : graph.variables) {
        oss << "    var " << blueprint_pin_type_name(v.type) << " " << v.name << " = ";
        switch (v.type) {
            case BlueprintPinType::Bool:   oss << (v.default_value.bool_val ? "true" : "false"); break;
            case BlueprintPinType::Int:    oss << v.default_value.int_val; break;
            case BlueprintPinType::Float:  oss << format_float_clean(v.default_value.float_val); break;
            case BlueprintPinType::Vec3:
                oss << "(" << format_float_clean(v.default_value.vec3_val.x) << ", "
                    << format_float_clean(v.default_value.vec3_val.y) << ", "
                    << format_float_clean(v.default_value.vec3_val.z) << ")";
                break;
            case BlueprintPinType::String: oss << escape_stbp_string(v.default_value.string_val); break;
            case BlueprintPinType::Entity: oss << v.default_value.entity_val; break;
            case BlueprintPinType::Exec:   oss << "0"; break;
        }
        oss << "\n";
    }
    if (!graph.variables.empty()) oss << "\n";

    for (const BlueprintNode& n : graph.nodes) {
        oss << "    node " << n.id << " " << blueprint_node_kind_name(n.kind)
            << " @ (" << format_float_clean(n.pos.x) << ", " << format_float_clean(n.pos.y) << ") {\n";
        if (!n.title.empty())       oss << "        title " << escape_stbp_string(n.title) << "\n";
        if (!n.op.empty())          oss << "        op " << escape_stbp_string(n.op) << "\n";
        if (!n.str_param.empty())   oss << "        str " << escape_stbp_string(n.str_param) << "\n";
        if (!n.str_param2.empty())  oss << "        str2 " << escape_stbp_string(n.str_param2) << "\n";
        if (n.bool_param)           oss << "        bool true\n";
        if (n.int_param != 0)       oss << "        int " << n.int_param << "\n";
        if (n.float_param != 0.0f)  oss << "        float " << format_float_clean(n.float_param) << "\n";
        if (n.vec3_param.x != 0.0f || n.vec3_param.y != 0.0f || n.vec3_param.z != 0.0f) {
            oss << "        vec3 (" << format_float_clean(n.vec3_param.x) << ", "
                << format_float_clean(n.vec3_param.y) << ", "
                << format_float_clean(n.vec3_param.z) << ")\n";
        }
        for (const auto& [pin, val] : n.input_defaults) {
            oss << "        in " << pin << " = " << format_value_dsl(val) << "\n";
        }
        oss << "    }\n";
    }
    if (!graph.links.empty()) oss << "\n";

    for (const BlueprintLink& lk : graph.links) {
        oss << "    " << (lk.is_exec ? "exec " : "data ")
            << lk.from_node << "." << lk.from_pin
            << " -> " << lk.to_node << "." << lk.to_pin << "\n";
    }
    oss << "}\n";
    return oss.str();
}

Result<BlueprintGraph> load_stbp(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Blueprint file not found: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parse_blueprint_source(ss.str());
}

Status save_stbp(const std::filesystem::path& path, const BlueprintGraph& graph) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_stbp"));
    }
    std::error_code ec;
    if (std::filesystem::exists(path, ec) && !ec) {
        if (std::filesystem::is_directory(path, ec) && !ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Target Blueprint path is a directory: " + path.string()));
        }
        const auto perms = std::filesystem::status(path, ec).permissions();
        if (!ec && (perms & (std::filesystem::perms::owner_write |
                             std::filesystem::perms::group_write |
                             std::filesystem::perms::others_write)) == std::filesystem::perms::none) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Target Blueprint file is read-only: " + path.string()));
        }
    }
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to prepare directory for Blueprint file '" + path.string() + "': " + ec.message()));
        }
    }

    const std::string text = format_stbp(graph);

    static std::atomic<uint64_t> s_stbp_tmp_seq{0u};
    const uint64_t seq = s_stbp_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path tmp_path = path;
    tmp_path += ".tmp." + std::to_string(core::os_pid()) + "." + std::to_string(seq);

    struct StbpTempGuard {
        std::filesystem::path tmp;
        bool armed = true;
        ~StbpTempGuard() noexcept {
            if (armed && !tmp.empty()) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp, rm_ec);
            }
        }
    } tmp_guard{tmp_path, true};

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to open temp Blueprint file: " + tmp_path.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed while writing temp Blueprint file: " + tmp_path.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, path); !st) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Atomic replace failed for Blueprint file '" + path.string() + "': " + st.error().message));
    }
    tmp_guard.armed = false;
    return {};
}

scene::JsonValue blueprint_to_json(const BlueprintGraph& graph) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("format", "stbp");
    root.set("name", graph.name);
    root.set("version", graph.version);

    scene::JsonValue vars = scene::JsonValue::make_array();
    for (const BlueprintVariable& v : graph.variables) {
        scene::JsonValue vj = scene::JsonValue::make_object();
        vj.set("name", v.name);
        vj.set("type", std::string(blueprint_pin_type_name(v.type)));
        vj.set("default", value_to_json(v.default_value));
        vars.push_back(std::move(vj));
    }
    root.set("variables", std::move(vars));

    scene::JsonValue nodes = scene::JsonValue::make_array();
    for (const BlueprintNode& n : graph.nodes) {
        scene::JsonValue nj = scene::JsonValue::make_object();
        nj.set("id", n.id);
        nj.set("kind", std::string(blueprint_node_kind_name(n.kind)));
        if (!n.title.empty()) nj.set("title", n.title);
        scene::JsonValue pos = scene::JsonValue::make_array();
        pos.push_back(static_cast<double>(n.pos.x));
        pos.push_back(static_cast<double>(n.pos.y));
        nj.set("pos", std::move(pos));
        if (!n.op.empty()) nj.set("op", n.op);
        if (!n.str_param.empty()) nj.set("str", n.str_param);
        if (!n.str_param2.empty()) nj.set("str2", n.str_param2);
        if (n.bool_param) nj.set("bool", n.bool_param);
        if (n.int_param != 0) nj.set("int", static_cast<int64_t>(n.int_param));
        if (n.float_param != 0.0f) nj.set("float", static_cast<double>(n.float_param));
        if (n.vec3_param.x != 0.0f || n.vec3_param.y != 0.0f || n.vec3_param.z != 0.0f) {
            scene::JsonValue v3 = scene::JsonValue::make_array();
            v3.push_back(static_cast<double>(n.vec3_param.x));
            v3.push_back(static_cast<double>(n.vec3_param.y));
            v3.push_back(static_cast<double>(n.vec3_param.z));
            nj.set("vec3", std::move(v3));
        }
        if (!n.input_defaults.empty()) {
            scene::JsonValue defs = scene::JsonValue::make_object();
            for (const auto& [pin, val] : n.input_defaults) {
                defs.set(pin, value_to_json(val));
            }
            nj.set("inputs", std::move(defs));
        }
        nodes.push_back(std::move(nj));
    }
    root.set("nodes", std::move(nodes));

    scene::JsonValue links = scene::JsonValue::make_array();
    for (const BlueprintLink& lk : graph.links) {
        scene::JsonValue lj = scene::JsonValue::make_object();
        lj.set("from_node", lk.from_node);
        lj.set("from_pin", lk.from_pin);
        lj.set("to_node", lk.to_node);
        lj.set("to_pin", lk.to_pin);
        lj.set("is_exec", lk.is_exec);
        links.push_back(std::move(lj));
    }
    root.set("links", std::move(links));
    return root;
}

Result<BlueprintGraph> blueprint_from_json(const scene::JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Blueprint JSON must be an object"));
    }
    BlueprintGraph g{};
    if (const auto* nj = json.find("name"); nj && nj->is_string()) {
        g.name = nj->string_val;
    }
    if (const auto* vj = json.find("version"); vj && vj->is_number()) {
        g.version = static_cast<uint32_t>(std::max(1.0, vj->number_val));
    }
    if (const auto* vars = json.find("variables"); vars && vars->is_array()) {
        for (const scene::JsonValue& vj : vars->array_val) {
            if (!vj.is_object()) continue;
            BlueprintVariable v{};
            if (const auto* n = vj.find("name"); n && n->is_string()) v.name = n->string_val;
            if (const auto* t = vj.find("type"); t && t->is_string()) {
                if (!parse_blueprint_pin_type(t->string_val, v.type)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unknown variable type: " + t->string_val));
                }
            }
            v.default_value.type = v.type;
            if (const auto* d = vj.find("default"); d && d->is_object()) {
                auto dres = value_from_json(*d);
                if (!dres) return std::unexpected(dres.error());
                v.default_value = std::move(*dres);
            }
            g.variables.push_back(std::move(v));
        }
    }
    if (const auto* nodes = json.find("nodes"); nodes && nodes->is_array()) {
        for (const scene::JsonValue& nj : nodes->array_val) {
            if (!nj.is_object()) continue;
            BlueprintNode n{};
            if (const auto* idj = nj.find("id"); idj && idj->is_number()) {
                n.id = static_cast<uint32_t>(std::max(0.0, idj->number_val));
            }
            if (const auto* kj = nj.find("kind"); kj && kj->is_string()) {
                if (!parse_blueprint_node_kind(kj->string_val, n.kind)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unknown node kind: " + kj->string_val));
                }
            }
            if (const auto* tj = nj.find("title"); tj && tj->is_string()) n.title = tj->string_val;
            if (const auto* pj = nj.find("pos"); pj && pj->is_array() && pj->array_val.size() >= 2u) {
                n.pos = Float2{static_cast<float>(pj->array_val[0].number_val),
                               static_cast<float>(pj->array_val[1].number_val)};
            }
            if (const auto* o = nj.find("op"); o && o->is_string()) n.op = o->string_val;
            if (const auto* s = nj.find("str"); s && s->is_string()) n.str_param = s->string_val;
            if (const auto* s2 = nj.find("str2"); s2 && s2->is_string()) n.str_param2 = s2->string_val;
            if (const auto* b = nj.find("bool"); b && b->is_bool()) n.bool_param = b->bool_val;
            if (const auto* iv = nj.find("int"); iv && iv->is_number()) n.int_param = static_cast<int32_t>(std::llround(iv->number_val));
            if (const auto* fv = nj.find("float"); fv && fv->is_number()) n.float_param = static_cast<float>(fv->number_val);
            if (const auto* v3 = nj.find("vec3"); v3 && v3->is_array() && v3->array_val.size() == 3u) {
                n.vec3_param = Float3{static_cast<float>(v3->array_val[0].number_val),
                                      static_cast<float>(v3->array_val[1].number_val),
                                      static_cast<float>(v3->array_val[2].number_val)};
            }
            if (const auto* ins = nj.find("inputs"); ins && ins->is_object()) {
                for (const auto& [pin, valj] : ins->object_val) {
                    auto vres = value_from_json(valj);
                    if (!vres) return std::unexpected(vres.error());
                    n.set_input_default(pin, std::move(*vres));
                }
            }
            g.nodes.push_back(std::move(n));
        }
    }
    if (const auto* links = json.find("links"); links && links->is_array()) {
        for (const scene::JsonValue& lj : links->array_val) {
            if (!lj.is_object()) continue;
            BlueprintLink lk{};
            if (const auto* fn = lj.find("from_node"); fn && fn->is_number()) lk.from_node = static_cast<uint32_t>(fn->number_val);
            if (const auto* fp = lj.find("from_pin"); fp && fp->is_string()) lk.from_pin = fp->string_val;
            if (const auto* tn = lj.find("to_node"); tn && tn->is_number()) lk.to_node = static_cast<uint32_t>(tn->number_val);
            if (const auto* tp = lj.find("to_pin"); tp && tp->is_string()) lk.to_pin = tp->string_val;
            if (const auto* ie = lj.find("is_exec"); ie && ie->is_bool()) lk.is_exec = ie->bool_val;
            g.links.push_back(std::move(lk));
        }
    }
    return g;
}

Result<BlueprintGraph> parse_blueprint_source(std::string_view src) {
    size_t i = 0;
    while (i < src.size() && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) {
        ++i;
    }
    if (i < src.size() && src[i] == '{') {
        auto jres = scene::parse_json(src);
        if (!jres) return std::unexpected(jres.error());
        return blueprint_from_json(*jres);
    }
    return parse_stbp(src);
}

BlueprintGraph make_default_blueprint_graph(std::string_view name) {
    BlueprintGraph g{};
    g.name = name.empty() ? "DefaultBlueprint" : std::string(name);
    g.variables.push_back(BlueprintVariable{"elapsed", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
    g.variables.push_back(BlueprintVariable{"active", BlueprintPinType::Bool, BlueprintValue::make_bool(true)});

    BlueprintNode n1{};
    n1.id = 1u;
    n1.kind = BlueprintNodeKind::OnUpdate;
    n1.title = "OnUpdate";
    n1.pos = Float2{36.0f, 36.0f};
    g.nodes.push_back(n1);

    BlueprintNode n2{};
    n2.id = 2u;
    n2.kind = BlueprintNodeKind::GetVar;
    n2.title = "Get elapsed";
    n2.str_param = "elapsed";
    n2.pos = Float2{36.0f, 150.0f};
    g.nodes.push_back(n2);

    BlueprintNode n3{};
    n3.id = 3u;
    n3.kind = BlueprintNodeKind::FloatMath;
    n3.title = "Add dt";
    n3.op = "add";
    n3.pos = Float2{250.0f, 130.0f};
    g.nodes.push_back(n3);

    BlueprintNode n4{};
    n4.id = 4u;
    n4.kind = BlueprintNodeKind::SetVar;
    n4.title = "Set elapsed";
    n4.str_param = "elapsed";
    n4.pos = Float2{470.0f, 36.0f};
    g.nodes.push_back(n4);

    g.links.push_back(BlueprintLink{1u, "exec", 4u, "exec", true});
    g.links.push_back(BlueprintLink{2u, "value", 3u, "a", false});
    g.links.push_back(BlueprintLink{1u, "dt", 3u, "b", false});
    g.links.push_back(BlueprintLink{3u, "result", 4u, "value", false});
    return g;
}

} // namespace stratum::scripting
