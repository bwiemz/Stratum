#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stratum::scripting {

enum class BlueprintPinType : uint8_t {
    Exec = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    Vec3 = 4,
    String = 5,
    Entity = 6
};

enum class BlueprintNodeKind : uint8_t {
    // Events (Execution entry points)
    OnInit = 0,
    OnUpdate,
    OnAction,
    OnTriggerEnter,
    OnCollision,
    OnCustomEvent,

    // Flow Control
    Branch,
    Sequence,
    ForLoop,
    Delay,
    DoOnce,
    Gate,

    // Constants
    ConstBool,
    ConstInt,
    ConstFloat,
    ConstVec3,
    ConstString,

    // Math & Logic (Pure data nodes)
    FloatMath,
    Vec3Math,
    Compare,
    Logic,
    Clamp,
    Lerp,
    Distance,
    MakeVec3,
    BreakVec3,

    // Variables
    GetVar,
    SetVar,

    // Engine Actions & Queries
    GetPosition,
    SetPosition,
    AddPosition,
    GetVelocity,
    SetVelocity,
    ApplyImpulse,
    GetActionPressed,
    GetAxis,
    Raycast,
    PlaySound,
    TriggerParticleBurst,
    SetAnimParam,
    EmitEvent,
    SpawnPrefab,
    Log
};

struct BlueprintPinDesc {
    std::string name;
    BlueprintPinType type = BlueprintPinType::Float;
    bool is_output = false;
};

struct BlueprintValue {
    BlueprintPinType type = BlueprintPinType::Float;
    bool bool_val = false;
    int32_t int_val = 0;
    float float_val = 0.0f;
    Float3 vec3_val{0.0f, 0.0f, 0.0f};
    std::string string_val;
    uint64_t entity_val = 0;

    [[nodiscard]] static BlueprintValue make_bool(bool v) noexcept {
        BlueprintValue bv{};
        bv.type = BlueprintPinType::Bool;
        bv.bool_val = v;
        return bv;
    }
    [[nodiscard]] static BlueprintValue make_int(int32_t v) noexcept {
        BlueprintValue bv{};
        bv.type = BlueprintPinType::Int;
        bv.int_val = v;
        return bv;
    }
    [[nodiscard]] static BlueprintValue make_float(float v) noexcept {
        BlueprintValue bv{};
        bv.type = BlueprintPinType::Float;
        bv.float_val = v;
        return bv;
    }
    [[nodiscard]] static BlueprintValue make_vec3(Float3 v) noexcept {
        BlueprintValue bv{};
        bv.type = BlueprintPinType::Vec3;
        bv.vec3_val = v;
        return bv;
    }
    [[nodiscard]] static BlueprintValue make_string(std::string v) {
        BlueprintValue bv{};
        bv.type = BlueprintPinType::String;
        bv.string_val = std::move(v);
        return bv;
    }
    [[nodiscard]] static BlueprintValue make_entity(uint64_t v = 0) noexcept {
        BlueprintValue bv{};
        bv.type = BlueprintPinType::Entity;
        bv.entity_val = v;
        return bv;
    }

    [[nodiscard]] bool operator==(const BlueprintValue&) const = default;
};

struct BlueprintVariable {
    std::string name;
    BlueprintPinType type = BlueprintPinType::Float;
    BlueprintValue default_value{};

    [[nodiscard]] bool operator==(const BlueprintVariable&) const = default;
};

struct BlueprintNode {
    uint32_t id = 0;
    BlueprintNodeKind kind = BlueprintNodeKind::OnUpdate;
    std::string title;
    Float2 pos{0.0f, 0.0f};

    // Node-specific configuration properties
    std::string op;         // FloatMath/Vec3Math/Compare/Logic operator
    std::string str_param;  // action / event / var / uri / param / message / string const
    std::string str_param2; // filter / target_name / param_type
    bool bool_param = false;
    int32_t int_param = 0;
    float float_param = 0.0f;
    Float3 vec3_param{0.0f, 0.0f, 0.0f};

    // Inline default literal values for unconnected data input pins
    std::vector<std::pair<std::string, BlueprintValue>> input_defaults;

    [[nodiscard]] const BlueprintValue* find_input_default(std::string_view pin) const noexcept;
    void set_input_default(std::string pin, BlueprintValue val);

    [[nodiscard]] bool operator==(const BlueprintNode&) const = default;
};

struct BlueprintLink {
    uint32_t from_node = 0;
    std::string from_pin;
    uint32_t to_node = 0;
    std::string to_pin;
    bool is_exec = false;

    [[nodiscard]] bool operator==(const BlueprintLink&) const = default;
};

struct BlueprintGraph {
    static constexpr uint32_t kCurrentVersion = 1u;

    std::string name = "UntitledBlueprint";
    uint32_t version = kCurrentVersion;
    std::vector<BlueprintVariable> variables;
    std::vector<BlueprintNode> nodes;
    std::vector<BlueprintLink> links;

    [[nodiscard]] const BlueprintNode* find_node(uint32_t id) const noexcept;
    [[nodiscard]] BlueprintNode* find_node(uint32_t id) noexcept;
    [[nodiscard]] const BlueprintVariable* find_variable(std::string_view var_name) const noexcept;
    [[nodiscard]] BlueprintVariable* find_variable(std::string_view var_name) noexcept;

    [[nodiscard]] bool operator==(const BlueprintGraph&) const = default;
};

// Naming & metadata helpers
[[nodiscard]] std::string_view blueprint_pin_type_name(BlueprintPinType type) noexcept;
[[nodiscard]] bool parse_blueprint_pin_type(std::string_view text, BlueprintPinType& out) noexcept;

[[nodiscard]] std::string_view blueprint_node_kind_name(BlueprintNodeKind kind) noexcept;
[[nodiscard]] bool parse_blueprint_node_kind(std::string_view text, BlueprintNodeKind& out) noexcept;

[[nodiscard]] bool is_blueprint_event_node(BlueprintNodeKind kind) noexcept;
[[nodiscard]] bool is_blueprint_pure_node(BlueprintNodeKind kind) noexcept;

[[nodiscard]] std::vector<BlueprintPinDesc> describe_blueprint_node_pins(
    const BlueprintGraph& graph,
    const BlueprintNode& node);

[[nodiscard]] bool find_blueprint_pin(const BlueprintGraph& graph,
                                      uint32_t node_id,
                                      std::string_view pin_name,
                                      bool is_output,
                                      BlueprintPinDesc& out_pin);

// Validation & data-cycle detection
[[nodiscard]] bool would_create_blueprint_data_cycle(const BlueprintGraph& graph,
                                                     uint32_t from_node,
                                                     uint32_t to_node);

[[nodiscard]] Status validate_blueprint_graph(const BlueprintGraph& graph);

// Source format detection (`.stbp` text DSL or Blueprint JSON)
[[nodiscard]] bool is_blueprint_source(std::string_view src) noexcept;

// `.stbp` readable text DSL + lossless JSON codecs
[[nodiscard]] Result<BlueprintGraph> parse_stbp(std::string_view src);
[[nodiscard]] std::string format_stbp(const BlueprintGraph& graph);
[[nodiscard]] Result<BlueprintGraph> load_stbp(const std::filesystem::path& path);
[[nodiscard]] Status save_stbp(const std::filesystem::path& path, const BlueprintGraph& graph);

[[nodiscard]] scene::JsonValue blueprint_to_json(const BlueprintGraph& graph);
[[nodiscard]] Result<BlueprintGraph> blueprint_from_json(const scene::JsonValue& json);
[[nodiscard]] Result<BlueprintGraph> parse_blueprint_source(std::string_view src);

[[nodiscard]] BlueprintGraph make_default_blueprint_graph(std::string_view name = "NewBlueprint");

} // namespace stratum::scripting
