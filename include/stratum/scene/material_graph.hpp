#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {
class ShaderCache;
} // namespace stratum::rhi

namespace stratum::scene {

inline constexpr uint32_t kCurrentMaterialGraphVersion = 1u;
inline constexpr size_t kMaxMaterialNodes = 256u;
inline constexpr size_t kMaxMaterialLinks = 1024u;
inline constexpr uint32_t kSpirvMagicNumber = 0x07230203u;

enum class MaterialPinType : uint8_t {
    Float = 0,
    Vec2 = 1,
    Vec3 = 2,
    Vec4 = 3,
    Texture2D = 4,
};

enum class MaterialNodeKind : uint8_t {
    ConstantFloat = 0,
    ConstantVec3 = 1,
    ConstantColor = 2,
    TextureSample = 3,
    Time = 4,
    UVPan = 5,
    Math = 6,
    Lerp = 7,
    Fresnel = 8,
    NormalMap = 9,
    MasterPBR = 10,
    Custom = 11,
};

enum class MaterialMathOp : uint8_t {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Pow = 4,
    Sin = 5,
    Clamp = 6,
    Dot = 7,
    Normalize = 8,
};

struct MaterialPinDesc {
    std::string_view name;
    MaterialPinType type = MaterialPinType::Float;
    bool is_output = false;
};

struct MaterialNode {
    uint32_t id = 0;
    MaterialNodeKind kind = MaterialNodeKind::ConstantFloat;
    std::string name;
    Float2 pos{0.0f, 0.0f};

    // Math op (used when kind == Math)
    MaterialMathOp math_op = MaterialMathOp::Add;

    // Scalar / vector parameters
    float float_val = 0.0f;       // ConstantFloat value, Fresnel power, NormalMap strength, Math default a
    float float_val2 = 0.0f;      // Fresnel bias, Math default b
    float float_val3 = 1.0f;      // Math Clamp default max, Lerp default t
    Float2 vec2_val{0.0f, 0.0f};  // UVPan speed
    Float2 vec2_val2{1.0f, 1.0f}; // UVPan tiling
    Float3 vec3_val{0.0f, 0.0f, 0.0f};
    Float4 vec4_val{1.0f, 1.0f, 1.0f, 1.0f};

    // TextureSample params
    std::string texture_uri;
    bool texture_srgb = true;

    // Custom plugin material node type name (used when kind == Custom)
    std::string custom_type;

    // MasterPBR authored defaults (used when the corresponding input pin is unconnected)
    Float3 master_base_color{1.0f, 1.0f, 1.0f};
    float master_metallic = 0.0f;
    float master_roughness = 0.5f;
    float master_ao = 1.0f;
    Float3 master_emissive{0.0f, 0.0f, 0.0f};
    float master_clearcoat = 0.0f;
    float master_clearcoat_roughness = 0.1f;
    float master_sheen = 0.0f;
    Float3 master_sheen_color{1.0f, 1.0f, 1.0f};
    float master_subsurface = 0.0f;
    Float3 master_subsurface_color{1.0f, 0.35f, 0.25f};
    float master_opacity = 1.0f;

    bool operator==(const MaterialNode&) const = default;
};

struct MaterialLink {
    uint32_t from_node = 0;
    std::string from_pin;
    uint32_t to_node = 0;
    std::string to_pin;

    bool operator==(const MaterialLink&) const = default;
};

struct MaterialGraph {
    uint32_t version = kCurrentMaterialGraphVersion;
    std::string name = "UntitledMaterial";
    uint8_t alpha_mode = 0u; // 0=Opaque, 1=Mask, 2=Blend
    float alpha_cutoff = 0.5f;
    std::vector<MaterialNode> nodes;
    std::vector<MaterialLink> links;

    bool operator==(const MaterialGraph&) const = default;
};

struct CompiledMaterialGraph {
    uint64_t graph_hash = 0;
    std::string glsl_fragment_source;
    SceneMaterial baked_material{};
    std::vector<std::string> referenced_textures;
    std::array<std::string, 4> texture_slot_uris{};
    std::array<bool, 4> texture_slot_srgb{true, false, false, true};
    bool uses_time = false;
    bool uses_fresnel = false;
    bool uses_uv_pan = false;
    bool alpha_blend = false;
    uint32_t node_count = 0;
    uint32_t link_count = 0;
};

class CustomMaterialNodeRegistry;

struct MaterialCompileOptions {
    bool bindless_textures = true;
    bool nextgen_outputs = true; // 3 MRT outputs for opaque PBR pass; forced false when alpha_mode == Blend
    const CustomMaterialNodeRegistry* custom_nodes = nullptr; // defaults to global_custom_material_node_registry()
};

// Extensible custom material node registry (Rank 25 Plugin SDK).
struct CustomMaterialNodeEvalInput {
    uint32_t node_id = 0u;
    std::string_view node_name;
    std::string_view custom_type;
    std::string_view input_a_glsl;
    std::string_view input_b_glsl;
    std::string_view input_t_glsl;
    float param_a = 0.0f;
    float param_b = 0.0f;
    float param_t = 0.5f;
    Float3 cpu_a{0.0f, 0.0f, 0.0f};
    Float3 cpu_b{1.0f, 1.0f, 1.0f};
    float cpu_t = 0.5f;
};

struct CustomMaterialNodeEvalOutput {
    std::string glsl_statements; // optional helper GLSL statements emitted before output assignment
    std::string glsl_expr;       // GLSL expression evaluating to output_type (Vec3 or Float)
    MaterialPinType output_type = MaterialPinType::Vec3;
    Float3 cpu_rgb{1.0f, 1.0f, 1.0f};
    float cpu_scalar = 1.0f;
};

using CustomMaterialNodeFn = std::function<Result<CustomMaterialNodeEvalOutput>(
    const CustomMaterialNodeEvalInput&)>;

class CustomMaterialNodeRegistry {
public:
    bool register_node(std::string_view type_name, CustomMaterialNodeFn fn);
    bool unregister_node(std::string_view type_name);
    [[nodiscard]] bool has_node(std::string_view type_name) const;
    [[nodiscard]] std::optional<CustomMaterialNodeFn> find(std::string_view type_name) const;
    [[nodiscard]] std::vector<std::string> registered_types() const;
    void clear();
    [[nodiscard]] size_t size() const;

private:
    mutable std::mutex mutex_;
    std::map<std::string, CustomMaterialNodeFn, std::less<>> nodes_;
};

[[nodiscard]] CustomMaterialNodeRegistry& global_custom_material_node_registry();

// Enum string conversions
[[nodiscard]] std::string_view material_pin_type_name(MaterialPinType type) noexcept;
[[nodiscard]] std::string_view material_node_kind_name(MaterialNodeKind kind) noexcept;
[[nodiscard]] bool parse_material_node_kind(std::string_view sv, MaterialNodeKind& out) noexcept;
[[nodiscard]] std::string_view material_math_op_name(MaterialMathOp op) noexcept;
[[nodiscard]] bool parse_material_math_op(std::string_view sv, MaterialMathOp& out) noexcept;

// Pin inspection & compatibility
[[nodiscard]] std::vector<MaterialPinDesc> describe_material_node_pins(MaterialNodeKind kind,
                                                                       MaterialMathOp math_op = MaterialMathOp::Add);
[[nodiscard]] bool is_pin_type_compatible(MaterialPinType from, MaterialPinType to) noexcept;

// Creates a minimal valid default PBR graph with ConstantColor -> MasterPBR.
[[nodiscard]] MaterialGraph make_default_material_graph(std::string_view name = "DefaultMaterial");

// .stmat text DSL + lossless JSON roundtrip
[[nodiscard]] Result<MaterialGraph> parse_stmat(std::string_view src);
[[nodiscard]] Result<MaterialGraph> load_stmat(const std::filesystem::path& path);
[[nodiscard]] std::string format_stmat(const MaterialGraph& graph);
[[nodiscard]] Status save_stmat(const std::filesystem::path& path, const MaterialGraph& graph);

[[nodiscard]] JsonValue material_graph_to_json(const MaterialGraph& graph);
[[nodiscard]] Result<MaterialGraph> material_graph_from_json(const JsonValue& json);

// Validation, cycle check, topological sort, and canonical hash
[[nodiscard]] Status validate_material_graph(const MaterialGraph& graph);
[[nodiscard]] bool would_create_material_cycle(const MaterialGraph& graph,
                                               uint32_t from_node,
                                               uint32_t to_node) noexcept;
[[nodiscard]] Result<std::vector<uint32_t>> topological_sort_material_graph(const MaterialGraph& graph);
[[nodiscard]] uint64_t compute_material_graph_hash(const MaterialGraph& graph) noexcept;

// Extracts all unique non-virtual texture URIs referenced by TextureSample nodes.
[[nodiscard]] std::vector<std::string> extract_material_dependencies(const MaterialGraph& graph);
[[nodiscard]] Result<std::vector<std::string>> extract_material_dependencies(const std::filesystem::path& stmat_path);

// Pure-CPU compilation: generates valid GLSL 460 fragment shader + constant-baked SceneMaterial.
[[nodiscard]] Result<CompiledMaterialGraph> compile_material_graph(
    const MaterialGraph& graph,
    const MaterialCompileOptions& opts = {});

// Transforms a bindless GLSL 460 fragment shader into a non-bindless 64-slot fallback shader.
[[nodiscard]] std::string make_non_bindless_material_glsl(std::string_view bindless_glsl);

// Optional SPIR-V compilation via external `glslc` (portable POSIX/Win32, zero Vulkan deps)
// and binary .spv I/O for packaged builds. Automatically consults `cache` (or global_shader_cache()
// when null) so warm restarts skip invoking `glslc`.
[[nodiscard]] std::filesystem::path find_glslc_executable();
[[nodiscard]] bool has_cached_material_spv(
    std::string_view glsl_fragment_source,
    rhi::ShaderCache* cache = nullptr);
[[nodiscard]] uint64_t material_glslc_invocation_count() noexcept;
[[nodiscard]] Result<std::vector<uint32_t>> compile_material_glsl_to_spv(
    std::string_view glsl_fragment_source,
    std::string_view debug_name = "custom_material.frag",
    rhi::ShaderCache* cache = nullptr,
    bool* out_cache_hit = nullptr);
[[nodiscard]] Status save_spirv_words(const std::filesystem::path& path,
                                      const std::vector<uint32_t>& spv_words);
[[nodiscard]] Result<std::vector<uint32_t>> load_spirv_words(const std::filesystem::path& path);

} // namespace stratum::scene
