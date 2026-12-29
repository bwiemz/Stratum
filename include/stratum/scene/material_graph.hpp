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
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stratum::rhi {
class ShaderCache;
} // namespace stratum::rhi

namespace stratum::scene {

inline constexpr uint32_t kCurrentMaterialGraphVersion = 2u;
inline constexpr size_t kMaxMaterialNodes = 256u;
inline constexpr size_t kMaxMaterialLinks = 1024u;
inline constexpr uint32_t kMaxMaterialParamSlots = 16u;
inline constexpr uint32_t kSpirvMagicNumber = 0x07230203u;

enum class MaterialPinType : uint8_t {
    Float = 0,
    Vec2 = 1,
    Vec3 = 2,
    Vec4 = 3,
    Texture2D = 4,
};

enum class MaterialNodeKind : uint8_t {
    // .stmat v1 core nodes (stable enum values for 100% backward compatibility)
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

    // .stmat v2 advanced procedural, UV, geometry, math & runtime parameter nodes
    TriplanarSample = 12,
    ParallaxBump = 13,
    ValueNoise = 14,
    FbmNoise = 15,
    VoronoiNoise = 16,
    UvPanner = 17,
    UvRotator = 18,
    VertexColor = 19,
    WorldPos = 20,
    WorldNormal = 21,
    ViewDir = 22,
    DepthFade = 23,
    Smoothstep = 24,
    Remap = 25,
    OneMinus = 26,
    Saturate = 27,
    ScalarParam = 28,
    Vec3Param = 29,
    ColorParam = 30,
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

enum class MaterialDiagnosticSeverity : uint8_t {
    Info = 0,
    Warning = 1,
    Error = 2,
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
    float float_val = 0.0f;       // ConstantFloat/ScalarParam value, Fresnel power, NormalMap strength, Noise scale, Triplanar scale, Parallax height_scale, DepthFade distance, UvRotator angle, Smoothstep edge0, Remap in_min, Math default a
    float float_val2 = 0.0f;      // Fresnel bias, Triplanar sharpness, Parallax bump_strength, Fbm lacunarity, Voronoi jitter, DepthFade offset, UvRotator speed, Smoothstep edge1, Remap in_max, Math default b
    float float_val3 = 1.0f;      // Math Clamp default max, Lerp default t, Fbm gain, Smoothstep/Remap default x
    Float2 vec2_val{0.0f, 0.0f};  // UVPan/UvPanner speed, UvRotator pivot (default 0.5,0.5 when parsed if unset), Remap [out_min, out_max]
    Float2 vec2_val2{1.0f, 1.0f}; // UVPan/UvPanner tiling
    Float3 vec3_val{0.0f, 0.0f, 0.0f};
    Float4 vec4_val{1.0f, 1.0f, 1.0f, 1.0f};

    // TextureSample / TriplanarSample / ParallaxBump params
    std::string texture_uri;
    bool texture_srgb = true;

    // .stmat v2 procedural/parameter extensions (backward-compatible defaults)
    uint32_t noise_octaves = 4u; // FbmNoise octaves [1..8], ParallaxBump raymarch steps [1..16]
    bool clamp_output = false;   // Remap optional output clamp
    std::string param_name;      // Optional exposed parameter name (defaults to `name` on ScalarParam/Vec3Param/ColorParam)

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
    float master_sheen_roughness = -1.0f; // < 0.0f preserves v1 max(roughness, 0.2) parity
    float master_subsurface = 0.0f;
    Float3 master_subsurface_color{1.0f, 0.35f, 0.25f};
    float master_anisotropy = 0.0f; // [-1.0, 1.0], 0.0 preserves v1 isotropic GGX parity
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

// Exact 1-based GLSL line span attributed to a material graph node or boilerplate section.
struct MaterialLineMapEntry {
    uint32_t glsl_line_start = 0u;
    uint32_t glsl_line_end = 0u;
    uint32_t node_id = 0u; // 0 = preamble / boilerplate / lighting footer
    std::string node_name;
    std::string section;   // "preamble" | "helpers" | "node" | "master_pbr" | "solo_preview" | "lighting"

    bool operator==(const MaterialLineMapEntry&) const = default;
};

// Structured compiler diagnostic mapped directly back to offending graph node & GLSL line.
struct MaterialCompileDiagnostic {
    uint32_t node_id = 0u; // 0 if unattributed
    std::string node_name;
    uint32_t glsl_line = 0u;
    MaterialDiagnosticSeverity severity = MaterialDiagnosticSeverity::Error;
    std::string message;

    bool operator==(const MaterialCompileDiagnostic&) const = default;
};

// Runtime-overrideable exposed material parameter slot backed by per-material GPU SSBO (zero recompile).
struct MaterialParameterSlot {
    std::string name;
    uint32_t node_id = 0u;
    uint32_t slot_index = 0u; // [0 .. kMaxMaterialParamSlots - 1]
    MaterialPinType type = MaterialPinType::Float;
    Float4 default_value{0.0f, 0.0f, 0.0f, 1.0f};

    bool operator==(const MaterialParameterSlot&) const = default;
};

// Convenience builder/container for per-entity runtime material parameter overrides.
struct MaterialParameterOverrides {
    std::vector<std::pair<std::string, Float4>> values;

    void set_scalar(std::string_view name, float value);
    void set_vec3(std::string_view name, Float3 value);
    void set_vec4(std::string_view name, Float4 value);
    bool remove(std::string_view name);
    void clear() noexcept { values.clear(); }
    [[nodiscard]] std::optional<Float4> find(std::string_view name) const noexcept;
    [[nodiscard]] bool empty() const noexcept { return values.empty(); }

    bool operator==(const MaterialParameterOverrides&) const = default;
};

struct CompiledMaterialGraph {
    uint64_t graph_hash = 0;
    std::string glsl_fragment_source;
    SceneMaterial baked_material{};
    std::vector<std::string> referenced_textures;
    std::array<std::string, 4> texture_slot_uris{};
    std::array<bool, 4> texture_slot_srgb{true, false, false, true};
    std::vector<MaterialLineMapEntry> line_map;
    std::vector<MaterialParameterSlot> parameter_slots;
    uint32_t solo_preview_node_id = 0u;
    std::string solo_preview_pin;
    bool uses_time = false;
    bool uses_fresnel = false;
    bool uses_uv_pan = false;
    bool uses_parameters = false;
    bool uses_triplanar = false;
    bool uses_parallax = false;
    bool uses_procedural_noise = false;
    bool uses_anisotropy = false;
    bool alpha_blend = false;
    uint32_t node_count = 0;
    uint32_t link_count = 0;
};

class CustomMaterialNodeRegistry;

struct MaterialCompileOptions {
    bool bindless_textures = true;
    bool nextgen_outputs = true; // 3 MRT outputs for opaque PBR pass; forced false when alpha_mode == Blend
    const CustomMaterialNodeRegistry* custom_nodes = nullptr; // defaults to global_custom_material_node_registry()
    uint32_t debug_preview_node_id = 0u;    // Non-zero: render intermediate node output unlit without editing graph
    std::string debug_preview_pin;          // Optional output pin name when debug_preview_node_id != 0
    bool debug_preview_false_color = false; // False-color heatmap visualization for scalar solo-node outputs
    bool emit_node_comments = true;         // Emit `// @node:<id>:<name>` provenance annotations in GLSL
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
[[nodiscard]] std::string_view material_diagnostic_severity_name(MaterialDiagnosticSeverity sev) noexcept;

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

// Validation, cycle check, topological sort, node lookup, and canonical hash
[[nodiscard]] Status validate_material_graph(const MaterialGraph& graph);
[[nodiscard]] bool would_create_material_cycle(const MaterialGraph& graph,
                                               uint32_t from_node,
                                               uint32_t to_node) noexcept;
[[nodiscard]] Result<std::vector<uint32_t>> topological_sort_material_graph(const MaterialGraph& graph);
[[nodiscard]] uint64_t compute_material_graph_hash(const MaterialGraph& graph) noexcept;
[[nodiscard]] std::optional<uint32_t> resolve_material_node_id(const MaterialGraph& graph,
                                                               std::string_view id_or_name) noexcept;

// Extracts all unique non-virtual texture URIs referenced by TextureSample/TriplanarSample/ParallaxBump nodes.
[[nodiscard]] std::vector<std::string> extract_material_dependencies(const MaterialGraph& graph);
[[nodiscard]] Result<std::vector<std::string>> extract_material_dependencies(const std::filesystem::path& stmat_path);

// Pure-CPU compilation: generates valid GLSL 460 fragment shader + provenance line map +
// parameter slots + constant-baked SceneMaterial.
[[nodiscard]] Result<CompiledMaterialGraph> compile_material_graph(
    const MaterialGraph& graph,
    const MaterialCompileOptions& opts = {});

// Provenance lookup & glslc diagnostic attribution
[[nodiscard]] const MaterialLineMapEntry* find_material_node_for_glsl_line(
    const std::vector<MaterialLineMapEntry>& line_map,
    uint32_t glsl_line) noexcept;
[[nodiscard]] const MaterialLineMapEntry* find_material_node_for_glsl_line(
    const CompiledMaterialGraph& compiled,
    uint32_t glsl_line) noexcept;
[[nodiscard]] std::vector<MaterialCompileDiagnostic> parse_glslc_diagnostics(
    std::string_view compiler_output,
    const std::vector<MaterialLineMapEntry>& line_map);

// Packs parameter slot defaults + per-entity overrides into GPU MaterialParamBuffer vec4 slots.
void pack_material_parameter_slots(
    std::span<const MaterialParameterSlot> slots,
    std::span<const std::pair<std::string, Float4>> overrides,
    std::span<Float4> out_slots) noexcept;

// Transforms a bindless GLSL 460 fragment shader into a non-bindless 64-slot fallback shader.
[[nodiscard]] std::string make_non_bindless_material_glsl(std::string_view bindless_glsl);

// Deterministic unlit magenta/black diagnostic checkerboard fallback GLSL 460 shader.
[[nodiscard]] std::string make_error_fallback_material_glsl(
    bool bindless_textures = true,
    bool nextgen_outputs = true,
    bool alpha_blend = false);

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
[[nodiscard]] Result<std::vector<uint32_t>> compile_material_glsl_to_spv_with_diagnostics(
    std::string_view glsl_fragment_source,
    const std::vector<MaterialLineMapEntry>& line_map,
    std::vector<MaterialCompileDiagnostic>& out_diagnostics,
    std::string* out_raw_compiler_output = nullptr,
    std::string_view debug_name = "custom_material.frag",
    rhi::ShaderCache* cache = nullptr,
    bool* out_cache_hit = nullptr);
[[nodiscard]] Status save_spirv_words(const std::filesystem::path& path,
                                      const std::vector<uint32_t>& spv_words);
[[nodiscard]] Result<std::vector<uint32_t>> load_spirv_words(const std::filesystem::path& path);

} // namespace stratum::scene
