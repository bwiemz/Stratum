#pragma once

#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

enum class ShaderStage : uint8_t {
    Unknown = 0,
    Vertex,
    Fragment,
    Compute,
    Task,
    Mesh,
    RayGen,
    Miss,
    ClosestHit
};

enum class ShaderTargetLanguage : uint8_t {
    Glsl460 = 0, // OpenGL 4.6 Core
    HlslSm6 = 1, // Direct3D 12 Shader Model 6.0
    Msl23 = 2,   // Apple Metal 2.3
    Wgsl = 3     // WebGPU Shading Language
};

enum class SpirvScalarKind : uint8_t {
    Void = 0,
    Bool,
    Int,
    UInt,
    Float,
    Struct
};

enum class SpirvResourceKind : uint8_t {
    UniformBuffer = 0,
    StorageBuffer,
    CombinedImageSampler,
    SampledImage,
    StorageImage,
    Sampler,
    AccelerationStructure
};

enum class SpirvImageDim : uint8_t {
    Dim1D = 0,
    Dim2D = 1,
    Dim3D = 2,
    Cube = 3
};

struct SpirvTypeDesc {
    SpirvScalarKind scalar = SpirvScalarKind::Float;
    uint32_t bit_width = 32u;
    uint32_t vector_size = 1u;  // 1..4
    uint32_t matrix_cols = 1u;  // 1..4
    uint32_t array_size = 1u;   // 1 = non-array, >1 = fixed array, 0 = runtime/unsized array
    std::string struct_name;
};

struct SpirvStructMember {
    std::string name;
    SpirvTypeDesc type{};
    uint32_t offset = 0u;
    uint32_t size_bytes = 0u;
};

struct SpirvStructDef {
    std::string name;
    uint32_t size_bytes = 0u;
    std::vector<SpirvStructMember> members;
};

struct SpirvStageIo {
    std::string name;
    uint32_t location = 0u;
    SpirvTypeDesc type{};
    bool is_flat = false;
};

struct SpirvResourceBinding {
    std::string name;
    std::string type_name;
    uint32_t set = 0u;
    uint32_t binding = 0u;
    SpirvResourceKind kind = SpirvResourceKind::UniformBuffer;
    uint32_t array_size = 1u; // 0 = runtime/unsized array, 1 = scalar, >1 = fixed array
    bool readonly = false;
    bool writeonly = false;
    SpirvImageDim image_dim = SpirvImageDim::Dim2D;
    bool image_arrayed = false;
    uint32_t image_format = 0u; // SpvImageFormat enum
    SpirvScalarKind image_scalar = SpirvScalarKind::Float;
    uint32_t block_size_bytes = 0u;
    std::vector<SpirvStructMember> members;
};

struct SpirvPushConstantBlock {
    std::string name;
    uint32_t size_bytes = 0u;
    std::vector<SpirvStructMember> members;
};

struct SpirvReflection {
    uint32_t spirv_version_major = 1u;
    uint32_t spirv_version_minor = 0u;
    uint32_t generator_id = 0u;
    uint32_t id_bound = 0u;
    ShaderStage stage = ShaderStage::Unknown;
    std::string entry_point = "main";
    uint32_t local_size[3]{1u, 1u, 1u};
    std::vector<uint32_t> capabilities;
    std::vector<SpirvStageIo> inputs;
    std::vector<SpirvStageIo> outputs;
    std::vector<SpirvStructDef> struct_defs;
    std::vector<SpirvResourceBinding> bindings;
    std::optional<SpirvPushConstantBlock> push_constants;
};

struct TargetBindingSlot {
    std::string name;
    uint32_t vk_set = 0u;
    uint32_t vk_binding = 0u;
    SpirvResourceKind kind = SpirvResourceKind::UniformBuffer;
    uint32_t target_index = 0u;    // GL binding / HLSL register / MSL buffer|texture idx / WGSL binding
    uint32_t target_space = 0u;    // HLSL space / WGSL group / MSL sampler index (if combined)
    char hlsl_register_kind = 'b'; // 'b', 't', 'u', 's'
};

struct ShaderCrossOptions {
    ShaderTargetLanguage target = ShaderTargetLanguage::Glsl460;
    uint32_t gl_set_stride = 16u;       // Flattened GL binding = set * stride + binding
    uint32_t gl_push_constant_slot = 15u;
    uint32_t msl_vertex_buffer_base = 0u;
    bool emit_entry_stub = true;        // Emit valid compilable entry point body
};

struct ShaderCrossResult {
    ShaderTargetLanguage target = ShaderTargetLanguage::Glsl460;
    std::string source;
    SpirvReflection reflection{};
    std::vector<TargetBindingSlot> remapped_bindings;
    bool decompiled_body = false;
    uint32_t translated_instruction_count = 0u;
};

[[nodiscard]] constexpr std::string_view to_string(ShaderStage stage) noexcept {
    switch (stage) {
        case ShaderStage::Unknown: return "unknown";
        case ShaderStage::Vertex: return "vertex";
        case ShaderStage::Fragment: return "fragment";
        case ShaderStage::Compute: return "compute";
        case ShaderStage::Task: return "task";
        case ShaderStage::Mesh: return "mesh";
        case ShaderStage::RayGen: return "raygen";
        case ShaderStage::Miss: return "miss";
        case ShaderStage::ClosestHit: return "closesthit";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view to_string(ShaderTargetLanguage lang) noexcept {
    switch (lang) {
        case ShaderTargetLanguage::Glsl460: return "glsl460";
        case ShaderTargetLanguage::HlslSm6: return "hlsl_sm6";
        case ShaderTargetLanguage::Msl23: return "msl23";
        case ShaderTargetLanguage::Wgsl: return "wgsl";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view to_string(SpirvResourceKind kind) noexcept {
    switch (kind) {
        case SpirvResourceKind::UniformBuffer: return "uniform_buffer";
        case SpirvResourceKind::StorageBuffer: return "storage_buffer";
        case SpirvResourceKind::CombinedImageSampler: return "combined_image_sampler";
        case SpirvResourceKind::SampledImage: return "sampled_image";
        case SpirvResourceKind::StorageImage: return "storage_image";
        case SpirvResourceKind::Sampler: return "sampler";
        case SpirvResourceKind::AccelerationStructure: return "acceleration_structure";
    }
    return "unknown";
}

// Pure-CPU SPIR-V binary reflector and multi-target shader cross-compiler.
// Zero Vulkan / GL / third-party link dependencies.
class ShaderCache;

class ShaderCrossCompiler {
public:
    static constexpr uint32_t kSpirvMagic = 0x07230203u;

    [[nodiscard]] static Result<std::vector<uint32_t>> load_spirv_file(
        const std::filesystem::path& path);

    [[nodiscard]] static ShaderStage peek_spirv_stage(
        std::span<const uint32_t> spv_words) noexcept;

    [[nodiscard]] static Result<SpirvReflection> reflect_spirv(
        std::span<const uint32_t> spv_words);

    [[nodiscard]] static Result<ShaderCrossResult> transpile_from_reflection(
        const SpirvReflection& refl,
        const ShaderCrossOptions& opts = {});

    [[nodiscard]] static Result<ShaderCrossResult> cross_compile(
        std::span<const uint32_t> spv_words,
        const ShaderCrossOptions& opts = {});

    [[nodiscard]] static Result<ShaderCrossResult> cross_compile(
        std::span<const uint32_t> spv_words,
        const ShaderCrossOptions& opts,
        ShaderCache& cache,
        bool* out_cache_hit = nullptr);
};

} // namespace stratum::rhi
