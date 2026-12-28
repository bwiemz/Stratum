#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/shader_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <format>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::rhi {

namespace {

// SPIR-V opcodes
constexpr uint16_t kSpvOpName = 5u;
constexpr uint16_t kSpvOpMemberName = 6u;
constexpr uint16_t kSpvOpEntryPoint = 15u;
constexpr uint16_t kSpvOpExecutionMode = 16u;
constexpr uint16_t kSpvOpCapability = 17u;
constexpr uint16_t kSpvOpTypeVoid = 19u;
constexpr uint16_t kSpvOpTypeBool = 20u;
constexpr uint16_t kSpvOpTypeInt = 21u;
constexpr uint16_t kSpvOpTypeFloat = 22u;
constexpr uint16_t kSpvOpTypeVector = 23u;
constexpr uint16_t kSpvOpTypeMatrix = 24u;
constexpr uint16_t kSpvOpTypeImage = 25u;
constexpr uint16_t kSpvOpTypeSampler = 26u;
constexpr uint16_t kSpvOpTypeSampledImage = 27u;
constexpr uint16_t kSpvOpTypeArray = 28u;
constexpr uint16_t kSpvOpTypeRuntimeArray = 29u;
constexpr uint16_t kSpvOpTypeStruct = 30u;
constexpr uint16_t kSpvOpTypePointer = 32u;
constexpr uint16_t kSpvOpConstant = 43u;
constexpr uint16_t kSpvOpVariable = 59u;
constexpr uint16_t kSpvOpDecorate = 71u;
constexpr uint16_t kSpvOpMemberDecorate = 72u;
constexpr uint16_t kSpvOpTypeAccelerationStructureKHR = 5341u;

// SPIR-V decorations
constexpr uint32_t kDecBlock = 2u;
constexpr uint32_t kDecBufferBlock = 3u;
constexpr uint32_t kDecBuiltIn = 11u;
constexpr uint32_t kDecFlat = 14u;
constexpr uint32_t kDecNonWritable = 24u;
constexpr uint32_t kDecNonReadable = 25u;
constexpr uint32_t kDecLocation = 30u;
constexpr uint32_t kDecBinding = 33u;
constexpr uint32_t kDecDescriptorSet = 34u;
constexpr uint32_t kDecOffset = 35u;

// SPIR-V storage classes
constexpr uint32_t kScUniformConstant = 0u;
constexpr uint32_t kScInput = 1u;
constexpr uint32_t kScUniform = 2u;
constexpr uint32_t kScOutput = 3u;
constexpr uint32_t kScPushConstant = 9u;
constexpr uint32_t kScStorageBuffer = 12u;

// SPIR-V execution models
constexpr uint32_t kExecVertex = 0u;
constexpr uint32_t kExecFragment = 4u;
constexpr uint32_t kExecGLCompute = 5u;
constexpr uint32_t kExecTaskNV = 5267u;
constexpr uint32_t kExecMeshNV = 5268u;
constexpr uint32_t kExecRayGenerationKHR = 5313u;
constexpr uint32_t kExecClosestHitKHR = 5316u;
constexpr uint32_t kExecMissKHR = 5317u;
constexpr uint32_t kExecTaskEXT = 5364u;
constexpr uint32_t kExecMeshEXT = 5365u;

constexpr uint32_t kExecModeLocalSize = 17u;

[[nodiscard]] ShaderStage execution_model_to_stage(uint32_t exec_model) noexcept {
    switch (exec_model) {
        case kExecVertex:           return ShaderStage::Vertex;
        case kExecFragment:         return ShaderStage::Fragment;
        case kExecGLCompute:        return ShaderStage::Compute;
        case kExecTaskNV:
        case kExecTaskEXT:          return ShaderStage::Task;
        case kExecMeshNV:
        case kExecMeshEXT:          return ShaderStage::Mesh;
        case kExecRayGenerationKHR: return ShaderStage::RayGen;
        case kExecClosestHitKHR:    return ShaderStage::ClosestHit;
        case kExecMissKHR:          return ShaderStage::Miss;
        default:                    return ShaderStage::Unknown;
    }
}

std::string read_spv_string(std::span<const uint32_t> words, size_t start_word, size_t max_words) {
    std::string out;
    for (size_t i = start_word; i < max_words; ++i) {
        const uint32_t w = words[i];
        for (int b = 0; b < 4; ++b) {
            const char c = static_cast<char>((w >> (b * 8)) & 0xFFu);
            if (c == '\0') {
                return out;
            }
            out.push_back(c);
        }
    }
    return out;
}

std::string sanitize_ident(std::string_view raw, std::string_view fallback) {
    std::string out;
    out.reserve(raw.size() + 2u);
    for (char c : raw) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        out = std::string(fallback);
    }
    if (std::isdigit(static_cast<unsigned char>(out.front()))) {
        out.insert(out.begin(), '_');
    }
    // Avoid reserved keywords across GLSL / HLSL / MSL / WGSL
    if (out == "in" || out == "out" || out == "uniform" || out == "buffer" ||
        out == "struct" || out == "fn" || out == "var" || out == "const" ||
        out == "sample" || out == "texture" || out == "sampler" || out == "half") {
        out.push_back('_');
    }
    return out;
}

struct SpvTypeInfo {
    uint16_t opcode = 0u;
    uint32_t sub_type = 0u;       // Vector comp, Matrix col, Array elem, Pointer pointee, Image sampled type
    uint32_t count = 0u;          // Vector comp count, Matrix col count, Int/Float width, Array len_id
    uint32_t signedness = 0u;     // Int signedness
    uint32_t storage_class = 0u;  // Pointer storage class
    uint32_t image_dim = 1u;      // Image Dim (0=1D,1=2D,2=3D,3=Cube)
    uint32_t image_arrayed = 0u;
    uint32_t image_sampled = 1u;  // 1 = sampled, 2 = storage image
    uint32_t image_format = 0u;
    std::vector<uint32_t> members;
};

struct SpvDecorations {
    bool has_location = false;
    uint32_t location = 0u;
    bool has_binding = false;
    uint32_t binding = 0u;
    bool has_set = false;
    uint32_t set = 0u;
    bool is_builtin = false;
    bool is_block = false;
    bool is_buffer_block = false;
    bool is_non_writable = false;
    bool is_non_readable = false;
    bool is_flat = false;
};

struct SpvVarInfo {
    uint32_t result_id = 0u;
    uint32_t ptr_type_id = 0u;
    uint32_t storage_class = 0u;
};

uint32_t estimate_type_size_bytes(const SpirvTypeDesc& td) noexcept {
    if (td.array_size == 0u) {
        return 0u;
    }
    const uint32_t scalar_bytes = std::max<uint32_t>(td.bit_width / 8u, 4u);
    const uint32_t vec_bytes = td.vector_size * scalar_bytes;
    const uint32_t elem_bytes = (td.matrix_cols > 1u)
        ? (td.matrix_cols * std::max<uint32_t>(vec_bytes, 16u))
        : vec_bytes;
    return elem_bytes * std::max<uint32_t>(td.array_size, 1u);
}

SpirvTypeDesc resolve_type_desc(uint32_t type_id,
                                const std::unordered_map<uint32_t, SpvTypeInfo>& types,
                                const std::unordered_map<uint32_t, uint32_t>& constants,
                                const std::unordered_map<uint32_t, std::string>& names) {
    SpirvTypeDesc out{};
    auto it = types.find(type_id);
    if (it == types.end()) {
        return out;
    }
    const SpvTypeInfo& t = it->second;
    switch (t.opcode) {
        case kSpvOpTypeVoid:
            out.scalar = SpirvScalarKind::Void;
            out.bit_width = 0u;
            return out;
        case kSpvOpTypeBool:
            out.scalar = SpirvScalarKind::Bool;
            out.bit_width = 32u;
            return out;
        case kSpvOpTypeInt:
            out.scalar = (t.signedness != 0u) ? SpirvScalarKind::Int : SpirvScalarKind::UInt;
            out.bit_width = t.count;
            return out;
        case kSpvOpTypeFloat:
            out.scalar = SpirvScalarKind::Float;
            out.bit_width = t.count;
            return out;
        case kSpvOpTypeVector: {
            out = resolve_type_desc(t.sub_type, types, constants, names);
            out.vector_size = std::clamp(t.count, 1u, 4u);
            return out;
        }
        case kSpvOpTypeMatrix: {
            out = resolve_type_desc(t.sub_type, types, constants, names);
            out.matrix_cols = std::clamp(t.count, 1u, 4u);
            return out;
        }
        case kSpvOpTypeArray: {
            out = resolve_type_desc(t.sub_type, types, constants, names);
            auto cit = constants.find(t.count);
            out.array_size = (cit != constants.end() && cit->second > 0u) ? cit->second : 1u;
            return out;
        }
        case kSpvOpTypeRuntimeArray: {
            out = resolve_type_desc(t.sub_type, types, constants, names);
            out.array_size = 0u;
            return out;
        }
        case kSpvOpTypeStruct: {
            out.scalar = SpirvScalarKind::Struct;
            auto nit = names.find(type_id);
            out.struct_name = (nit != names.end() && !nit->second.empty())
                ? sanitize_ident(nit->second, "StructType")
                : std::format("Struct_{}", type_id);
            return out;
        }
        default:
            return out;
    }
}

std::string format_glsl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return "vec4"; // Safe fallback for nested struct placeholders
    }
    if (td.matrix_cols > 1u) {
        if (td.matrix_cols == td.vector_size) {
            return std::format("mat{}", td.matrix_cols);
        }
        return std::format("mat{}x{}", td.matrix_cols, td.vector_size);
    }
    if (td.vector_size > 1u) {
        switch (td.scalar) {
            case SpirvScalarKind::Bool: return std::format("bvec{}", td.vector_size);
            case SpirvScalarKind::Int:  return std::format("ivec{}", td.vector_size);
            case SpirvScalarKind::UInt: return std::format("uvec{}", td.vector_size);
            default:                    return std::format("vec{}", td.vector_size);
        }
    }
    switch (td.scalar) {
        case SpirvScalarKind::Bool: return "bool";
        case SpirvScalarKind::Int:  return "int";
        case SpirvScalarKind::UInt: return "uint";
        case SpirvScalarKind::Float: return (td.bit_width == 64u) ? "double" : "float";
        default: return "float";
    }
}

std::string format_hlsl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return "float4";
    }
    if (td.matrix_cols > 1u) {
        return std::format("float{}x{}", td.vector_size, td.matrix_cols);
    }
    const char* base = "float";
    switch (td.scalar) {
        case SpirvScalarKind::Bool: base = "bool"; break;
        case SpirvScalarKind::Int:  base = "int"; break;
        case SpirvScalarKind::UInt: base = "uint"; break;
        default:                    base = "float"; break;
    }
    if (td.vector_size > 1u) {
        return std::format("{}{}", base, td.vector_size);
    }
    return base;
}

std::string format_msl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return "float4";
    }
    if (td.matrix_cols > 1u) {
        return std::format("float{}x{}", td.matrix_cols, td.vector_size);
    }
    const char* base = "float";
    switch (td.scalar) {
        case SpirvScalarKind::Bool: base = "bool"; break;
        case SpirvScalarKind::Int:  base = "int"; break;
        case SpirvScalarKind::UInt: base = "uint"; break;
        default:                    base = "float"; break;
    }
    if (td.vector_size > 1u) {
        return std::format("{}{}", base, td.vector_size);
    }
    return base;
}

std::string format_wgsl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return "vec4<f32>";
    }
    if (td.matrix_cols > 1u) {
        return std::format("mat{}x{}<f32>", td.matrix_cols, td.vector_size);
    }
    const char* base = "f32";
    switch (td.scalar) {
        case SpirvScalarKind::Bool: base = "bool"; break;
        case SpirvScalarKind::Int:  base = "i32"; break;
        case SpirvScalarKind::UInt: base = "u32"; break;
        default:                    base = "f32"; break;
    }
    if (td.vector_size > 1u) {
        return std::format("vec{}<{}>", td.vector_size, base);
    }
    return base;
}

struct GlslImageFormatMeta {
    const char* qualifier;       // empty string if Unknown / omit
    SpirvScalarKind scalar_kind; // Float, Int, or UInt
};

GlslImageFormatMeta resolve_spv_image_format(uint32_t spv_fmt, SpirvScalarKind fallback_scalar) noexcept {
    // Exact Khronos SPIR-V SpvImageFormat enum mapping (0..39)
    switch (spv_fmt) {
        case 0u:  return {"", fallback_scalar};
        case 1u:  return {"rgba32f", SpirvScalarKind::Float};
        case 2u:  return {"rgba16f", SpirvScalarKind::Float};
        case 3u:  return {"r32f", SpirvScalarKind::Float};
        case 4u:  return {"rgba8", SpirvScalarKind::Float};
        case 5u:  return {"rgba8_snorm", SpirvScalarKind::Float};
        case 6u:  return {"rg32f", SpirvScalarKind::Float};
        case 7u:  return {"rg16f", SpirvScalarKind::Float};
        case 8u:  return {"r11f_g11f_b10f", SpirvScalarKind::Float};
        case 9u:  return {"r16f", SpirvScalarKind::Float};
        case 10u: return {"rgba16", SpirvScalarKind::Float};
        case 11u: return {"rgb10_a2", SpirvScalarKind::Float};
        case 12u: return {"rg16", SpirvScalarKind::Float};
        case 13u: return {"rg8", SpirvScalarKind::Float};
        case 14u: return {"r16", SpirvScalarKind::Float};
        case 15u: return {"r8", SpirvScalarKind::Float};
        case 16u: return {"rgba16_snorm", SpirvScalarKind::Float};
        case 17u: return {"rg16_snorm", SpirvScalarKind::Float};
        case 18u: return {"rg8_snorm", SpirvScalarKind::Float};
        case 19u: return {"r16_snorm", SpirvScalarKind::Float};
        case 20u: return {"r8_snorm", SpirvScalarKind::Float};
        case 21u: return {"rgba32i", SpirvScalarKind::Int};
        case 22u: return {"rgba16i", SpirvScalarKind::Int};
        case 23u: return {"rgba8i", SpirvScalarKind::Int};
        case 24u: return {"r32i", SpirvScalarKind::Int};
        case 25u: return {"rg32i", SpirvScalarKind::Int};
        case 26u: return {"rg16i", SpirvScalarKind::Int};
        case 27u: return {"rg8i", SpirvScalarKind::Int};
        case 28u: return {"r16i", SpirvScalarKind::Int};
        case 29u: return {"r8i", SpirvScalarKind::Int};
        case 30u: return {"rgba32ui", SpirvScalarKind::UInt};
        case 31u: return {"rgba16ui", SpirvScalarKind::UInt};
        case 32u: return {"rgba8ui", SpirvScalarKind::UInt};
        case 33u: return {"r32ui", SpirvScalarKind::UInt};
        case 34u: return {"rgb10_a2ui", SpirvScalarKind::UInt};
        case 35u: return {"rg32ui", SpirvScalarKind::UInt};
        case 36u: return {"rg16ui", SpirvScalarKind::UInt};
        case 37u: return {"rg8ui", SpirvScalarKind::UInt};
        case 38u: return {"r16ui", SpirvScalarKind::UInt};
        case 39u: return {"r8ui", SpirvScalarKind::UInt};
        default:  return {"rgba16f", fallback_scalar};
    }
}

std::string wgsl_image_format(uint32_t spv_fmt) {
    switch (spv_fmt) {
        case 1u:  return "rgba32float";
        case 2u:  return "rgba16float";
        case 3u:  return "r32float";
        case 4u:  return "rgba8unorm";
        case 5u:  return "rgba8snorm";
        case 6u:  return "rg32float";
        case 21u: return "rgba32sint";
        case 24u: return "r32sint";
        case 30u: return "rgba32uint";
        case 33u: return "r32uint";
        default:  return "rgba8unorm";
    }
}

std::string make_unique_ident(std::string base,
                              uint32_t set_idx,
                              uint32_t binding_idx,
                              size_t ordinal,
                              std::unordered_set<std::string>& used) {
    if (used.insert(base).second) {
        return base;
    }
    std::string with_sb = std::format("{}_s{}_b{}", base, set_idx, binding_idx);
    if (used.insert(with_sb).second) {
        return with_sb;
    }
    std::string with_ord = std::format("{}_{}", with_sb, ordinal);
    used.insert(with_ord);
    return with_ord;
}

std::string glsl_sampler_type(const SpirvResourceBinding& b) {
    const char* pfx = "";
    if (b.image_scalar == SpirvScalarKind::UInt) pfx = "u";
    else if (b.image_scalar == SpirvScalarKind::Int) pfx = "i";

    const char* suffix = "sampler2D";
    if (b.image_dim == SpirvImageDim::Dim1D) suffix = b.image_arrayed ? "sampler1DArray" : "sampler1D";
    else if (b.image_dim == SpirvImageDim::Dim3D) suffix = "sampler3D";
    else if (b.image_dim == SpirvImageDim::Cube) suffix = b.image_arrayed ? "samplerCubeArray" : "samplerCube";
    else if (b.image_arrayed) suffix = "sampler2DArray";
    return std::string(pfx) + suffix;
}

std::string glsl_storage_image_type(const SpirvResourceBinding& b, SpirvScalarKind scalar_kind) {
    const char* pfx = "";
    if (scalar_kind == SpirvScalarKind::UInt) pfx = "u";
    else if (scalar_kind == SpirvScalarKind::Int) pfx = "i";

    const char* suffix = "image2D";
    if (b.image_dim == SpirvImageDim::Dim1D) suffix = b.image_arrayed ? "image1DArray" : "image1D";
    else if (b.image_dim == SpirvImageDim::Dim3D) suffix = "image3D";
    else if (b.image_dim == SpirvImageDim::Cube) suffix = b.image_arrayed ? "imageCubeArray" : "imageCube";
    else if (b.image_arrayed) suffix = "image2DArray";
    return std::string(pfx) + suffix;
}

std::string emit_glsl460(const SpirvReflection& refl,
                         const ShaderCrossOptions& opts,
                         std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "#version 460 core\n";
    ss << "// Cross-compiled from SPIR-V " << refl.spirv_version_major << "."
       << refl.spirv_version_minor << " (" << to_string(refl.stage) << ")\n\n";

    if (refl.stage == ShaderStage::Compute) {
        ss << "layout(local_size_x = " << refl.local_size[0]
           << ", local_size_y = " << refl.local_size[1]
           << ", local_size_z = " << refl.local_size[2] << ") in;\n\n";
    }

    std::unordered_set<std::string> used_names;

    // Stage Inputs
    for (const SpirvStageIo& io : refl.inputs) {
        const std::string name = make_unique_ident(
            sanitize_ident(io.name, std::format("in_loc{}", io.location)), 0u, io.location, 0u, used_names);
        const bool need_flat = io.is_flat ||
            (refl.stage == ShaderStage::Fragment &&
             (io.type.scalar == SpirvScalarKind::Int || io.type.scalar == SpirvScalarKind::UInt));
        ss << "layout(location = " << io.location << ") "
           << (need_flat ? "flat " : "")
           << "in " << format_glsl_type(io.type) << " " << name << ";\n";
    }
    if (!refl.inputs.empty()) ss << "\n";

    // Stage Outputs
    std::vector<std::string> out_var_names;
    out_var_names.reserve(refl.outputs.size());
    for (size_t oi = 0u; oi < refl.outputs.size(); ++oi) {
        const SpirvStageIo& io = refl.outputs[oi];
        std::string raw_out = sanitize_ident(io.name, std::format("out_loc{}", io.location));
        if (used_names.contains(raw_out)) {
            raw_out = "out_" + raw_out;
        }
        const std::string name = make_unique_ident(std::move(raw_out), 0u, io.location, oi, used_names);
        out_var_names.push_back(name);
        const bool need_flat = io.is_flat ||
            (refl.stage == ShaderStage::Vertex &&
             (io.type.scalar == SpirvScalarKind::Int || io.type.scalar == SpirvScalarKind::UInt));
        ss << "layout(location = " << io.location << ") "
           << (need_flat ? "flat " : "")
           << "out " << format_glsl_type(io.type) << " " << name << ";\n";
    }
    if (!refl.outputs.empty()) ss << "\n";

    // Push Constants -> GLSL std140 UBO
    uint32_t next_ubo_slot = 0u;
    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        const std::string pc_name = make_unique_ident(sanitize_ident(pc.name, "pc"), 15u, 0u, 0u, used_names);
        ss << "layout(std140, binding = " << opts.gl_push_constant_slot << ") uniform PushConstantsBlock {\n";
        if (pc.members.empty()) {
            ss << "    vec4 data[4];\n";
        } else {
            for (size_t i = 0; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m{}", i));
                ss << "    " << format_glsl_type(m.type) << " " << mn;
                if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                ss << ";\n";
            }
        }
        ss << "} " << pc_name << ";\n\n";
    }

    // Count scalar samplers and storage images so array bindings stay within OpenGL 4.6 minimum limits
    // (16 per-stage texture units, 8 image units).
    uint32_t scalar_sampler_count = 0u;
    uint32_t array_sampler_count = 0u;
    uint32_t scalar_img_count = 0u;
    uint32_t array_img_count = 0u;
    for (const auto& b : refl.bindings) {
        if (b.kind == SpirvResourceKind::CombinedImageSampler || b.kind == SpirvResourceKind::SampledImage) {
            if (b.array_size == 1u) ++scalar_sampler_count;
            else ++array_sampler_count;
        } else if (b.kind == SpirvResourceKind::StorageImage) {
            if (b.array_size == 1u) ++scalar_img_count;
            else ++array_img_count;
        }
    }
    const uint32_t max_sampler_array_len = (array_sampler_count > 0u)
        ? std::max<uint32_t>(1u, (16u > scalar_sampler_count ? (16u - scalar_sampler_count) : 1u) / array_sampler_count)
        : 1u;
    const uint32_t max_img_array_len = (array_img_count > 0u)
        ? std::max<uint32_t>(1u, (8u > scalar_img_count ? (8u - scalar_img_count) : 1u) / array_img_count)
        : 1u;

    // Separate OpenGL 4.6 Core binding namespaces: UBO, SSBO, Sampler, StorageImage
    uint32_t next_ssbo_slot = 0u;
    uint32_t next_tex_unit = 0u;
    uint32_t next_img_unit = 0u;
    for (size_t bi = 0; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, used_names);
        const std::string btype = make_unique_ident(
            "Blk_" + sanitize_ident(b.type_name, std::format("Block_{}_{}", b.set, b.binding)),
            b.set, b.binding, bi, used_names);

        TargetBindingSlot slot{};
        slot.name = bname;
        slot.vk_set = b.set;
        slot.vk_binding = b.binding;
        slot.kind = b.kind;

        if (b.kind == SpirvResourceKind::UniformBuffer) {
            if (refl.push_constants.has_value() && next_ubo_slot == opts.gl_push_constant_slot) {
                ++next_ubo_slot;
            }
            const uint32_t ubo_slot = next_ubo_slot++;
            slot.target_index = ubo_slot;
            slot.hlsl_register_kind = 'b';
            ss << "layout(std140, binding = " << ubo_slot << ") uniform " << btype << " {\n";
            if (b.members.empty()) {
                ss << "    vec4 raw_data[4];\n";
            } else {
                std::unordered_set<std::string> m_used;
                for (size_t i = 0; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    const std::string mn = make_unique_ident(
                        sanitize_ident(m.name, std::format("field_{}", i)), b.set, b.binding, i, m_used);
                    ss << "    " << format_glsl_type(m.type) << " " << mn;
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
            }
            ss << "} " << bname << ";\n\n";
        } else if (b.kind == SpirvResourceKind::StorageBuffer) {
            const uint32_t ssbo_slot = next_ssbo_slot++;
            slot.target_index = ssbo_slot;
            slot.hlsl_register_kind = b.readonly ? 't' : 'u';
            ss << "layout(std430, binding = " << ssbo_slot << ") "
               << (b.readonly ? "readonly " : (b.writeonly ? "writeonly " : ""))
               << "buffer " << btype << " {\n";
            if (b.members.empty()) {
                ss << "    vec4 items[];\n";
            } else {
                std::unordered_set<std::string> m_used;
                for (size_t i = 0; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    const std::string mn = make_unique_ident(
                        sanitize_ident(m.name, std::format("field_{}", i)), b.set, b.binding, i, m_used);
                    ss << "    " << format_glsl_type(m.type) << " " << mn;
                    if (m.type.array_size == 0u && i + 1u == b.members.size()) ss << "[]";
                    else if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
            }
            ss << "} " << bname << ";\n\n";
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler ||
                   b.kind == SpirvResourceKind::SampledImage) {
            const std::string samp_type = glsl_sampler_type(b);
            const uint32_t array_len = (b.array_size == 1u)
                ? 1u
                : std::min<uint32_t>(b.array_size == 0u ? max_sampler_array_len : b.array_size,
                                     max_sampler_array_len);
            const uint32_t unit = next_tex_unit;
            next_tex_unit += array_len;
            slot.target_index = unit;
            slot.hlsl_register_kind = 't';
            ss << "layout(binding = " << unit << ") uniform " << samp_type << " " << bname;
            if (b.array_size != 1u) {
                ss << "[" << array_len << "]";
            }
            ss << ";\n";
        } else if (b.kind == SpirvResourceKind::StorageImage) {
            const GlslImageFormatMeta fmeta = resolve_spv_image_format(b.image_format, b.image_scalar);
            const std::string img_type = glsl_storage_image_type(b, fmeta.scalar_kind);
            const uint32_t array_len = (b.array_size == 1u)
                ? 1u
                : std::min<uint32_t>(b.array_size == 0u ? max_img_array_len : b.array_size,
                                     max_img_array_len);
            const uint32_t unit = next_img_unit;
            next_img_unit += array_len;
            slot.target_index = unit;
            slot.hlsl_register_kind = 'u';
            ss << "layout(binding = " << unit;
            if (fmeta.qualifier[0] != '\0') {
                ss << ", " << fmeta.qualifier;
            } else if (!b.readonly) {
                if (fmeta.scalar_kind == SpirvScalarKind::UInt) ss << ", rgba32ui";
                else if (fmeta.scalar_kind == SpirvScalarKind::Int) ss << ", rgba32i";
                else ss << ", rgba16f";
            }
            ss << ") "
               << (b.readonly ? "readonly " : (b.writeonly ? "writeonly " : ""))
               << "uniform " << img_type << " " << bname;
            if (b.array_size != 1u) {
                ss << "[" << array_len << "]";
            }
            ss << ";\n";
        } else {
            ss << "// Unmapped resource: " << bname << " (" << to_string(b.kind) << ")\n";
        }
        out_map.push_back(slot);
    }

    if (opts.emit_entry_stub) {
        ss << "\nvoid main() {\n";
        if (refl.stage == ShaderStage::Vertex) {
            ss << "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n";
        }
        for (size_t i = 0u; i < refl.outputs.size(); ++i) {
            const SpirvStageIo& io = refl.outputs[i];
            ss << "    " << out_var_names[i] << " = " << format_glsl_type(io.type) << "(0);\n";
        }
        ss << "}\n";
    }
    return ss.str();
}

std::string emit_hlsl_sm6(const SpirvReflection& refl,
                          const ShaderCrossOptions& opts,
                          std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "// Cross-compiled HLSL SM 6.0 (Direct3D 12) from SPIR-V "
       << refl.spirv_version_major << "." << refl.spirv_version_minor
       << " (" << to_string(refl.stage) << ")\n\n";

    uint32_t next_b = 0u;
    uint32_t next_t = 0u;
    uint32_t next_u = 0u;
    uint32_t next_s = 0u;

    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        ss << "cbuffer PushConstants : register(b0, space15) {\n";
        if (pc.members.empty()) {
            ss << "    float4 pc_data[4];\n";
        } else {
            for (size_t i = 0; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m{}", i));
                ss << "    " << format_hlsl_type(m.type) << " " << mn;
                if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                ss << ";\n";
            }
        }
        ss << "};\n\n";
    }

    std::unordered_set<std::string> hlsl_used_names;
    for (size_t bi = 0; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, hlsl_used_names);
        TargetBindingSlot slot{};
        slot.name = bname;
        slot.vk_set = b.set;
        slot.vk_binding = b.binding;
        slot.kind = b.kind;
        slot.target_space = b.set;

        if (b.kind == SpirvResourceKind::UniformBuffer) {
            const uint32_t reg = next_b++;
            slot.target_index = reg;
            slot.hlsl_register_kind = 'b';
            ss << "cbuffer " << bname << "_cb : register(b" << reg << ", space" << b.set << ") {\n";
            if (b.members.empty()) {
                ss << "    float4 " << bname << "_data[4];\n";
            } else {
                for (size_t i = 0; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    const std::string mn = sanitize_ident(m.name, std::format("field_{}", i));
                    ss << "    " << format_hlsl_type(m.type) << " " << bname << "_" << mn;
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
            }
            ss << "};\n\n";
        } else if (b.kind == SpirvResourceKind::StorageBuffer) {
            if (b.readonly) {
                const uint32_t reg = next_t++;
                slot.target_index = reg;
                slot.hlsl_register_kind = 't';
                ss << "StructuredBuffer<float4> " << bname
                   << " : register(t" << reg << ", space" << b.set << ");\n";
            } else {
                const uint32_t reg = next_u++;
                slot.target_index = reg;
                slot.hlsl_register_kind = 'u';
                ss << "RWStructuredBuffer<float4> " << bname
                   << " : register(u" << reg << ", space" << b.set << ");\n";
            }
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler ||
                   b.kind == SpirvResourceKind::SampledImage) {
            const char* tex_t = "Texture2D<float4>";
            if (b.image_dim == SpirvImageDim::Dim3D) tex_t = "Texture3D<float4>";
            else if (b.image_dim == SpirvImageDim::Cube) tex_t = "TextureCube<float4>";
            else if (b.image_arrayed) tex_t = "Texture2DArray<float4>";
            const uint32_t treg = next_t++;
            slot.target_index = treg;
            slot.hlsl_register_kind = 't';
            ss << tex_t << " " << bname;
            if (b.array_size == 0u) ss << "[]";
            else if (b.array_size > 1u) ss << "[" << b.array_size << "]";
            ss << " : register(t" << treg << ", space" << b.set << ");\n";
            if (b.kind == SpirvResourceKind::CombinedImageSampler) {
                const uint32_t sreg = next_s++;
                ss << "SamplerState " << bname << "_sampler : register(s" << sreg << ", space" << b.set << ");\n";
            }
        } else if (b.kind == SpirvResourceKind::StorageImage) {
            const char* tex_u = (b.image_dim == SpirvImageDim::Dim3D) ? "RWTexture3D<float4>" : "RWTexture2D<float4>";
            const uint32_t ureg = next_u++;
            slot.target_index = ureg;
            slot.hlsl_register_kind = 'u';
            ss << tex_u << " " << bname << " : register(u" << ureg << ", space" << b.set << ");\n";
        } else if (b.kind == SpirvResourceKind::Sampler) {
            const uint32_t sreg = next_s++;
            slot.target_index = sreg;
            slot.hlsl_register_kind = 's';
            ss << "SamplerState " << bname << " : register(s" << sreg << ", space" << b.set << ");\n";
        } else if (b.kind == SpirvResourceKind::AccelerationStructure) {
            const uint32_t treg = next_t++;
            slot.target_index = treg;
            slot.hlsl_register_kind = 't';
            ss << "RaytracingAccelerationStructure " << bname
               << " : register(t" << treg << ", space" << b.set << ");\n";
        }
        out_map.push_back(slot);
    }

    if (opts.emit_entry_stub) {
        const std::string ep = sanitize_ident(refl.entry_point, "main");
        ss << "\n";
        if (refl.stage == ShaderStage::Vertex) {
            ss << "struct VSInput {\n";
            if (refl.inputs.empty()) {
                ss << "    uint vertex_id : SV_VertexID;\n";
            } else {
                for (const auto& io : refl.inputs) {
                    const std::string mn = sanitize_ident(io.name, std::format("in{}", io.location));
                    ss << "    " << format_hlsl_type(io.type) << " " << mn << " : TEXCOORD" << io.location << ";\n";
                }
            }
            ss << "};\nstruct VSOutput {\n    float4 position : SV_Position;\n";
            for (const auto& io : refl.outputs) {
                const std::string mn = sanitize_ident(io.name, std::format("out{}", io.location));
                ss << "    " << (io.is_flat ? "nointerpolation " : "")
                   << format_hlsl_type(io.type) << " " << mn << " : TEXCOORD" << io.location << ";\n";
            }
            ss << "};\nVSOutput " << ep << "(VSInput input) {\n"
               << "    VSOutput o = (VSOutput)0;\n"
               << "    o.position = float4(0.0, 0.0, 0.0, 1.0);\n"
               << "    return o;\n}\n";
        } else if (refl.stage == ShaderStage::Fragment) {
            ss << "struct PSInput {\n    float4 position : SV_Position;\n";
            for (const auto& io : refl.inputs) {
                const std::string mn = sanitize_ident(io.name, std::format("in{}", io.location));
                ss << "    " << (io.is_flat ? "nointerpolation " : "")
                   << format_hlsl_type(io.type) << " " << mn << " : TEXCOORD" << io.location << ";\n";
            }
            ss << "};\nfloat4 " << ep << "(PSInput input) : SV_Target0 {\n"
               << "    return float4(0.0, 0.0, 0.0, 1.0);\n}\n";
        } else if (refl.stage == ShaderStage::Compute) {
            ss << "[numthreads(" << refl.local_size[0] << ", " << refl.local_size[1] << ", " << refl.local_size[2] << ")]\n"
               << "void " << ep << "(uint3 tid : SV_DispatchThreadID) {\n}\n";
        } else {
            ss << "void " << ep << "() {}\n";
        }
    }
    return ss.str();
}

std::string emit_msl23(const SpirvReflection& refl,
                       const ShaderCrossOptions& opts,
                       std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    ss << "// Cross-compiled MSL 2.3 (Apple Metal) from SPIR-V "
       << refl.spirv_version_major << "." << refl.spirv_version_minor
       << " (" << to_string(refl.stage) << ")\n\n";

    uint32_t next_buf = (refl.stage == ShaderStage::Vertex) ? (opts.msl_vertex_buffer_base + 1u) : 0u;
    uint32_t next_tex = 0u;
    uint32_t next_samp = 0u;

    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        ss << "struct PushConstants {\n";
        if (pc.members.empty()) {
            ss << "    float4 data[4];\n";
        } else {
            for (size_t i = 0; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m{}", i));
                ss << "    " << format_msl_type(m.type) << " " << mn;
                if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                ss << ";\n";
            }
        }
        ss << "};\n\n";
    }

    std::vector<std::string> param_decls;
    std::unordered_set<std::string> msl_used_names;
    if (refl.push_constants.has_value()) {
        msl_used_names.insert("pc");
        param_decls.push_back(std::format("constant PushConstants& pc [[buffer({})]]", next_buf++));
    }

    for (size_t bi = 0; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, msl_used_names);
        const std::string sname = std::format("MtlBlock_{}", bi);
        TargetBindingSlot slot{};
        slot.name = bname;
        slot.vk_set = b.set;
        slot.vk_binding = b.binding;
        slot.kind = b.kind;

        if (b.kind == SpirvResourceKind::UniformBuffer || b.kind == SpirvResourceKind::StorageBuffer) {
            ss << "struct " << sname << " {\n";
            if (b.members.empty()) {
                ss << "    float4 data[4];\n";
            } else {
                for (size_t i = 0; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    const std::string mn = sanitize_ident(m.name, std::format("field_{}", i));
                    ss << "    " << format_msl_type(m.type) << " " << mn;
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
            }
            ss << "};\n\n";
            const uint32_t bidx = next_buf++;
            slot.target_index = bidx;
            if (b.kind == SpirvResourceKind::UniformBuffer) {
                param_decls.push_back(std::format("constant {}& {} [[buffer({})]]", sname, bname, bidx));
            } else if (b.readonly) {
                param_decls.push_back(std::format("const device {}* {} [[buffer({})]]", sname, bname, bidx));
            } else {
                param_decls.push_back(std::format("device {}* {} [[buffer({})]]", sname, bname, bidx));
            }
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler ||
                   b.kind == SpirvResourceKind::SampledImage ||
                   b.kind == SpirvResourceKind::StorageImage) {
            const char* access = (b.kind == SpirvResourceKind::StorageImage)
                ? (b.writeonly ? "access::write" : "access::read_write")
                : "access::sample";
            const char* tkind = "texture2d";
            if (b.image_dim == SpirvImageDim::Dim3D) tkind = "texture3d";
            else if (b.image_dim == SpirvImageDim::Cube) tkind = "texturecube";
            else if (b.image_arrayed) tkind = "texture2d_array";
            const uint32_t tidx = next_tex++;
            slot.target_index = tidx;
            param_decls.push_back(std::format("{}<float, {}> {} [[texture({})]]", tkind, access, bname, tidx));
            if (b.kind == SpirvResourceKind::CombinedImageSampler) {
                const uint32_t sidx = next_samp++;
                slot.target_space = sidx;
                param_decls.push_back(std::format("sampler {}_sampler [[sampler({})]]", bname, sidx));
            }
        } else if (b.kind == SpirvResourceKind::Sampler) {
            const uint32_t sidx = next_samp++;
            slot.target_index = sidx;
            param_decls.push_back(std::format("sampler {} [[sampler({})]]", bname, sidx));
        }
        out_map.push_back(slot);
    }

    if (opts.emit_entry_stub) {
        const std::string ep = sanitize_ident(refl.entry_point, "main0");
        if (refl.stage == ShaderStage::Vertex) {
            ss << "struct VertexIn {\n";
            for (const auto& io : refl.inputs) {
                const std::string mn = sanitize_ident(io.name, std::format("in{}", io.location));
                ss << "    " << format_msl_type(io.type) << " " << mn << " [[attribute(" << io.location << ")]];\n";
            }
            ss << "};\nstruct VertexOut {\n    float4 position [[position]];\n";
            for (const auto& io : refl.outputs) {
                const std::string mn = sanitize_ident(io.name, std::format("out{}", io.location));
                ss << "    " << format_msl_type(io.type) << " " << mn << " [[user(locn" << io.location << ")]]";
                if (io.is_flat) ss << " [[flat]]";
                ss << ";\n";
            }
            ss << "};\nvertex VertexOut " << ep << "(VertexIn in_v [[stage_in]]";
            for (const auto& p : param_decls) ss << ",\n    " << p;
            ss << ") {\n    VertexOut o{};\n    o.position = float4(0.0, 0.0, 0.0, 1.0);\n    return o;\n}\n";
        } else if (refl.stage == ShaderStage::Fragment) {
            ss << "struct FragmentIn {\n";
            for (const auto& io : refl.inputs) {
                const std::string mn = sanitize_ident(io.name, std::format("in{}", io.location));
                ss << "    " << format_msl_type(io.type) << " " << mn << " [[user(locn" << io.location << ")]]";
                if (io.is_flat) ss << " [[flat]]";
                ss << ";\n";
            }
            ss << "};\nfragment float4 " << ep << "(FragmentIn in_f [[stage_in]]";
            for (const auto& p : param_decls) ss << ",\n    " << p;
            ss << ") {\n    return float4(0.0, 0.0, 0.0, 1.0);\n}\n";
        } else if (refl.stage == ShaderStage::Compute) {
            ss << "kernel void " << ep << "(uint3 gid [[thread_position_in_grid]]";
            for (const auto& p : param_decls) ss << ",\n    " << p;
            ss << ") {\n}\n";
        } else {
            ss << "kernel void " << ep << "(uint3 gid [[thread_position_in_grid]]) {}\n";
        }
    }
    return ss.str();
}

std::string emit_wgsl(const SpirvReflection& refl,
                      const ShaderCrossOptions& opts,
                      std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "// Cross-compiled WGSL (WebGPU) from SPIR-V "
       << refl.spirv_version_major << "." << refl.spirv_version_minor
       << " (" << to_string(refl.stage) << ")\n\n";

    uint32_t next_extra_binding = 64u;
    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        ss << "struct PushConstants {\n";
        if (pc.members.empty()) {
            ss << "    data: array<vec4<f32>, 4>,\n";
        } else {
            for (size_t i = 0; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m{}", i));
                if (m.type.array_size > 1u) {
                    ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ", " << m.type.array_size << ">,\n";
                } else {
                    ss << "    " << mn << ": " << format_wgsl_type(m.type) << ",\n";
                }
            }
        }
        ss << "};\n@group(3) @binding(0) var<uniform> pc: PushConstants;\n\n";
    }

    std::unordered_set<std::string> wgsl_used_names;
    if (refl.push_constants.has_value()) {
        wgsl_used_names.insert("pc");
    }
    for (size_t bi = 0; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, wgsl_used_names);
        const std::string sname = std::format("WgslBlock_{}", bi);

        TargetBindingSlot slot{};
        slot.name = bname;
        slot.vk_set = b.set;
        slot.vk_binding = b.binding;
        slot.kind = b.kind;
        slot.target_space = b.set;
        slot.target_index = b.binding;

        if (b.kind == SpirvResourceKind::UniformBuffer || b.kind == SpirvResourceKind::StorageBuffer) {
            ss << "struct " << sname << " {\n";
            if (b.members.empty()) {
                ss << "    data: array<vec4<f32>, 4>,\n";
            } else {
                for (size_t i = 0; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    const std::string mn = sanitize_ident(m.name, std::format("field_{}", i));
                    if (m.type.array_size == 0u) {
                        ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ">,\n";
                    } else if (m.type.array_size > 1u) {
                        ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ", " << m.type.array_size << ">,\n";
                    } else {
                        ss << "    " << mn << ": " << format_wgsl_type(m.type) << ",\n";
                    }
                }
            }
            ss << "};\n";
            if (b.kind == SpirvResourceKind::UniformBuffer) {
                ss << "@group(" << b.set << ") @binding(" << b.binding << ") var<uniform> "
                   << bname << ": " << sname << ";\n\n";
            } else {
                ss << "@group(" << b.set << ") @binding(" << b.binding << ") var<storage, "
                   << (b.readonly ? "read" : "read_write") << "> " << bname << ": " << sname << ";\n\n";
            }
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler ||
                   b.kind == SpirvResourceKind::SampledImage) {
            const char* tk = "texture_2d<f32>";
            if (b.image_dim == SpirvImageDim::Dim3D) tk = "texture_3d<f32>";
            else if (b.image_dim == SpirvImageDim::Cube) tk = "texture_cube<f32>";
            else if (b.image_arrayed) tk = "texture_2d_array<f32>";
            ss << "@group(" << b.set << ") @binding(" << b.binding << ") var " << bname << ": " << tk << ";\n";
            if (b.kind == SpirvResourceKind::CombinedImageSampler) {
                ss << "@group(" << b.set << ") @binding(" << next_extra_binding++ << ") var "
                   << bname << "_sampler: sampler;\n";
            }
        } else if (b.kind == SpirvResourceKind::StorageImage) {
            const char* tk = (b.image_dim == SpirvImageDim::Dim3D) ? "texture_storage_3d" : "texture_storage_2d";
            ss << "@group(" << b.set << ") @binding(" << b.binding << ") var " << bname << ": "
               << tk << "<" << wgsl_image_format(b.image_format) << ", write>;\n";
        } else if (b.kind == SpirvResourceKind::Sampler) {
            ss << "@group(" << b.set << ") @binding(" << b.binding << ") var " << bname << ": sampler;\n";
        }
        out_map.push_back(slot);
    }

    if (opts.emit_entry_stub) {
        const std::string ep = sanitize_ident(refl.entry_point, "main");
        ss << "\n";
        if (refl.stage == ShaderStage::Vertex) {
            ss << "struct VertexOut {\n    @builtin(position) position: vec4<f32>,\n";
            for (const auto& io : refl.outputs) {
                const std::string mn = sanitize_ident(io.name, std::format("out{}", io.location));
                ss << "    @location(" << io.location << ") "
                   << (io.is_flat ? "@interpolate(flat) " : "")
                   << mn << ": " << format_wgsl_type(io.type) << ",\n";
            }
            ss << "};\n@vertex fn " << ep << "() -> VertexOut {\n"
               << "    var o: VertexOut;\n"
               << "    o.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n"
               << "    return o;\n}\n";
        } else if (refl.stage == ShaderStage::Fragment) {
            ss << "@fragment fn " << ep << "() -> @location(0) vec4<f32> {\n"
               << "    return vec4<f32>(0.0, 0.0, 0.0, 1.0);\n}\n";
        } else if (refl.stage == ShaderStage::Compute) {
            ss << "@compute @workgroup_size(" << refl.local_size[0] << ", "
               << refl.local_size[1] << ", " << refl.local_size[2] << ")\n"
               << "fn " << ep << "(@builtin(global_invocation_id) gid: vec3<u32>) {\n}\n";
        } else {
            ss << "@compute @workgroup_size(1, 1, 1) fn " << ep << "() {}\n";
        }
    }
    return ss.str();
}

} // namespace

Result<std::vector<uint32_t>> ShaderCrossCompiler::load_spirv_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open SPIR-V file: " + path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 20 || (sz % 4) != 0) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid SPIR-V file size: " + path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
    if (!ifs.read(reinterpret_cast<char*>(words.data()), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed reading SPIR-V file: " + path.string()));
    }
    return words;
}

Result<SpirvReflection> ShaderCrossCompiler::reflect_spirv(std::span<const uint32_t> spv_words) {
    if (spv_words.size() < 5u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "SPIR-V binary shorter than 5-word header"));
    }
    if (spv_words[0] != kSpirvMagic) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          std::format("Invalid SPIR-V magic: 0x{:08X}", spv_words[0])));
    }

    SpirvReflection refl{};
    refl.spirv_version_major = (spv_words[1] >> 16u) & 0xFFu;
    refl.spirv_version_minor = (spv_words[1] >> 8u) & 0xFFu;
    refl.generator_id = spv_words[2];
    refl.id_bound = spv_words[3];

    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint64_t, std::string> member_names;
    std::unordered_map<uint64_t, uint32_t> member_offsets;
    std::unordered_map<uint32_t, SpvDecorations> decorations;
    std::unordered_map<uint32_t, SpvTypeInfo> types;
    std::unordered_map<uint32_t, uint32_t> constants;
    std::vector<SpvVarInfo> variables;
    std::unordered_set<uint32_t> entry_interface_ids;

    auto member_key = [](uint32_t struct_id, uint32_t member_idx) noexcept -> uint64_t {
        return (static_cast<uint64_t>(struct_id) << 32u) | static_cast<uint64_t>(member_idx);
    };

    size_t cursor = 5u;
    while (cursor < spv_words.size()) {
        const uint32_t hdr = spv_words[cursor];
        const uint16_t word_count = static_cast<uint16_t>(hdr >> 16u);
        const uint16_t opcode = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (word_count == 0u || cursor + word_count > spv_words.size()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("Truncated SPIR-V instruction at word {}", cursor)));
        }

        const std::span<const uint32_t> insn = spv_words.subspan(cursor, word_count);
        switch (opcode) {
            case kSpvOpCapability:
                if (word_count >= 2u) {
                    refl.capabilities.push_back(insn[1]);
                }
                break;

            case kSpvOpEntryPoint:
                if (word_count >= 4u) {
                    refl.stage = execution_model_to_stage(insn[1]);
                    refl.entry_point = read_spv_string(insn, 3u, word_count);
                    const size_t name_words = (refl.entry_point.size() / 4u) + 1u;
                    for (size_t i = 3u + name_words; i < word_count; ++i) {
                        entry_interface_ids.insert(insn[i]);
                    }
                }
                break;

            case kSpvOpExecutionMode:
                if (word_count >= 6u && insn[2] == kExecModeLocalSize) {
                    refl.local_size[0] = std::max<uint32_t>(1u, insn[3]);
                    refl.local_size[1] = std::max<uint32_t>(1u, insn[4]);
                    refl.local_size[2] = std::max<uint32_t>(1u, insn[5]);
                }
                break;

            case kSpvOpName:
                if (word_count >= 3u) {
                    names[insn[1]] = read_spv_string(insn, 2u, word_count);
                }
                break;

            case kSpvOpMemberName:
                if (word_count >= 4u) {
                    member_names[member_key(insn[1], insn[2])] = read_spv_string(insn, 3u, word_count);
                }
                break;

            case kSpvOpDecorate:
                if (word_count >= 3u) {
                    auto& dec = decorations[insn[1]];
                    switch (insn[2]) {
                        case kDecBlock:       dec.is_block = true; break;
                        case kDecBufferBlock: dec.is_buffer_block = true; break;
                        case kDecBuiltIn:     dec.is_builtin = true; break;
                        case kDecFlat:        dec.is_flat = true; break;
                        case kDecNonWritable: dec.is_non_writable = true; break;
                        case kDecNonReadable: dec.is_non_readable = true; break;
                        case kDecLocation:
                            if (word_count >= 4u) { dec.has_location = true; dec.location = insn[3]; }
                            break;
                        case kDecBinding:
                            if (word_count >= 4u) { dec.has_binding = true; dec.binding = insn[3]; }
                            break;
                        case kDecDescriptorSet:
                            if (word_count >= 4u) { dec.has_set = true; dec.set = insn[3]; }
                            break;
                        default: break;
                    }
                }
                break;

            case kSpvOpMemberDecorate:
                if (word_count >= 5u && insn[3] == kDecOffset) {
                    member_offsets[member_key(insn[1], insn[2])] = insn[4];
                }
                break;

            case kSpvOpTypeVoid:
            case kSpvOpTypeBool:
            case kSpvOpTypeSampler:
            case kSpvOpTypeAccelerationStructureKHR:
                if (word_count >= 2u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpTypeInt:
                if (word_count >= 4u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    ti.count = insn[2];
                    ti.signedness = insn[3];
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpTypeFloat:
                if (word_count >= 3u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    ti.count = insn[2];
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpTypeVector:
            case kSpvOpTypeMatrix:
            case kSpvOpTypeArray:
                if (word_count >= 4u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    ti.sub_type = insn[2];
                    ti.count = insn[3];
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpTypeRuntimeArray:
            case kSpvOpTypeSampledImage:
                if (word_count >= 3u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    ti.sub_type = insn[2];
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpTypeImage:
                if (word_count >= 9u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    ti.sub_type = insn[2];
                    ti.image_dim = insn[3];
                    ti.image_arrayed = insn[5];
                    ti.image_sampled = insn[7];
                    ti.image_format = insn[8];
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpTypeStruct:
                if (word_count >= 2u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    for (uint16_t m = 2u; m < word_count; ++m) {
                        ti.members.push_back(insn[m]);
                    }
                    types[insn[1]] = std::move(ti);
                }
                break;

            case kSpvOpTypePointer:
                if (word_count >= 4u) {
                    SpvTypeInfo ti{};
                    ti.opcode = opcode;
                    ti.storage_class = insn[2];
                    ti.sub_type = insn[3];
                    types[insn[1]] = ti;
                }
                break;

            case kSpvOpConstant:
                if (word_count >= 4u) {
                    constants[insn[2]] = insn[3];
                }
                break;

            case kSpvOpVariable:
                if (word_count >= 4u) {
                    variables.push_back(SpvVarInfo{insn[2], insn[1], insn[3]});
                }
                break;

            default:
                break;
        }
        cursor += word_count;
    }

    auto extract_struct_members = [&](uint32_t struct_id, uint32_t& out_total_bytes) {
        std::vector<SpirvStructMember> out;
        out_total_bytes = 0u;
        auto it = types.find(struct_id);
        if (it == types.end() || it->second.opcode != kSpvOpTypeStruct) {
            return out;
        }
        const auto& st = it->second;
        out.reserve(st.members.size());
        uint32_t running_off = 0u;
        for (uint32_t mi = 0u; mi < static_cast<uint32_t>(st.members.size()); ++mi) {
            SpirvStructMember sm{};
            auto mnit = member_names.find(member_key(struct_id, mi));
            sm.name = (mnit != member_names.end() && !mnit->second.empty())
                ? mnit->second
                : std::format("member_{}", mi);
            sm.type = resolve_type_desc(st.members[mi], types, constants, names);
            sm.size_bytes = estimate_type_size_bytes(sm.type);
            auto moit = member_offsets.find(member_key(struct_id, mi));
            sm.offset = (moit != member_offsets.end()) ? moit->second : running_off;
            running_off = sm.offset + sm.size_bytes;
            out_total_bytes = std::max(out_total_bytes, running_off);
            out.push_back(std::move(sm));
        }
        return out;
    };

    for (const SpvVarInfo& v : variables) {
        const SpvDecorations var_dec = decorations.contains(v.result_id) ? decorations[v.result_id] : SpvDecorations{};
        if (var_dec.is_builtin) {
            continue;
        }
        auto ptr_it = types.find(v.ptr_type_id);
        if (ptr_it == types.end() || ptr_it->second.opcode != kSpvOpTypePointer) {
            continue;
        }
        const uint32_t pointee_id = ptr_it->second.sub_type;
        const SpvDecorations type_dec = decorations.contains(pointee_id) ? decorations[pointee_id] : SpvDecorations{};
        if (type_dec.is_builtin) {
            continue;
        }

        const std::string var_name = names.contains(v.result_id) ? names[v.result_id] : "";
        const std::string type_name = names.contains(pointee_id) ? names[pointee_id] : "";

        if (v.storage_class == kScInput || v.storage_class == kScOutput) {
            if (!var_dec.has_location) {
                continue;
            }
            if (!entry_interface_ids.empty() && !entry_interface_ids.contains(v.result_id)) {
                continue;
            }
            SpirvStageIo io{};
            io.name = !var_name.empty()
                ? var_name
                : (v.storage_class == kScInput
                    ? std::format("in_loc_{}", var_dec.location)
                    : std::format("out_loc_{}", var_dec.location));
            io.location = var_dec.location;
            io.type = resolve_type_desc(pointee_id, types, constants, names);
            io.is_flat = var_dec.is_flat;
            if (v.storage_class == kScInput) {
                refl.inputs.push_back(std::move(io));
            } else {
                refl.outputs.push_back(std::move(io));
            }
            continue;
        }

        if (v.storage_class == kScPushConstant) {
            SpirvPushConstantBlock pc{};
            pc.name = !var_name.empty() ? var_name : (!type_name.empty() ? type_name : "push_constants");
            pc.members = extract_struct_members(pointee_id, pc.size_bytes);
            refl.push_constants = std::move(pc);
            continue;
        }

        if (v.storage_class == kScUniform || v.storage_class == kScStorageBuffer ||
            v.storage_class == kScUniformConstant) {
            if (!var_dec.has_binding) {
                continue;
            }

            // Unwrap array of resources if present
            uint32_t base_type_id = pointee_id;
            uint32_t array_size = 1u;
            if (auto btit = types.find(base_type_id); btit != types.end()) {
                if (btit->second.opcode == kSpvOpTypeArray) {
                    auto cit = constants.find(btit->second.count);
                    array_size = (cit != constants.end() && cit->second > 0u) ? cit->second : 1u;
                    base_type_id = btit->second.sub_type;
                } else if (btit->second.opcode == kSpvOpTypeRuntimeArray) {
                    array_size = 0u;
                    base_type_id = btit->second.sub_type;
                }
            }

            const SpvDecorations base_dec = decorations.contains(base_type_id) ? decorations[base_type_id] : SpvDecorations{};
            auto btit = types.find(base_type_id);
            if (btit == types.end()) {
                continue;
            }
            const SpvTypeInfo& bt = btit->second;

            SpirvResourceBinding rb{};
            rb.set = var_dec.has_set ? var_dec.set : 0u;
            rb.binding = var_dec.binding;
            rb.name = !var_name.empty()
                ? var_name
                : (!type_name.empty() ? type_name : std::format("set{}_binding{}", rb.set, rb.binding));
            rb.type_name = !type_name.empty() ? type_name : rb.name;
            rb.array_size = array_size;
            rb.readonly = var_dec.is_non_writable || base_dec.is_non_writable;
            rb.writeonly = var_dec.is_non_readable || base_dec.is_non_readable;

            auto resolve_img_scalar = [&](uint32_t sampled_type_id) noexcept {
                const SpirvTypeDesc sd = resolve_type_desc(sampled_type_id, types, constants, names);
                return (sd.scalar == SpirvScalarKind::Int || sd.scalar == SpirvScalarKind::UInt)
                    ? sd.scalar
                    : SpirvScalarKind::Float;
            };

            if (v.storage_class == kScStorageBuffer ||
                (v.storage_class == kScUniform && base_dec.is_buffer_block)) {
                rb.kind = SpirvResourceKind::StorageBuffer;
                rb.members = extract_struct_members(base_type_id, rb.block_size_bytes);
            } else if (v.storage_class == kScUniform) {
                rb.kind = SpirvResourceKind::UniformBuffer;
                rb.members = extract_struct_members(base_type_id, rb.block_size_bytes);
            } else if (bt.opcode == kSpvOpTypeSampledImage) {
                rb.kind = SpirvResourceKind::CombinedImageSampler;
                if (auto iit = types.find(bt.sub_type); iit != types.end() && iit->second.opcode == kSpvOpTypeImage) {
                    rb.image_dim = (iit->second.image_dim <= 3u)
                        ? static_cast<SpirvImageDim>(iit->second.image_dim)
                        : SpirvImageDim::Dim2D;
                    rb.image_arrayed = (iit->second.image_arrayed != 0u);
                    rb.image_format = iit->second.image_format;
                    rb.image_scalar = resolve_img_scalar(iit->second.sub_type);
                }
            } else if (bt.opcode == kSpvOpTypeImage) {
                rb.kind = (bt.image_sampled == 2u) ? SpirvResourceKind::StorageImage : SpirvResourceKind::SampledImage;
                rb.image_dim = (bt.image_dim <= 3u)
                    ? static_cast<SpirvImageDim>(bt.image_dim)
                    : SpirvImageDim::Dim2D;
                rb.image_arrayed = (bt.image_arrayed != 0u);
                rb.image_format = bt.image_format;
                rb.image_scalar = resolve_img_scalar(bt.sub_type);
            } else if (bt.opcode == kSpvOpTypeSampler) {
                rb.kind = SpirvResourceKind::Sampler;
            } else if (bt.opcode == kSpvOpTypeAccelerationStructureKHR) {
                rb.kind = SpirvResourceKind::AccelerationStructure;
            } else {
                continue;
            }

            refl.bindings.push_back(std::move(rb));
        }
    }

    std::sort(refl.inputs.begin(), refl.inputs.end(),
              [](const SpirvStageIo& a, const SpirvStageIo& b) { return a.location < b.location; });
    std::sort(refl.outputs.begin(), refl.outputs.end(),
              [](const SpirvStageIo& a, const SpirvStageIo& b) { return a.location < b.location; });
    std::sort(refl.bindings.begin(), refl.bindings.end(),
              [](const SpirvResourceBinding& a, const SpirvResourceBinding& b) {
                  if (a.set != b.set) return a.set < b.set;
                  return a.binding < b.binding;
              });

    return refl;
}

Result<ShaderCrossResult> ShaderCrossCompiler::transpile_from_reflection(
    const SpirvReflection& refl,
    const ShaderCrossOptions& opts) {
    ShaderCrossResult out{};
    out.target = opts.target;
    out.reflection = refl;

    switch (opts.target) {
        case ShaderTargetLanguage::Glsl460:
            out.source = emit_glsl460(refl, opts, out.remapped_bindings);
            break;
        case ShaderTargetLanguage::HlslSm6:
            out.source = emit_hlsl_sm6(refl, opts, out.remapped_bindings);
            break;
        case ShaderTargetLanguage::Msl23:
            out.source = emit_msl23(refl, opts, out.remapped_bindings);
            break;
        case ShaderTargetLanguage::Wgsl:
            out.source = emit_wgsl(refl, opts, out.remapped_bindings);
            break;
    }

    if (out.source.empty()) {
        return std::unexpected(make_error(ErrorCode::Internal, "Shader cross-compiler generated empty source"));
    }
    return out;
}

ShaderStage ShaderCrossCompiler::peek_spirv_stage(std::span<const uint32_t> spv_words) noexcept {
    if (spv_words.size() < 5u || spv_words[0] != kSpirvMagic) {
        return ShaderStage::Unknown;
    }
    size_t idx = 5u;
    while (idx < spv_words.size()) {
        const uint32_t instr = spv_words[idx];
        const uint32_t word_count = instr >> 16u;
        const uint32_t opcode = instr & 0xFFFFu;
        if (word_count == 0u || idx + word_count > spv_words.size()) {
            break;
        }
        // OpEntryPoint = 15: operand 1 is ExecutionModel
        if (opcode == kSpvOpEntryPoint && word_count >= 4u) {
            return execution_model_to_stage(spv_words[idx + 1u]);
        }
        // OpFunction = 54: entry points always appear before function definitions
        if (opcode == 54u) {
            break;
        }
        idx += word_count;
    }
    return ShaderStage::Unknown;
}

Result<ShaderCrossResult> ShaderCrossCompiler::cross_compile(
    std::span<const uint32_t> spv_words,
    const ShaderCrossOptions& opts,
    ShaderCache& cache,
    bool* out_cache_hit) {
    if (out_cache_hit) {
        *out_cache_hit = false;
    }
    if (spv_words.size() < 5u || spv_words[0] != kSpirvMagic) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid SPIR-V binary"));
    }

    const ShaderStage stage = peek_spirv_stage(spv_words);
    const ShaderCacheKey key = make_shader_cross_cache_key(spv_words, stage, opts);
    if (auto cached = cache.lookup_cross_compiled(key); cached.has_value()) {
        if (out_cache_hit) {
            *out_cache_hit = true;
        }
        return std::move(*cached);
    }

    auto refl = reflect_spirv(spv_words);
    if (!refl) {
        return std::unexpected(refl.error());
    }
    auto compiled = transpile_from_reflection(*refl, opts);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    cache.store_cross_compiled(key, *compiled);
    return compiled;
}

Result<ShaderCrossResult> ShaderCrossCompiler::cross_compile(
    std::span<const uint32_t> spv_words,
    const ShaderCrossOptions& opts) {
    return cross_compile(spv_words, opts, global_shader_cache(), nullptr);
}

} // namespace stratum::rhi
